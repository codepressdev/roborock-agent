"""Offline tests for camera-to-map homography, spot-inspect, 360-deg spot-scan, and project-box."""

import asyncio
import base64
import io
import json
import math
import os
import tempfile
import time
import unittest
from contextlib import asynccontextmanager, redirect_stdout
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

from av import VideoFrame
from PIL import Image, ImageDraw
from roborock.roborock_typing import RoborockCommand as C

from roborock_agent import cli, cloud, config, helper, projection, robot, spot, transport

from tests.test_motion import make_synthetic_map


def _jpeg_bytes(image: Image.Image, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _render_floor_scene(
    model: projection.CameraModel,
    pose_x: float,
    pose_y: float,
    heading_deg: float,
    *,
    width: int = 1280,
    height: int = 720,
    patches: list[tuple[float, float, float, tuple[int, int, int]]] = (),
    pixel_distractors: list[tuple[int, int, int, int, tuple[int, int, int]]] = (),
) -> Image.Image:
    """Render a synthetic 1280x720 room view with world-positioned floor patches."""
    hy = int(round(model.horizon_y(image_size=(width, height)) or (height * 0.45)))
    img = Image.new("RGB", (width, height), (218, 214, 206))  # neutral wall above horizon
    draw = ImageDraw.Draw(img)

    # Warm oak-like floor below horizon with subtle plank bands (non-uniform background).
    floor_base = (182, 148, 108)
    draw.rectangle([0, max(0, hy), width, height], fill=floor_base)
    for y in range(max(0, hy), height, 28):
        tone = (176, 142, 102) if ((y // 28) % 2 == 0) else (186, 152, 112)
        draw.rectangle([0, y, width, min(height, y + 14)], fill=tone)

    # Project each world floor patch (wx, wy, radius_mm, rgb) into camera pixel space.
    for wx, wy, radius_mm, color in patches:
        fwd, left = projection.world_to_robot_local(wx, wy, pose_x, pose_y, heading_deg)
        if fwd <= 120.0:
            continue
        try:
            u_c, v_c = model.floor_to_pixel(fwd, left, (width, height))
        except projection.ProjectionError:
            continue
        if not (0 <= u_c < width and max(0, hy + 4) <= v_c < height):
            continue
        pts_u = [u_c]
        pts_v = [v_c]
        for df, dl in ((radius_mm, 0), (-radius_mm, 0), (0, radius_mm), (0, -radius_mm)):
            if fwd + df <= 100.0:
                continue
            try:
                pu, pv = model.floor_to_pixel(fwd + df, left + dl, (width, height))
                pts_u.append(pu)
                pts_v.append(pv)
            except projection.ProjectionError:
                continue
        rx = max(14.0, (max(pts_u) - min(pts_u)) / 2.0)
        ry = max(12.0, (max(pts_v) - min(pts_v)) / 2.0)
        draw.ellipse([u_c - rx, v_c - ry, u_c + rx, v_c + ry], fill=color)
        # Add fine crumb texture inside the patch so 1:1 native crops have crisp detail.
        darker = tuple(max(0, c - 28) for c in color)
        for dx, dy in ((-rx * 0.4, -ry * 0.2), (rx * 0.3, ry * 0.25), (0, -ry * 0.35), (-rx * 0.15, ry * 0.3)):
            draw.ellipse([u_c + dx - 3, v_c + dy - 3, u_c + dx + 3, v_c + dy + 3], fill=darker)

    for l, t, r, b, color in pixel_distractors:
        draw.rectangle([l, t, r, b], fill=color)

    return img


def _make_reference_photo(patch_rgb: tuple[int, int, int], floor_rgb: tuple[int, int, int] = (182, 148, 108)) -> bytes:
    """Create a synthetic close-up reference photo of a mess patch on floor."""
    im = Image.new("RGB", (160, 160), floor_rgb)
    draw = ImageDraw.Draw(im)
    draw.ellipse([36, 36, 124, 124], fill=patch_rgb)
    darker = tuple(max(0, c - 24) for c in patch_rgb)
    for cx, cy in ((62, 68), (94, 72), (78, 96), (86, 56)):
        draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=darker)
    return _jpeg_bytes(im)


class ProjectionMathTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cal_path = self.home / "calibration.json"
        self.enterContext(patch.object(config, "HOME", self.home))
        self.enterContext(patch.object(config, "OUT_DIR", self.home / "out"))
        self.enterContext(patch.object(config, "RUN_DIR", self.home / "run"))
        self.enterContext(patch.object(config, "CALIBRATION_FILE", self.cal_path))

    def test_4point_homography_accuracy_across_headings_and_clean_zone(self):
        # Ground-truth custom bumper camera distinct from default profile.
        h_true, h_inv_true = projection.homography_from_pinhole(
            fx=620.0, fy=615.0, cx=645.0, cy=355.0,
            height_mm=92.0, pitch_deg=6.5, roll_deg=1.0, yaw_deg=-1.5,
            forward_offset_mm=175.0, left_offset_mm=12.0,
        )
        truth = projection.CameraModel(
            h_px_to_floor=h_true,
            h_floor_to_px=h_inv_true,
            image_size=(1280, 720),
            calibrated=True,
            source="truth",
        )
        # Sample 4 non-collinear floor calibration points and save calibration.json.
        cal_floor = [(450.0, 220.0), (450.0, -220.0), (1350.0, 420.0), (1350.0, -420.0)]
        pairs = [(truth.floor_to_pixel(f, l), (f, l)) for f, l in cal_floor]
        saved = projection.save_calibration_points(pairs, image_size=(1280, 720))
        self.assertTrue(saved.calibrated)
        self.assertLess(saved.reprojection_error_mm, 1e-3)
        self.assertEqual(self.cal_path.stat().st_mode & 0o777, 0o600)

        loaded = projection.load_camera_model()
        self.assertTrue(loaded.calibrated)

        pose_x, pose_y = 2400.0, -1100.0
        test_local_targets = [(600.0, 0.0), (1050.0, 240.0), (1450.0, -310.0)]
        for heading in (0.0, 90.0, -45.0, 180.0):
            for fwd, left in test_local_targets:
                true_wx, true_wy = projection.robot_local_to_world(fwd, left, pose_x, pose_y, heading)
                u, v = truth.floor_to_pixel(fwd, left)
                box = [u - 18.0, v - 12.0, u + 18.0, v + 12.0]
                res = projection.project_box(loaded, box, pose_x, pose_y, heading, (1280, 720), margin_mm=300)
                err_mm = math.hypot(res["target_mm"]["x"] - true_wx, res["target_mm"]["y"] - true_wy)
                self.assertLess(err_mm, 25.0, f"heading={heading} local={(fwd, left)} err={err_mm}")
                self.assertTrue(res["calibrated"])
                self.assertFalse(res["reapproach_only"])
                x0, y0, x1, y1 = res["zone_mm"]
                self.assertGreaterEqual(x1 - x0, 600)
                self.assertGreaterEqual(y1 - y0, 600)
                self.assertAlmostEqual((x0 + x1) / 2.0, res["target_mm"]["x"], delta=1.5)
                self.assertAlmostEqual((y0 + y1) / 2.0, res["target_mm"]["y"], delta=1.5)

        # Resolution scaling: same calibration works cleanly on a 640x360 frame.
        u_half, v_half = truth.floor_to_pixel(1000.0, 150.0, (640, 360))
        scaled_res = projection.project_box(
            loaded, [u_half - 8, v_half - 6, u_half + 8, v_half + 6],
            pose_x, pose_y, 90.0, (640, 360),
        )
        twx, twy = projection.robot_local_to_world(1000.0, 150.0, pose_x, pose_y, 90.0)
        self.assertLess(math.hypot(scaled_res["target_mm"]["x"] - twx, scaled_res["target_mm"]["y"] - twy), 25.0)

    def test_default_uncalibrated_profile_flags_calibrated_false(self):
        model = projection.load_camera_model()
        self.assertFalse(model.calibrated)
        u, v = model.floor_to_pixel(900.0, -100.0)
        res = projection.project_box(model, [u - 15, v - 10, u + 15, v + 10], 1000.0, 500.0, 0.0)
        self.assertFalse(res["calibrated"])
        self.assertAlmostEqual(res["target_mm"]["x"], 1900, delta=5)
        self.assertAlmostEqual(res["target_mm"]["y"], 400, delta=5)

    def test_projection_refusals_horizon_range_and_malformed_boxes(self):
        model = projection.default_camera_model()
        hy = model.horizon_y()
        assert hy is not None

        # Above horizon and straddling horizon
        for bad_box in (
            [500, 100, 600, 200],
            [500, hy - 20, 600, hy + 40],
            [500, hy, 600, hy + 30],
        ):
            with self.assertRaises(projection.ProjectionError):
                projection.project_box(model, bad_box, 0.0, 0.0, 0.0)

        # Beyond 1800 mm direct range (e.g. 2200 mm) -> refused without allow_reapproach
        u_far, v_far = model.floor_to_pixel(2200.0, 0.0)
        with self.assertRaises(projection.ProjectionError):
            projection.project_box(model, [u_far - 10, v_far - 3, u_far + 10, v_far + 3], 0.0, 0.0, 0.0)

        # With allow_reapproach=True, 2200 mm emits reapproach_only and 1.0 m standoff point, no zone_mm
        reapp = projection.project_box(
            model, [u_far - 10, v_far - 3, u_far + 10, v_far + 3], 1000.0, 500.0, 90.0, allow_reapproach=True
        )
        self.assertTrue(reapp["reapproach_only"])
        self.assertIsNone(reapp["zone_mm"])
        self.assertAlmostEqual(reapp["reapproach_mm"]["x"], 1000, delta=20)
        self.assertAlmostEqual(reapp["reapproach_mm"]["y"], 500 + 1200, delta=30)

        # Closer than 150 mm (custom model whose image bottom sees < 150 mm)
        h_close, h_inv_close = projection.homography_from_pinhole(
            fx=560.0, fy=560.0, cx=640.0, cy=360.0,
            height_mm=60.0, pitch_deg=35.0, forward_offset_mm=40.0,
        )
        close_model = projection.CameraModel(h_close, h_inv_close, (1280, 720), True, "test")
        u_near, v_near = close_model.floor_to_pixel(110.0, 0.0)
        with self.assertRaises(projection.ProjectionError):
            projection.project_box(close_model, [u_near - 10, v_near - 8, u_near + 10, v_near + 8], 0.0, 0.0, 0.0)

        # Malformed / out-of-bounds boxes
        for bad_box in (
            [600, 450, 500, 500],
            [-5, 450, 100, 500],
            [500, 450, 1300, 500],
            [500, 450, float("nan"), 500],
            [500, 450, 600],
        ):
            with self.assertRaises(projection.ProjectionError):
                projection.project_box(model, bad_box, 0.0, 0.0, 0.0)

    def test_corrupt_calibration_files_are_refused(self):
        # 1. Invalid JSON
        self.cal_path.write_text("{not-json", encoding="utf-8")
        with self.assertRaises(projection.CalibrationError):
            projection.load_camera_model()

        # 2. Collinear points
        self.cal_path.write_text(json.dumps({
            "image_size": [1280, 720],
            "points": [
                {"pixel": [400, 500], "floor_mm": [500, 100]},
                {"pixel": [500, 500], "floor_mm": [500, 0]},
                {"pixel": [600, 500], "floor_mm": [500, -100]},
                {"pixel": [700, 500], "floor_mm": [500, -200]},
            ],
        }), encoding="utf-8")
        with self.assertRaises(projection.CalibrationError):
            projection.load_camera_model()

        # 3. Oversized file (> MAX_CALIBRATION_BYTES)
        self.cal_path.write_bytes(b" " * (projection.MAX_CALIBRATION_BYTES + 10))
        with self.assertRaises(projection.CalibrationError):
            projection.load_camera_model()

        # 4. Symlink refused
        target = self.home / "real.json"
        target.write_text("{}", encoding="utf-8")
        self.cal_path.unlink()
        os.symlink(target, self.cal_path)
        with self.assertRaises(projection.CalibrationError):
            projection.load_camera_model()

    def test_default_profile_matches_qrevo_edge_3_pro_floor_geometry(self):
        self.assertEqual(projection.DEFAULT_EXTRINSICS["height_mm"], 65.0)
        self.assertEqual(projection.DEFAULT_EXTRINSICS["pitch_deg"], -6.0)
        model = projection.load_camera_model()  # no calibration.json -> default profile
        self.assertFalse(model.calibrated)
        native = (960, 540)
        # Observed flat-floor horizon ~58% down the native frame (was ~248 px with the old profile).
        self.assertAlmostEqual(model.horizon_y(image_size=native), 314.1, delta=1.0)
        self.assertAlmostEqual(model.horizon_y(), 418.9, delta=1.0)
        # Baseboard 1.61 m ahead was observed at v = 334 px; the old profile projected that row to 553 mm.
        _, v_board = model.floor_to_pixel(1610.0, 0.0, image_size=native)
        self.assertAlmostEqual(v_board, 333.0, delta=2.0)
        forward, _ = model.pixel_to_floor(480.0, 334.0, image_size=native)
        self.assertAlmostEqual(forward, 1610.0, delta=100.0)
        # Boxes at or above the floor horizon still fail closed.
        hy = model.horizon_y(image_size=native)
        for box in ([400, hy - 40, 560, hy - 5], [400, hy - 10, 560, hy + 10]):
            with self.assertRaises(projection.ProjectionError):
                projection.project_box(model, box, 0.0, 0.0, 0.0, native)

    def test_calibration_file_overrides_default_profile_and_corrupt_file_fails_closed(self):
        self.cal_path.write_text(json.dumps({
            "version": 1,
            "image_size": [1280, 720],
            "intrinsics": {"fx": 600.0, "fy": 600.0, "cx": 640.0, "cy": 360.0},
            "extrinsics": {"height_mm": 85.0, "pitch_deg": 5.0, "forward_offset_mm": 170.0, "left_offset_mm": 0.0},
        }), encoding="utf-8")
        calibrated = projection.load_camera_model()
        self.assertTrue(calibrated.calibrated)
        # The file's own geometry wins completely: horizon at cy - fy * tan(pitch).
        expected_hy = 360.0 - 600.0 * math.tan(math.radians(5.0))
        self.assertAlmostEqual(calibrated.horizon_y(), expected_hy, delta=0.5)
        self.assertGreater(abs(calibrated.horizon_y() - projection.default_camera_model().horizon_y()), 50.0)

        self.cal_path.write_text("{corrupt", encoding="utf-8")
        with self.assertRaises(projection.CalibrationError):
            projection.load_camera_model()

    def test_intrinsics_extrinsics_calibration_json_loads_cleanly(self):
        self.cal_path.write_text(json.dumps({
            "version": 1,
            "image_size": [1280, 720],
            "intrinsics": {"fx": 600.0, "fy": 600.0, "cx": 640.0, "cy": 360.0},
            "extrinsics": {"height_mm": 85.0, "pitch_deg": 5.0, "forward_offset_mm": 170.0, "left_offset_mm": 0.0},
        }), encoding="utf-8")
        model = projection.load_camera_model()
        self.assertTrue(model.calibrated)
        u, v = model.floor_to_pixel(1000.0, 200.0)
        res = projection.project_box(model, [u - 10, v - 8, u + 10, v + 8], 500.0, 500.0, 180.0)
        # Facing 180 deg (-x): forward 1000 -> -1000 in x, left 200 -> -200 in y
        self.assertAlmostEqual(res["target_mm"]["x"], -500, delta=5)
        self.assertAlmostEqual(res["target_mm"]["y"], 300, delta=5)


class SpotRobotTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(config, "HOME", self.home))
        self.enterContext(patch.object(config, "OUT_DIR", self.home / "out"))
        self.enterContext(patch.object(config, "RUN_DIR", self.home / "run"))
        self.enterContext(patch.object(config, "CALIBRATION_FILE", self.home / "calibration.json"))
        self.enterContext(patch.object(robot, "RUN_DIR", self.home / "run"))
        self.enterContext(patch.object(robot, "NAMES_FILE", self.home / "names.json"))
        config.ensure_home()

        self.enterContext(patch.object(cloud, "settings", return_value=("fixture", "fixture")))
        self.now = 100.0
        self.enterContext(patch.object(robot, "time", NS(monotonic=lambda: self.now)))

        self.helper = helper.Helper()
        self.r = self.helper.robot
        self.r.cloud = transport.Scheduler(self.home / "run" / "retry", self.r._eligible, clock=lambda: self.now)

        self.local = True
        self.trace: list[tuple[str, str]] = []
        self.params: list[object] = []
        self.on_write = None
        lan = NS(send_command=lambda op, **kw: self._write("lan", op, **kw))
        mqtt = NS(send_command=lambda op, **kw: self._write("mqtt", op, **kw))
        rpc = transport.PacedRpc(self.r.cloud, mqtt, lambda: lan if self.local else None)

        self.md = make_synthetic_map(
            width_mm=8000, height_mm=8000, left_mm=-1000, top_mm=-1000,
            rooms={1: (-500, -500, 6500, 6500)}, position=(2000, 1500, 0),
        )
        self.status = NS(
            state_name="idle",
            error_code_name="none",
            battery=88,
            fan_power=None,
            water_box_mode=None,
            mop_mode=None,
            refresh=lambda: rpc.send_command(C.GET_STATUS, params=None),
        )
        self.r.v1 = NS(
            command=NS(send=lambda op, params: rpc.send_command(op, params=params)),
            status=self.status,
            map_content=NS(refresh=AsyncMock(), map_data=self.md),
            rooms=NS(refresh=AsyncMock(), room_map={1: NS(name="Kitchen")}),
        )

        self.cam = self.r.camera = robot.Camera(NS(stop_preview=AsyncMock()))
        self.cam._pc = NS(close=AsyncMock())
        self.cam._started = True
        self.cam._got_frame.set()
        self.cam.open = AsyncMock()
        self.set_camera_image(Image.new("RGB", (1280, 720), (180, 150, 110)))

        # Controlled timer harness (matches tests/test_motion.py)
        self.timers: asyncio.Queue[float] = asyncio.Queue()
        self.deadlines: dict[object, float] = {}
        loop = self.enterContext(patch.object(robot, "asyncio", wraps=asyncio))
        loop.timeout = self._timeout
        loop.CancelledError = asyncio.CancelledError
        loop.sleep = AsyncMock()

        self.addAsyncCleanup(self.r.close)

    @asynccontextmanager
    async def _timeout(self, delay):
        async with asyncio.timeout(None) as timer:
            self.deadlines[timer] = self.now + delay
            self.timers.put_nowait(delay)
            try:
                yield
            finally:
                del self.deadlines[timer]

    def advance(self, seconds: float):
        self.now += seconds
        for timer, deadline in list(self.deadlines.items()):
            if self.now >= deadline:
                timer.reschedule(0)

    async def pop_timer(self, expected: float | None = None, *, advance: bool = False) -> float:
        delay = await asyncio.wait_for(self.timers.get(), 1.0)
        if expected is not None:
            self.assertAlmostEqual(delay, expected, places=2)
        if advance:
            self.advance(delay)
        return delay

    async def asyncSetUp(self):
        # A live camera keeps delivering frames of the current view between renders.
        self.ticker = asyncio.create_task(self._stream_frames())
        self.addAsyncCleanup(self._stop_ticker)

    async def _stream_frames(self):
        while True:
            await asyncio.sleep(0.002)
            if self.cam._latest is not None:
                self.cam.frame_no += 1
                self.cam.last_frame_at = self.now

    async def _stop_ticker(self):
        self.ticker.cancel()
        await asyncio.gather(self.ticker, return_exceptions=True)

    async def _write(self, route: str, op: str, params=None):
        self.trace.append((route, op))
        self.params.append(params)
        # Like the firmware, report manual mode once driving starts and idle once it ends.
        if op == "app_rc_start":
            self.status.state_name = "manual_mode"
        elif op == "app_rc_end" and self.status.state_name == "manual_mode":
            self.status.state_name = "idle"
        if self.on_write:
            self.on_write(op, params)
        return ["ok"]

    def set_camera_image(self, image: Image.Image) -> None:
        self.cam.frame_no += 1
        self.cam.last_frame_at = self.now
        self.cam._latest = VideoFrame.from_image(image)

    async def _handle_request(self, cmd: str, args: dict, private: dict | None = None) -> dict:
        reader = asyncio.StreamReader(limit=2**24)
        payload = {"cmd": cmd, "args": args}
        if private:
            payload["private"] = private
        reader.feed_data((json.dumps(payload) + "\n").encode())
        writer = Mock(drain=AsyncMock())
        await self.helper.handle(reader, writer)
        return json.loads(writer.write.call_args.args[0])

    async def test_spot_inspect_prescreen_speed_ranking_1to1_crops_and_privacy(self):
        model = projection.default_camera_model()
        pose_x, pose_y, heading = 2000.0, 1500.0, 0.0
        self.md.vacuum_position = NS(x=pose_x, y=pose_y, a=heading)

        # Crumb patch (rich dark-chocolate brown) at world (2920, 1380) -> local (920, -120)
        crumb_rgb = (68, 34, 18)
        true_wx, true_wy = 2920.0, 1380.0
        # Different-colored distractor patch (bright teal) at local (800, 260) + white glare spot
        teal_wx, teal_wy = 2800.0, 1760.0
        glare_u, glare_v = model.floor_to_pixel(650.0, -240.0)
        scene = _render_floor_scene(
            model, pose_x, pose_y, heading,
            patches=[
                (true_wx, true_wy, 42.0, crumb_rgb),
                (teal_wx, teal_wy, 48.0, (25, 190, 210)),
            ],
            pixel_distractors=[
                (int(glare_u - 25), int(glare_v - 18), int(glare_u + 25), int(glare_v + 18), (250, 250, 248)),
            ],
        )
        self.set_camera_image(scene)
        ref_bytes = _make_reference_photo(crumb_rgb)
        secret_photo_path = "/Users/private-owner/Photos/kitchen_crumbs_secret.jpg"
        photo_b64 = base64.b64encode(ref_bytes).decode("ascii")

        t0 = time.perf_counter()
        resp = await self._handle_request(
            "spot-inspect",
            {"photo": secret_photo_path},  # even if a caller mistakenly put a path in args, Viewer must strip it!
            private={"photo_b64": photo_b64},
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        self.assertTrue(resp["ok"], resp)
        result = resp["result"]

        # Performance: local pre-screen < 100 ms
        self.assertLess(result["prescreen_ms"], 100.0, f"prescreen_ms={result['prescreen_ms']}, wall_ms={wall_ms:.1f}")
        self.assertTrue(result["map_fresh"])
        self.assertFalse(result["calibrated"])
        self.assertTrue(result["crops"])

        # Private 0700 sheet directory and 0600 files
        overview_path = Path(result["image"])
        self.assertTrue(overview_path.exists())
        self.assertEqual(overview_path.parent.stat().st_mode & 0o777, 0o700)
        self.assertEqual(overview_path.stat().st_mode & 0o777, 0o600)

        # Matching crumb patch ranked #1 with 1:1 native-resolution crop
        top = result["crops"][0]
        crop_path = Path(top["crop_image"])
        self.assertTrue(crop_path.exists())
        self.assertEqual(crop_path.stat().st_mode & 0o777, 0o600)
        self.assertIn("photo_match", top["local_flags"])
        with Image.open(crop_path) as crop_im:
            cl, ct, cr, cb = top["crop_box_px"]
            self.assertEqual(crop_im.size, (cr - cl, cb - ct))

        # Top candidate's box encloses the projected crumb center and projects within < 25 mm
        u_true, v_true = model.floor_to_pixel(920.0, -120.0)
        bl, bt, br, bb = top["box_px"]
        self.assertTrue(bl <= u_true <= br and bt <= v_true <= bb, f"true={(u_true, v_true)} not in {top['box_px']}")
        err_mm = math.hypot(top["projected_mm"]["x"] - true_wx, top["projected_mm"]["y"] - true_wy)
        self.assertLess(err_mm, 25.0)

        # project-box using the returned inspection_id succeeds cleanly
        proj_resp = await self._handle_request(
            "project-box",
            {"box": top["box_px"], "margin_mm": 300},
            private={"from": result["inspection_id"]},
        )
        self.assertTrue(proj_resp["ok"], proj_resp)
        proj = proj_resp["result"]
        self.assertLess(math.hypot(proj["target_mm"]["x"] - true_wx, proj["target_mm"]["y"] - true_wy), 25.0)
        zx0, zy0, zx1, zy1 = proj["zone_mm"]
        self.assertGreaterEqual(zx1 - zx0, 600)
        self.assertGreaterEqual(zy1 - zy0, 600)

        # Privacy check: Viewer activity & CloudLink status payload contain zero paths, base64, or tokens
        link = self.helper.cloud
        link._call = AsyncMock()
        await link._push_status()
        pushed = json.dumps(link._call.call_args.args[-1])
        activity_dump = json.dumps(list(self.helper.viewer.activity))
        for secret in (
            secret_photo_path,
            "kitchen_crumbs_secret",
            result["inspection_id"],
            str(self.home),
            overview_path.name,
            crop_path.name,
            photo_b64[:24],
            "observations",
            ".jpg",
            "crop-",
        ):
            self.assertNotIn(secret, activity_dump)
            self.assertNotIn(secret, pushed)

    async def test_project_box_refuses_stale_map_moved_generation_and_corrupt_calibration(self):
        model = projection.default_camera_model()
        pose_x, pose_y, heading = 2000.0, 1500.0, 0.0
        self.md.vacuum_position = NS(x=pose_x, y=pose_y, a=heading)
        u, v = model.floor_to_pixel(900.0, 0.0)
        good_box = [u - 20, v - 12, u + 20, v + 12]

        # 1. No snapshot yet -> map_fresh is False -> project-box refuses
        with self.assertRaisesRegex(RuntimeError, "map_fresh=false|stale"):
            await self.r.project_box(good_box)

        # Run spot-inspect to establish fresh stationary inspection
        insp = await self.r.spot_inspect()
        insp_id = insp["inspection_id"]
        ok = await self.r.project_box(good_box, from_inspection=insp_id)
        self.assertAlmostEqual(ok["target_mm"]["x"], 2900, delta=10)

        # 2. Corrupt calibration.json -> refuses and emits no coordinates
        config.CALIBRATION_FILE.write_text("{corrupt", encoding="utf-8")
        with self.assertRaises(projection.CalibrationError):
            await self.r.project_box(good_box, from_inspection=insp_id)
        config.CALIBRATION_FILE.unlink()

        # 3. Stale snapshot (age > 15s) without an inspection ID -> map_fresh False -> refuses.
        # (With --from, a stationary robot is re-checked instead: see the re-validation tests.)
        self.now += 16.0
        with self.assertRaisesRegex(RuntimeError, "map_fresh=false|stale"):
            await self.r.project_box(good_box)
        self.now -= 16.0

        # 4. Snapshot marked non-stationary -> refuses
        self.r.snapshot.stationary = False
        with self.assertRaisesRegex(RuntimeError, "map_fresh=false|stale"):
            await self.r.project_box(good_box, from_inspection=insp_id)
        self.r.snapshot.stationary = True

        # 5. Robot moved (_generation changed after spot-inspect) -> refuses
        self.r._generation += 1
        with self.assertRaisesRegex(RuntimeError, "Robot moved"):
            await self.r.project_box(good_box, from_inspection=insp_id)

    async def test_spot_scan_4_headings_finds_mess_90_deg_left_and_distant_reapproach(self):
        model = projection.default_camera_model()
        pose_x, pose_y = 2000.0, 1500.0
        sim_heading = 0.0
        self.md.vacuum_position = NS(x=pose_x, y=pose_y, a=sim_heading)

        # Target mess sits 90 deg to the LEFT of heading 0: world (2000, 2450) -> 950 mm straight ahead at heading 90!
        mess_rgb = (175, 45, 30)
        mess_wx, mess_wy = 2000.0, 2450.0
        # Also place a distant sighting at 2200 mm straight ahead of heading 2 (180 deg, along -x): world (-200, 1500)
        distant_rgb = (30, 80, 175)
        distant_wx, distant_wy = -200.0, 1500.0

        def render_for_current_heading():
            img = _render_floor_scene(
                model, pose_x, pose_y, sim_heading,
                patches=[
                    (mess_wx, mess_wy, 45.0, mess_rgb),
                    (distant_wx, distant_wy, 65.0, distant_rgb),
                ],
            )
            self.set_camera_image(img)

        render_for_current_heading()

        rc_moves = []

        def on_write(op, params):
            nonlocal sim_heading
            if op == "app_rc_move":
                p = params[0]
                rc_moves.append(p)
                delta_deg = math.degrees(p["omega"]) * (p["duration"] / 1000.0)
                sim_heading = projection._wrap_deg(sim_heading + delta_deg)
                self.md.vacuum_position = NS(x=pose_x, y=pose_y, a=round(sim_heading, 2))
                render_for_current_heading()

        self.on_write = on_write
        ref_bytes = _make_reference_photo(mess_rgb)

        task = asyncio.create_task(self.r.spot_scan(headings=4, photo_bytes=ref_bytes))
        # Step 1: cold app_rc_start warm-up (RC_WARMUP_S), app_rc_move wait (2.2s), settle wait (0.4s)
        await self.pop_timer(robot.RC_WARMUP_S, advance=True)
        await self.pop_timer(2.2, advance=True)
        await self.pop_timer(robot.SPOT_SCAN_SETTLE_S, advance=True)
        # Step 2: app_rc_move wait (2.2s), settle wait (0.4s)
        await self.pop_timer(2.2, advance=True)
        await self.pop_timer(robot.SPOT_SCAN_SETTLE_S, advance=True)
        # Step 3: app_rc_move wait (2.2s), settle wait (0.4s)
        await self.pop_timer(2.2, advance=True)
        await self.pop_timer(robot.SPOT_SCAN_SETTLE_S, advance=True)

        scan = await asyncio.wait_for(task, 2.0)

        # Strictly in-place rotation (velocity == 0) across 3 x 90 deg steps, then clean app_rc_end
        self.assertEqual(len(rc_moves), 3)
        self.assertTrue(all(m["velocity"] == 0.0 for m in rc_moves))
        self.assertTrue(all(m["omega"] > 0.0 for m in rc_moves))
        ops = [op for _, op in self.trace]
        self.assertIn("app_rc_end", ops)
        self.assertFalse(self.r._rc_active)
        self.assertTrue(scan["heading_reconciled"])
        self.assertTrue(scan["map_fresh"])
        self.assertEqual(len(scan["headings"]), 4)
        self.assertTrue(Path(scan["image"]).exists())

        # Mess ranked #1 at heading index 1 (90 deg left of initial heading 0)
        top = scan["crops"][0]
        self.assertEqual(top["heading_index"], 1)
        self.assertAlmostEqual(top["heading_deg"], 90.0, delta=1.0)
        self.assertFalse(top["reapproach_only"])

        # Distant sighting at heading 2 (2200 mm) gets reapproach_only=True & 1.0 m standoff point
        distant_hits = [c for c in scan["crops"] if c["heading_index"] == 2]
        self.assertTrue(distant_hits, f"Expected distant hit at heading 2 in {scan['crops']}")
        dhit = distant_hits[0]
        self.assertTrue(dhit["reapproach_only"])
        self.assertIsNone(dhit["suggested_zone_mm"])
        self.assertIsNotNone(dhit["reapproach_mm"])
        # At 2.2 m one pixel row spans ~100 mm of floor, so a far sighting is only a coarse
        # re-approach hint (the close-range lock-on below is held to < 50 mm).
        self.assertAlmostEqual(dhit["reapproach_mm"]["x"], 800, delta=200)
        self.assertAlmostEqual(dhit["reapproach_mm"]["y"], 1500, delta=60)

        # project-box --from SCAN_ID --heading 1 maps to true world (2000, 2450) within < 50 mm without rotating back
        proj = await self.r.project_box(
            top["box_px"],
            margin_mm=300,
            from_inspection=scan["scan_id"],
            heading_index=1,
        )
        err_mm = math.hypot(proj["target_mm"]["x"] - mess_wx, proj["target_mm"]["y"] - mess_wy)
        self.assertLess(err_mm, 50.0, f"err_mm={err_mm}, proj={proj}")
        self.assertEqual(proj["heading_index"], 1)
        zx0, zy0, zx1, zy1 = proj["zone_mm"]
        self.assertGreaterEqual(zx1 - zx0, 600)
        self.assertGreaterEqual(zy1 - zy0, 600)

    async def test_negative_mid_job_cloud_busy_and_stop_interrupts_spot_scan(self):
        # 1. Active cleaning job -> refuses spot-inspect & spot-scan WITHOUT toggling camera preview
        self.cam._started = False
        self.cam._pc = None
        self.cam._got_frame.clear()
        self.status.state_name = "cleaning"

        with self.assertRaisesRegex(RuntimeError, "stationary"):
            await self.r.spot_inspect()
        with self.assertRaisesRegex(RuntimeError, "stationary"):
            await self.r.spot_scan(headings=4)
        self.cam.open.assert_not_awaited()
        self.assertNotIn("app_rc_start", [op for _, op in self.trace])

        # 2. CloudBusy blocks stationary confirmation -> raises CloudBusy WITHOUT toggling camera preview
        self.status.state_name = "idle"
        self.local = False
        self.r.cloud._until = self.now + 60.0
        with self.assertRaises(transport.CloudBusy):
            await self.r.spot_inspect()
        with self.assertRaises(transport.CloudBusy):
            await self.r.spot_scan(headings=4)
        self.cam.open.assert_not_awaited()

        # 3. Invalid headings count rejected before any I/O
        self.r.cloud._until = 0.0
        self.local = True
        for bad_h in (1, 7, 0, True, "4"):
            with self.assertRaises(ValueError):
                await self.r.spot_scan(headings=bad_h)  # type: ignore[arg-type]

        # 4. Mid-scan stop interrupts rotation immediately and exits manual mode cleanly via app_rc_end
        self.trace.clear()
        self.cam._started = True
        self.cam._pc = NS(close=AsyncMock())
        self.cam._got_frame.set()
        self.set_camera_image(Image.new("RGB", (1280, 720), (180, 150, 110)))

        scan_task = asyncio.create_task(self.r.spot_scan(headings=4))
        # Let step 1 start manual mode and begin first rotation burst
        await self.pop_timer(robot.RC_WARMUP_S, advance=True)
        await self.pop_timer(2.2, advance=False)
        # Interrupt mid-rotation with stop!
        stop_res = await asyncio.wait_for(self.r.stop(), 1.0)
        self.assertEqual(stop_res, {"stopped": "manual driving ended"})
        with self.assertRaises(robot.MoveInterrupted):
            await asyncio.wait_for(scan_task, 1.0)
        self.assertFalse(self.r._rc_active)
        ops = [op for _, op in self.trace]
        self.assertEqual(ops.count("app_rc_move"), 1)
        self.assertEqual(ops.count("app_rc_end"), 1)
        self.assertGreater(ops.index("app_rc_end"), ops.index("app_rc_move"))

    # ---- live-hardware findings: RC warm-up, fresh frames, stationary exit, re-validation ----
    async def _drive(self, task: asyncio.Task, delays: list[float] | None = None, on_timer=None):
        """Advance every robot timer as soon as it is armed until the task finishes."""
        while not task.done():
            getter = asyncio.ensure_future(self.timers.get())
            done, _ = await asyncio.wait({task, getter}, timeout=5.0, return_when=asyncio.FIRST_COMPLETED)
            if getter not in done:
                getter.cancel()
                await asyncio.gather(getter, return_exceptions=True)
                if not done:
                    self.fail("robot task neither finished nor armed a timer")
                continue
            delay = getter.result()
            if delays is not None:
                delays.append(delay)
            self.advance(delay)
            if on_timer:
                on_timer(delay)
        return await task

    def _scan_world(self, *, lag_frames: bool = False, ignore_first_pivot: bool = False,
                    exit_lag_polls: int = 0):
        """Robot at (2000, 1500) facing 0 deg; a mess sits 950 mm away at heading 90 deg.

        lag_frames: the rotated view reaches the stream only after the pivot settles.
        ignore_first_pivot: firmware accepts the first app_rc_move but does not turn (cold start).
        exit_lag_polls: status keeps reading manual_mode for this many reads after app_rc_end.
        """
        model = projection.default_camera_model()
        pose_x, pose_y = 2000.0, 1500.0
        world = NS(heading=0.0, moves=0, exit_reads=0, mess=(2000.0, 2450.0), pending_render=False)
        self.md.vacuum_position = NS(x=pose_x, y=pose_y, a=0.0)
        mess_rgb = (175, 45, 30)

        def render():
            self.set_camera_image(_render_floor_scene(
                model, pose_x, pose_y, world.heading, patches=[(*world.mess, 45.0, mess_rgb)]))

        def on_write(op, params):
            if op == "app_rc_move":
                world.moves += 1
                if not (ignore_first_pivot and world.moves == 1):
                    p = params[0]
                    world.heading = projection._wrap_deg(
                        world.heading + math.degrees(p["omega"]) * (p["duration"] / 1000.0))
                self.md.vacuum_position = NS(x=pose_x, y=pose_y, a=round(world.heading, 2))
                if lag_frames:
                    world.pending_render = True
                else:
                    render()
            elif op == "app_rc_end" and exit_lag_polls:
                self.status.state_name = "manual_mode"
            elif (op == C.GET_STATUS and exit_lag_polls and self.status.state_name == "manual_mode"
                  and not self.r._rc_active):
                world.exit_reads += 1
                if world.exit_reads > exit_lag_polls:
                    self.status.state_name = "idle"

        def on_timer(delay):
            # The settled view arrives on the stream shortly after the settle wait ends.
            if world.pending_render and delay == robot.SPOT_SCAN_SETTLE_S:
                world.pending_render = False
                asyncio.get_running_loop().call_later(0.01, render)

        render()
        self.on_write = on_write
        return world, _make_reference_photo(mess_rgb), on_timer

    async def test_spot_scan_uses_post_pivot_frames_and_confirms_stationary_exit(self):
        await self._stop_ticker()  # frames arrive only when the stream delivers a new view
        world, ref, on_timer = self._scan_world(lag_frames=True, exit_lag_polls=2)
        delays: list[float] = []
        task = asyncio.create_task(self.r.spot_scan(headings=4, photo_bytes=ref))
        scan = await self._drive(task, delays, on_timer)

        # Cold manual start pays the warm-up once; later pivots reuse manual mode.
        self.assertEqual(delays.count(robot.RC_WARMUP_S), 1)
        self.assertEqual(delays[0], robot.RC_WARMUP_S)
        # Two status reads still said manual_mode after app_rc_end before the robot read idle.
        self.assertEqual(delays.count(robot.RC_EXIT_POLL_S), 2)
        ops = [op for _, op in self.trace]
        end = ops.index("app_rc_end")
        self.assertEqual(ops[end + 1:].count(C.GET_STATUS), 3)
        self.assertTrue(scan["map_fresh"])
        self.assertTrue(scan["heading_reconciled"])
        self.assertNotIn("warning", scan)
        # Each heading used the settled view: the mess is found at heading 1, not one heading late.
        self.assertTrue(scan["crops"])
        self.assertEqual(scan["crops"][0]["heading_index"], 1)

    async def test_spot_scan_warns_when_no_new_frame_arrives_after_a_pivot(self):
        await self._stop_ticker()
        self.enterContext(patch.object(robot, "SPOT_SCAN_FRAME_TIMEOUT_S", 0.05))
        world, ref, _ = self._scan_world()
        self.on_write = None  # the robot turns but the stream freezes on the first view
        task = asyncio.create_task(self.r.spot_scan(headings=3, photo_bytes=ref))
        scan = await self._drive(task)
        self.assertIn("warning", scan)
        self.assertIn("heading(s) 1, 2", scan["warning"])

    async def test_spot_scan_heading_drift_warns_and_blocks_later_projection(self):
        world, ref, on_timer = self._scan_world(ignore_first_pivot=True)
        task = asyncio.create_task(self.r.spot_scan(headings=4, photo_bytes=ref))
        scan = await self._drive(task, None, on_timer)
        self.assertAlmostEqual(world.heading, 180.0, delta=1.0)  # 3 x 90 commanded, first pivot ignored
        self.assertFalse(scan["heading_reconciled"])
        self.assertIn("warning", scan)
        self.assertIn("deviated by 90 deg", scan["warning"])
        # The unverified final heading never passes a stationary re-validation.
        u, v = projection.default_camera_model().floor_to_pixel(900.0, 0.0)
        self.now += 20.0
        with self.assertRaisesRegex(RuntimeError, "Robot moved"):
            await self.r.project_box([u - 20, v - 12, u + 20, v + 12], from_inspection=scan["scan_id"],
                                     heading_index=3)

    async def test_spot_scan_map_not_fresh_when_robot_never_settles_after_manual_exit(self):
        world, ref, on_timer = self._scan_world(exit_lag_polls=10_000)
        delays: list[float] = []
        task = asyncio.create_task(self.r.spot_scan(headings=2, photo_bytes=ref))
        scan = await self._drive(task, delays, on_timer)
        polls = 1 + math.ceil(robot.RC_EXIT_TIMEOUT_S / robot.RC_EXIT_POLL_S)
        self.assertEqual(delays.count(robot.RC_EXIT_POLL_S), polls - 1)
        self.assertFalse(scan["map_fresh"])

    async def test_project_box_from_scan_revalidates_against_final_heading_after_15s(self):
        world, ref, on_timer = self._scan_world()
        task = asyncio.create_task(self.r.spot_scan(headings=4, photo_bytes=ref))
        scan = await self._drive(task, None, on_timer)
        self.assertTrue(scan["map_fresh"])
        top = scan["crops"][0]
        self.assertEqual(top["heading_index"], 1)

        # The robot rests at heading 270, not the scan's base heading 0.
        self.now += 25.0
        self.trace.clear()
        proj = await self.r.project_box(top["box_px"], from_inspection=scan["scan_id"], heading_index=1)
        self.assertIn(C.GET_STATUS, [op for _, op in self.trace])
        self.assertTrue(proj["map_fresh"])
        err = math.hypot(proj["target_mm"]["x"] - world.mess[0], proj["target_mm"]["y"] - world.mess[1])
        self.assertLess(err, 50.0)

        # A scan whose resting heading drifted more than 5 deg is refused.
        await asyncio.sleep(0.01)  # let the live stream deliver a frame at the new clock time
        scan2 = await self._drive(asyncio.create_task(self.r.spot_scan(headings=4, photo_bytes=ref)), None, on_timer)
        self.md.vacuum_position = NS(x=2000, y=1500, a=projection._wrap_deg(world.heading + 6.0))
        self.now += 25.0
        with self.assertRaisesRegex(RuntimeError, "Robot moved"):
            await self.r.project_box(top["box_px"], from_inspection=scan2["scan_id"], heading_index=1)

    async def _inspect_at_origin(self) -> tuple[str, list[float]]:
        model = projection.default_camera_model()
        self.md.vacuum_position = NS(x=2000.0, y=1500.0, a=0.0)
        self.set_camera_image(_render_floor_scene(model, 2000.0, 1500.0, 0.0,
                                                  patches=[(2900.0, 1500.0, 42.0, (68, 34, 18))]))
        insp = await self.r.spot_inspect()
        u, v = model.floor_to_pixel(900.0, 0.0)
        return insp["inspection_id"], [u - 20, v - 12, u + 20, v + 12]

    async def test_project_box_from_inspect_revalidates_stationary_pose_after_15s(self):
        insp_id, box = await self._inspect_at_origin()
        refreshes = self.r.v1.map_content.refresh.await_count

        # 30 s spent reading crops while the robot stayed idle: re-checked, then allowed.
        self.now += 30.0
        self.trace.clear()
        res = await self.r.project_box(box, from_inspection=insp_id)
        self.assertTrue(res["map_fresh"])
        self.assertAlmostEqual(res["target_mm"]["x"], 2900, delta=10)
        self.assertEqual([op for _, op in self.trace], [C.GET_STATUS])
        self.assertEqual(self.r.v1.map_content.refresh.await_count, refreshes + 1)

        # The re-checked inspection stays usable without another refresh while the map is fresh.
        self.trace.clear()
        await self.r.project_box(box, from_inspection=insp_id)
        self.assertEqual(self.trace, [])

        # Small LiDAR jitter (36 mm, 3 deg) is tolerated; the frame's own pose is still used.
        self.now += 30.0
        self.md.vacuum_position = NS(x=2030.0, y=1520.0, a=3.0)
        res = await self.r.project_box(box, from_inspection=insp_id)
        self.assertAlmostEqual(res["target_mm"]["x"], 2900, delta=10)
        self.assertEqual(res["pose"], {"x": 2000, "y": 1500, "heading": 0.0})

    async def test_project_box_from_inspect_fails_closed_on_drift_motion_and_ttl(self):
        # 1. Carried 60 mm while idle -> refused.
        insp_id, box = await self._inspect_at_origin()
        self.now += 20.0
        self.md.vacuum_position = NS(x=2060.0, y=1500.0, a=0.0)
        with self.assertRaisesRegex(RuntimeError, "Robot moved"):
            await self.r.project_box(box, from_inspection=insp_id)
        # ... and the inspection stays unusable afterwards.
        with self.assertRaisesRegex(RuntimeError, "Robot moved"):
            await self.r.project_box(box, from_inspection=insp_id)

        # 2. Bumped 6 deg -> refused.
        insp_id, box = await self._inspect_at_origin()
        self.now += 20.0
        self.md.vacuum_position = NS(x=2000.0, y=1500.0, a=6.0)
        with self.assertRaisesRegex(RuntimeError, "Robot moved"):
            await self.r.project_box(box, from_inspection=insp_id)

        # 3. Older than the 120 s TTL -> refused without any refresh.
        insp_id, box = await self._inspect_at_origin()
        self.now += robot.INSPECTION_TTL_S + 1.0
        self.trace.clear()
        with self.assertRaisesRegex(RuntimeError, "Inspection expired"):
            await self.r.project_box(box, from_inspection=insp_id)
        self.assertEqual(self.trace, [])

        # 4. The fresh status read shows a job started -> refused.
        insp_id, box = await self._inspect_at_origin()
        self.now += 20.0

        def job_started(op, params):
            if op == C.GET_STATUS:
                self.status.state_name = "going_to_target"

        self.on_write = job_started
        with self.assertRaisesRegex(RuntimeError, "Robot moved|stationary"):
            await self.r.project_box(box, from_inspection=insp_id)
        self.on_write = None
        self.status.state_name = "idle"

        # 5. Snapshot already marked non-stationary -> refused immediately, no refresh.
        insp_id, box = await self._inspect_at_origin()
        self.now += 20.0
        self.r.snapshot.stationary = False
        self.trace.clear()
        with self.assertRaisesRegex(RuntimeError, "map_fresh=false"):
            await self.r.project_box(box, from_inspection=insp_id)
        self.assertEqual(self.trace, [])

        # 6. A command since the inspection (new generation) -> refused before anything else.
        insp_id, box = await self._inspect_at_origin()
        self.now += 20.0
        self.r._generation += 1
        self.trace.clear()
        with self.assertRaisesRegex(RuntimeError, "Robot moved"):
            await self.r.project_box(box, from_inspection=insp_id)
        self.assertEqual(self.trace, [])

    async def test_camera_off_preserved_mid_job_and_bounded_staged_retention(self):
        # Camera suppressed + active job -> refused without lifting camera_suppressed
        self.r.camera_suppressed = True
        self.cam._started = False
        self.cam._pc = None
        self.cam._got_frame.clear()
        self.status.state_name = "cleaning"
        with self.assertRaisesRegex(RuntimeError, "stationary"):
            await self.r.spot_inspect()
        self.assertTrue(self.r.camera_suppressed)
        self.cam.open.assert_not_awaited()

        # Bounded staged file retention & restart sweep
        self.r.camera_suppressed = False
        self.status.state_name = "idle"
        self.cam._started = True
        self.cam._pc = NS(close=AsyncMock())
        self.cam._got_frame.set()
        model = projection.default_camera_model()
        scene = _render_floor_scene(
            model, 2000.0, 1500.0, 0.0,
            patches=[
                (2900.0, 1500.0, 40.0, (60, 30, 15)),
                (2750.0, 1750.0, 40.0, (40, 120, 40)),
                (2750.0, 1250.0, 40.0, (40, 40, 150)),
            ],
        )
        self.set_camera_image(scene)
        for _ in range(9):
            await self.r.spot_inspect()
        sheet_dir = config.sheet_directory()
        self.assertLessEqual(len(list(sheet_dir.iterdir())), spot.MAX_STAGED_FILES)
        config.sheet_directory(restart=True)
        self.assertEqual(list(sheet_dir.iterdir()), [])

    async def test_failed_project_box_and_spot_scan_privacy_in_viewer(self):
        secret_token = "super-secret-scan-id-98765"
        secret_path = "/Users/owner/private-photo-secret.jpg"
        with self.assertLogs(helper.LOG, "WARNING"):
            resp1 = await self._handle_request(
                "project-box",
                {"box": [500, 430, 600, 500], "margin_mm": 300},
                private={"from": secret_token},
            )
            resp2 = await self._handle_request(
                "spot-scan",
                {"headings": 9, "photo": secret_path},
                private={"photo_b64": "not-base64"},
            )
        self.assertFalse(resp1["ok"])
        self.assertFalse(resp2["ok"])
        activity_dump = json.dumps(list(self.helper.viewer.activity))
        for secret in (secret_token, secret_path, "not-base64", "private-photo-secret"):
            self.assertNotIn(secret, activity_dump)


class SpotCliTests(unittest.TestCase):
    def test_cli_parses_spot_inspect_spot_scan_project_box_and_calibrate(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(config, "HOME", home))
        self.enterContext(patch.object(config, "OUT_DIR", home / "out"))
        self.enterContext(patch.object(config, "RUN_DIR", home / "run"))
        self.enterContext(patch.object(config, "CALIBRATION_FILE", home / "calibration.json"))

        photo_file = home / "ref.jpg"
        photo_bytes = _make_reference_photo((80, 40, 20))
        photo_file.write_bytes(photo_bytes)

        calls = []
        self.enterContext(patch.object(cli, "call", side_effect=lambda cmd, **kw: calls.append((cmd, kw))))

        for argv in (
            ["roborock-agent", "spot-inspect", "--photo", str(photo_file)],
            ["roborock-agent", "spot-scan", "--headings", "4", "--photo", str(photo_file)],
            ["roborock-agent", "project-box", "512", "430", "610", "505", "--margin-mm", "300", "--from", "scan123", "--heading", "1"],
        ):
            with patch("sys.argv", argv):
                cli._main()

        expected_b64 = base64.b64encode(photo_bytes).decode("ascii")
        self.assertEqual(calls[0], ("spot-inspect", {"photo_b64": expected_b64}))
        self.assertEqual(calls[1], ("spot-scan", {"headings": 4, "photo_b64": expected_b64}))
        self.assertEqual(calls[2], ("project-box", {
            "box": [512.0, 430.0, 610.0, 505.0],
            "margin_mm": 300,
            "heading": 1,
            "from": "scan123",
        }))
        # Ensure raw photo path is never passed in CLI call args
        self.assertNotIn(str(photo_file), json.dumps(calls))

        # Test local calibrate write, verify, and reset via CLI
        model = projection.default_camera_model()
        pts_specs = []
        for f, l in ((500, 200), (500, -200), (1300, 350), (1300, -350)):
            u, v = model.floor_to_pixel(f, l)
            pts_specs.append(f"{u:.2f},{v:.2f}={f},{l}")
        buf = io.StringIO()
        with patch("sys.argv", ["roborock-agent", "calibrate", "--points", *pts_specs]), redirect_stdout(buf):
            cli._main()
        cal_out = json.loads(buf.getvalue())
        self.assertTrue(cal_out["calibrated"])
        self.assertTrue(cal_out["verified"])
        self.assertTrue((home / "calibration.json").exists())

        buf = io.StringIO()
        with patch("sys.argv", ["roborock-agent", "calibrate", "--reset"]), redirect_stdout(buf):
            cli._main()
        reset_out = json.loads(buf.getvalue())
        self.assertFalse(reset_out["calibrated"])
        self.assertTrue(reset_out["reset"])
        self.assertFalse((home / "calibration.json").exists())

        # Corrupt calibration.json rejected cleanly by CLI calibrate --verify
        (home / "calibration.json").write_text("{corrupt", encoding="utf-8")
        buf = io.StringIO()
        with patch("sys.argv", ["roborock-agent", "calibrate", "--verify"]), redirect_stdout(buf):
            with self.assertRaises(SystemExit) as cm:
                cli._main()
        self.assertEqual(cm.exception.code, 1)
        self.assertIn("CalibrationError", json.loads(buf.getvalue())["error"])

    def test_cli_unknown_command_for_spot_commands_prints_upgrade_hint(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        auth = home / "auth.json"
        auth.write_text("{}")
        self.enterContext(patch.object(config, "AUTH_FILE", auth))
        self.enterContext(patch.object(cli, "_helper_alive", return_value=True))
        for cmd in ("spot-inspect", "spot-scan", "project-box"):
            self.enterContext(
                patch.object(
                    cli,
                    "_request",
                    AsyncMock(return_value={"ok": False, "error": f"ValueError: Unknown command: {cmd}"}),
                )
            )
            buf = io.StringIO()
            with redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
                cli.call(cmd)
            self.assertEqual(cm.exception.code, 1)
            err = json.loads(buf.getvalue())["error"]
            self.assertIn(f"does not support '{cmd}'", err)
            self.assertIn("roborock-agent quit", err)


if __name__ == "__main__":
    unittest.main()
