"""End-to-end offline closed-loop spot-cleanup journey tests.

Exercises the real CLI subprocesses over a Unix socket against a real helper.Helper
with synthetic PIL camera frames, synthetic Roborock maps, fake LAN/MQTT wires, and
compressed wait timers (no physical hardware, no live camera, no network calls).

Run standalone:
    PYTHONPATH=src python -m unittest discover -s tests -p test_spot_journey.py -v
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

from av import VideoFrame
from PIL import Image, ImageDraw
from roborock.roborock_typing import RoborockCommand as C
from vacuum_map_parser_base.map_data import Point

from roborock_agent import cloud, config, helper, projection, robot, transport

from tests.test_motion import make_synthetic_map

# Fail closed even if the test server disappears. Never fork a real helper.
CLI_HARNESS = """
from roborock_agent import cli
def forbidden():
    raise AssertionError("no helper launch in spot journey test")
cli._start_helper = forbidden
cli.main()
"""

CRUMB_RGB = (68, 34, 18)
FLOOR_RGB = (182, 148, 108)
TRUE_SPOT_MM = (3200.0, -800.0)


def _render_spot_frame(
    model: projection.CameraModel,
    pose_x: float,
    pose_y: float,
    heading_deg: float,
    *,
    width: int = 1280,
    height: int = 720,
    crumbs: list[tuple[float, float, float]] = (),
    wet_spills: list[tuple[float, float, float]] = (),
    cables: list[tuple[float, float]] = (),
) -> Image.Image:
    """Render a 1280x720 synthetic floor frame from the robot's current pose."""
    hy = int(round(model.horizon_y(image_size=(width, height)) or (height * 0.45)))
    img = Image.new("RGB", (width, height), (216, 212, 204))
    draw = ImageDraw.Draw(img)

    # Textured wood-plank floor below the horizon.
    draw.rectangle([0, max(0, hy), width, height], fill=FLOOR_RGB)
    for y in range(max(0, hy), height, 28):
        tone = (176, 142, 102) if ((y // 28) % 2 == 0) else (186, 152, 112)
        draw.rectangle([0, y, width, min(height, y + 14)], fill=tone)

    def project_patch(wx: float, wy: float, radius_mm: float):
        fwd, left = projection.world_to_robot_local(wx, wy, pose_x, pose_y, heading_deg)
        if fwd <= 140.0 or math.hypot(fwd, left) > 2750.0:
            return None
        try:
            u_c, v_c = model.floor_to_pixel(fwd, left, (width, height))
        except projection.ProjectionError:
            return None
        if not (24 <= u_c < width - 24 and max(0, hy + 6) <= v_c < height - 16):
            return None
        pts_u, pts_v = [u_c], [v_c]
        for df, dl in ((radius_mm, 0), (-radius_mm, 0), (0, radius_mm), (0, -radius_mm)):
            if fwd + df <= 120.0:
                continue
            try:
                pu, pv = model.floor_to_pixel(fwd + df, left + dl, (width, height))
                pts_u.append(pu)
                pts_v.append(pv)
            except projection.ProjectionError:
                continue
        rx = max(14.0, (max(pts_u) - min(pts_u)) / 2.0)
        ry = max(12.0, (max(pts_v) - min(pts_v)) / 2.0)
        return u_c, v_c, rx, ry

    for wx, wy, rad_mm in crumbs:
        proj = project_patch(wx, wy, rad_mm)
        if proj is None:
            continue
        u_c, v_c, rx, ry = proj
        draw.ellipse([u_c - rx, v_c - ry, u_c + rx, v_c + ry], fill=CRUMB_RGB)
        darker = (40, 18, 8)
        for dx, dy in ((-rx * 0.4, -ry * 0.2), (rx * 0.3, ry * 0.25), (0, -ry * 0.35), (-rx * 0.15, ry * 0.3)):
            draw.ellipse([u_c + dx - 3, v_c + dy - 3, u_c + dx + 3, v_c + dy + 3], fill=darker)

    for wx, wy, rad_mm in wet_spills:
        proj = project_patch(wx, wy, rad_mm)
        if proj is None:
            continue
        u_c, v_c, rx, ry = proj
        # Glossy wet puddle with bright specular glare across most of the blob.
        draw.ellipse([u_c - rx, v_c - ry, u_c + rx, v_c + ry], fill=(244, 246, 248))
        draw.ellipse([u_c - rx * 0.75, v_c - ry * 0.75, u_c + rx * 0.75, v_c + ry * 0.75], fill=(254, 254, 252))

    for wx, wy in cables:
        fwd, left = projection.world_to_robot_local(wx, wy, pose_x, pose_y, heading_deg)
        if fwd <= 160.0 or math.hypot(fwd, left) > 2200.0:
            continue
        try:
            u0, v0 = model.floor_to_pixel(fwd, left - 180.0, (width, height))
            u1, v1 = model.floor_to_pixel(fwd, left + 180.0, (width, height))
        except projection.ProjectionError:
            continue
        if max(0, hy + 8) <= min(v0, v1) and max(v0, v1) < height - 10:
            draw.line([(u0, v0), (u1, v1)], fill=(12, 12, 14), width=10)

    return img


def _write_reference_photo(path: Path, patch_rgb: tuple[int, int, int] = CRUMB_RGB) -> Path:
    im = Image.new("RGB", (160, 160), FLOOR_RGB)
    draw = ImageDraw.Draw(im)
    draw.ellipse([36, 36, 124, 124], fill=patch_rgb)
    darker = tuple(max(0, c - 24) for c in patch_rgb)
    for cx, cy in ((62, 68), (94, 72), (78, 96), (86, 56)):
        draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=darker)
    im.save(path, format="JPEG", quality=92)
    return path


def classify_crop_pixels(crop_path: str | Path) -> str:
    """Simulated stationary VLM decision: reads ONLY pixels from the 1:1 native crop JPEG."""
    with Image.open(crop_path) as im:
        im.load()
        assert im.format == "JPEG"
        rgb = im.convert("RGB")
        w, h = rgb.size
        raw = rgb.tobytes()

    total = w * h
    glare_px = 0
    dark_neutral_xs: list[int] = []
    dark_neutral_ys: list[int] = []
    brown_crumb_px = 0

    idx = 0
    for y in range(h):
        for x in range(w):
            r, g, b = raw[idx], raw[idx + 1], raw[idx + 2]
            idx += 3
            if r >= 236 and g >= 236 and b >= 230 and (max(r, g, b) - min(r, g, b)) <= 22:
                glare_px += 1
            if max(r, g, b) <= 34 and (max(r, g, b) - min(r, g, b)) <= 12:
                dark_neutral_xs.append(x)
                dark_neutral_ys.append(y)
            if r < 115 and b < 55 and (r - b) >= 22:
                brown_crumb_px += 1

    if glare_px >= max(30, int(total * 0.008)):
        return "wet_liquid"
    if len(dark_neutral_xs) >= 120:
        span_x = max(dark_neutral_xs) - min(dark_neutral_xs) + 1
        span_y = max(dark_neutral_ys) - min(dark_neutral_ys) + 1
        if max(span_x, span_y) / max(1, min(span_x, span_y)) >= 2.8:
            return "cable_hazard"
    if brown_crumb_px >= 120:
        return "dry_debris"
    return "clean"


def _make_zone_coverage_path(zone: list[int]) -> NS:
    """Generate a dense boustrophedon cleaning path covering every 100 mm cell in `zone`."""
    x0, y0, x1, y1 = zone
    pts: list[Point] = []
    rows = list(range(y0 + 50, y1 - 49, 100))
    if not rows or rows[-1] < y1 - 50:
        rows.append(y1 - 50)  # always sweep the far edge, whatever the zone size
    cols = list(range(x0 + 50, x1 - 49, 100))
    if not cols or cols[-1] < x1 - 50:
        cols.append(x1 - 50)
    for row, y in enumerate(rows):
        for x in (cols if row % 2 == 0 else reversed(cols)):
            pts.append(Point(x, y))
    if not pts:
        pts = [Point((x0 + x1) / 2, (y0 + y1) / 2)]
    return NS(path=[pts])


class SimulatedWorld:
    """Simulated Roborock robot, map, camera, and wire protocol for spot journeys."""

    def __init__(
        self,
        *,
        start_pos: tuple[float, float, float],
        initial_state: str = "paused",
        crumbs: list[tuple[float, float, float]] = (),
        wet_spills: list[tuple[float, float, float]] = (),
        cables: list[tuple[float, float]] = (),
        arrival_headings: list[float] | None = None,
    ) -> None:
        self.model = projection.default_camera_model()
        self.x, self.y, self.heading = float(start_pos[0]), float(start_pos[1]), float(start_pos[2])
        self.crumbs = list(crumbs)
        self.wet_spills = list(wet_spills)
        self.cables = list(cables)
        self.arrival_headings = list(arrival_headings or [])
        self.wire: list[tuple[str, object]] = []
        self.active_job: str | None = None
        self.job_polls_left = 0
        self.pending_goto: tuple[float, float] | None = None
        self.pending_zone: list[int] | None = None

        self.md = make_synthetic_map(
            width_mm=8000,
            height_mm=6000,
            left_mm=-500,
            top_mm=-3000,
            rooms={1: (0, -2500, 6500, 2000)},
            position=(int(self.x), int(self.y), int(self.heading)),
        )
        self.md.path = NS(path=[])
        async def set_cleaning_mode(mode: str) -> None:
            self.wire.append(("set_cleaning_mode", mode))

        self.status = NS(
            state_name=initial_state,
            error_code_name="none",
            battery=91,
            fan_power=None,
            water_box_mode=None,
            mop_mode=None,
            refresh=None,
            set_cleaning_mode=set_cleaning_mode,
        )
        self.camera: robot.Camera | None = None

    def render_frame(self) -> Image.Image:
        return _render_spot_frame(
            self.model,
            self.x,
            self.y,
            self.heading,
            crumbs=self.crumbs,
            wet_spills=self.wet_spills,
            cables=self.cables,
        )

    def push_camera_frame(self, now: float) -> None:
        if self.camera is None:
            return
        self.camera.frame_no += 1
        self.camera.last_frame_at = now
        self.camera._latest = VideoFrame.from_image(self.render_frame())

    def sync_pose(self) -> None:
        self.md.vacuum_position = NS(x=round(self.x), y=round(self.y), a=round(self.heading, 2))

    def on_command(self, op: str, params: object, now: float) -> None:
        name = str(op)
        self.wire.append((name, params))
        if name == "app_stop":
            self.status.state_name = "idle"
            self.active_job = None
            self.job_polls_left = 0
            self.pending_goto = None
            self.pending_zone = None
        elif name == "app_pause":
            self.status.state_name = "paused"
            self.active_job = None
        elif name == "app_goto_target":
            # Verify firmware safety: never allow app_goto_target while still paused.
            if self.status.state_name == "paused":
                raise AssertionError("app_goto_target dispatched on paused job without app_stop")
            tx, ty = float(params[0]), float(params[1])
            self.pending_goto = (tx, ty)
            self.active_job = "goto"
            self.job_polls_left = 1
            self.status.state_name = "going_to_target"
        elif name == "app_zoned_clean":
            if self.status.state_name == "paused":
                raise AssertionError("app_zoned_clean dispatched on paused job without app_stop")
            z = params[0]
            self.pending_zone = [int(z[0]), int(z[1]), int(z[2]), int(z[3])]
            self.active_job = "zone_clean"
            self.job_polls_left = 1
            self.status.state_name = "zone_cleaning"
        elif name == "app_rc_start":
            self.status.state_name = "manual_mode"
        elif name == "app_rc_move":
            p = params[0]
            omega_rad_s = float(p["omega"])
            dur_s = float(p["duration"]) / 1000.0
            delta_deg = math.degrees(omega_rad_s * dur_s)
            self.heading = projection._wrap_deg(self.heading + delta_deg)
            self.sync_pose()
            self.push_camera_frame(now)
        elif name == "app_rc_end":
            self.status.state_name = "idle"
        elif name == "app_charge":
            self.status.state_name = "returning_home"
        elif name == "set_custom_mode":
            self.status.fan_power = params[0] if params else None
        elif name == "set_water_box_custom_mode":
            self.status.water_box_mode = params[0] if params else None

    def on_status_poll(self, now: float) -> None:
        if self.active_job == "goto" and self.pending_goto is not None:
            if self.job_polls_left > 0:
                self.job_polls_left -= 1
                return
            tx, ty = self.pending_goto
            dx, dy = tx - self.x, ty - self.y
            self.x, self.y = tx, ty
            if self.arrival_headings:
                self.heading = float(self.arrival_headings.pop(0))
            elif math.hypot(dx, dy) > 1.0:
                self.heading = projection._wrap_deg(math.degrees(math.atan2(dy, dx)))
            self.sync_pose()
            self.push_camera_frame(now)
            self.pending_goto = None
            self.active_job = None
            self.status.state_name = "idle"
        elif self.active_job == "zone_clean" and self.pending_zone is not None:
            if self.job_polls_left > 0:
                self.job_polls_left -= 1
                return
            zone = self.pending_zone
            x0, y0, x1, y1 = zone
            self.md.path = _make_zone_coverage_path(zone)
            # Remove crumbs covered by the cleaned zone.
            self.crumbs = [
                c for c in self.crumbs if not (x0 <= c[0] <= x1 and y0 <= c[1] <= y1)
            ]
            # Return robot to its standoff position facing the cleaned zone for post-clean inspection.
            self.sync_pose()
            self.push_camera_frame(now)
            self.pending_zone = None
            self.active_job = None
            self.status.state_name = "idle"


class SpotJourneyTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="")))
        self.enterContext(patch.object(config, "HOME", self.home))
        self.enterContext(patch.object(config, "OUT_DIR", self.home / "out"))
        self.enterContext(patch.object(config, "RUN_DIR", self.home / "run"))
        # The CLI child resolves its home, so serve on the socket path it will compute.
        self.enterContext(patch.object(config, "SOCKET", config.socket_path(config.resolve_home(self.home))))
        self.addCleanup(config.SOCKET.unlink, missing_ok=True)
        self.enterContext(patch.object(config, "CALIBRATION_FILE", self.home / "calibration.json"))
        self.enterContext(patch.object(robot, "RUN_DIR", self.home / "run"))
        self.enterContext(patch.object(robot, "NAMES_FILE", self.home / "names.json"))
        self.enterContext(patch.object(cloud, "settings", return_value=None))
        config.ensure_home()
        (self.home / "auth.json").write_text("{}", encoding="utf-8")

        # Compress wait/poll intervals so real CLI subprocess journeys run in < 2 s.
        self.enterContext(patch.object(robot, "JOB_TEARDOWN_POLL_S", 0.005))
        self.enterContext(patch.object(robot, "APPROACH_POLL_S", 0.005))
        self.enterContext(patch.object(robot, "APPROACH_START_GRACE_S", 0.01))
        self.enterContext(patch.object(robot, "SPOT_SCAN_SETTLE_S", 0.005))
        self.enterContext(patch.object(robot, "JOB_GRACE_S", 0.05))

        async def fast_manual_wait(robot_self, generation: int, delay: float) -> None:
            robot_self._check_move(generation)
            await asyncio.sleep(0.002)
            robot_self._check_move(generation)

        orig_wait = robot.Robot.wait

        async def fast_wait(robot_self, timeout_s: int = 900, poll_s: float = 0.01):
            return await orig_wait(robot_self, timeout_s=timeout_s, poll_s=0.01)

        self.enterContext(patch.object(robot.Robot, "_manual_wait", fast_manual_wait))
        self.enterContext(patch.object(robot.Robot, "wait", fast_wait))

        self.server: asyncio.base_events.Server | None = None
        self.helper: helper.Helper | None = None
        self.world: SimulatedWorld | None = None
        self.ticker: asyncio.Task | None = None

    async def _start_world(self, world: SimulatedWorld) -> None:
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
        config.SOCKET.unlink(missing_ok=True)

        self.world = world
        self.helper = helper.Helper()
        r = self.helper.robot
        r.cloud = transport.Scheduler(self.home / "run" / "retry", r._eligible)

        async def send_cmd(op: str, params=None):
            if op == C.GET_STATUS:
                world.on_status_poll(asyncio.get_running_loop().time())
                return ["ok"]
            world.on_command(op, params, asyncio.get_running_loop().time())
            return ["ok"]

        lan = NS(send_command=lambda op, **kw: send_cmd(op, kw.get("params")))
        mqtt = NS(send_command=lambda op, **kw: send_cmd(op, kw.get("params")))
        rpc = transport.PacedRpc(r.cloud, mqtt, lambda: lan)

        world.status.refresh = lambda: rpc.send_command(C.GET_STATUS, params=None)
        r.v1 = NS(
            command=NS(send=lambda op, params: rpc.send_command(op, params=params)),
            status=world.status,
            map_content=NS(refresh=AsyncMock(), map_data=world.md),
            rooms=NS(refresh=AsyncMock(), room_map={1: NS(name="Kitchen")}),
        )

        cam = r.camera = robot.Camera(NS(stop_preview=AsyncMock()))
        cam._pc = NS(close=AsyncMock())
        cam._started = True
        cam._got_frame.set()
        cam.open = AsyncMock()
        world.camera = cam
        world.sync_pose()
        world.push_camera_frame(asyncio.get_running_loop().time())
        if self.ticker is not None:
            self.ticker.cancel()
        self.ticker = asyncio.create_task(self._stream_frames(cam))

        self.server = await asyncio.start_unix_server(self.helper.handle, path=str(config.SOCKET), limit=2**24)

    @staticmethod
    async def _stream_frames(cam: robot.Camera) -> None:
        """A live stream keeps delivering frames of the current view (~30 fps) between motion renders."""
        while True:
            await asyncio.sleep(0.03)
            cam.frame_no += 1
            cam.last_frame_at = time.monotonic()

    async def asyncTearDown(self) -> None:
        if self.ticker is not None:
            self.ticker.cancel()
            await asyncio.gather(self.ticker, return_exceptions=True)
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
        if self.helper is not None:
            await self.helper.robot.close()

    async def cli(self, *args: object, fail: bool = False) -> dict:
        env = {
            **os.environ,
            "HOME": str(self.home),
            "ROBOROCK_AGENT_HOME": str(self.home),
            "PYTHONPATH": os.pathsep.join((str(Path("src").resolve()), os.environ.get("PYTHONPATH", ""))),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        child = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            CLI_HARNESS,
            *map(str, args),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await asyncio.wait_for(child.communicate(), 15)
        self.assertEqual(child.returncode, int(fail), f"args={args} out={out.decode()} err={err.decode()}")
        return json.loads(out)

    def _assert_no_private_leaks(self, secret_markers: list[str]) -> None:
        assert self.helper is not None
        activity_dump = json.dumps(list(self.helper.viewer.activity))
        for marker in secret_markers:
            self.assertNotIn(marker, activity_dump, f"Private marker {marker!r} leaked into Viewer.activity")
        self.assertNotIn("photo_b64", activity_dump)

    async def test_direct_standoff_from_paused_complete_journey(self) -> None:
        """Direct standoff hit from paused state: teardown -> approach -> spot-inspect -> project-box -> clean-zone -> coverage -> post-clean -> dock."""
        world = SimulatedWorld(
            start_pos=(1000.0, -800.0, 0.0),
            initial_state="paused",
            crumbs=[(TRUE_SPOT_MM[0], TRUE_SPOT_MM[1], 44.0)],
            arrival_headings=[0.0],
        )
        await self._start_world(world)

        photo_path = _write_reference_photo(self.home / "secret_home_crumb_photo.jpg")
        secret_markers = ["secret_home_crumb_photo", str(self.home)]

        # 1. Single smooth approach glide from paused prior job to 1.0 m standoff.
        app = await self.cli("approach", "--x", 3200, "--y", -800, "--stop-at-mm", 1000)
        self.assertTrue(app["arrived_standoff"])
        self.assertEqual(app["hops_executed"], 1)
        self.assertTrue(app["map_fresh"])

        cmds = [c for c, _ in world.wire]
        self.assertIn("app_stop", cmds)
        self.assertIn("app_goto_target", cmds)
        self.assertLess(cmds.index("app_stop"), cmds.index("app_goto_target"))
        self.assertEqual(cmds.count("app_goto_target"), 1)
        self.assertNotIn("app_rc_move", cmds)
        self.assertNotIn("app_start", cmds)

        # 2. Stationary spot-inspect with reference photo.
        insp = await self.cli("spot-inspect", "--photo", str(photo_path))
        self.assertTrue(insp["map_fresh"])
        self.assertLess(insp["prescreen_ms"], 100.0)
        self.assertTrue(insp["crops"])
        top = insp["crops"][0]
        self.assertIn("photo_match", top["local_flags"])
        crop_path = Path(top["crop_image"])
        self.assertEqual(crop_path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(crop_path.parent.stat().st_mode & 0o777, 0o700)

        # 3. Stationary VLM reads 1:1 crop pixels only -> classifies dry debris -> vacuum.
        self.assertEqual(classify_crop_pixels(crop_path), "dry_debris")

        # 4. Project box from robot's own camera + fresh stationary LiDAR pose.
        bx0, by0, bx1, by1 = top["box_px"]
        proj = await self.cli(
            "project-box", bx0, by0, bx1, by1,
            "--from", insp["inspection_id"],
            "--margin-mm", 300,
        )
        self.assertTrue(proj["map_fresh"])
        err_mm = math.hypot(
            proj["target_mm"]["x"] - TRUE_SPOT_MM[0],
            proj["target_mm"]["y"] - TRUE_SPOT_MM[1],
        )
        self.assertLess(err_mm, 50.0, f"Projection error {err_mm:.1f} mm >= 50 mm")
        zx0, zy0, zx1, zy1 = proj["zone_mm"]
        self.assertGreaterEqual(zx1 - zx0, 600)
        self.assertGreaterEqual(zy1 - zy0, 600)

        # 5. Mode + clean-zone + wait + coverage.
        await self.cli("mode", "vacuum", "--suction", "max")
        cz = await self.cli("clean-zone", zx0, zy0, zx1, zy1, "--repeats", 2)
        self.assertEqual(cz["zone"], [zx0, zy0, zx1, zy1])
        self.assertEqual(cz["repeats"], 2)
        await self.cli("wait")
        cov = await self.cli("coverage", zx0, zy0, zx1, zy1)
        self.assertGreaterEqual(cov["covered_percent"], 95.0)
        self.assertEqual(cov["missed_cells_count"], 0)
        self.assertTrue(Path(cov["image"]).is_file())

        # 6. Post-clean spot-inspect confirms mess cleared before dock + camera-off.
        post = await self.cli("spot-inspect", "--photo", str(photo_path))
        self.assertEqual(post["crops"], [])
        await self.cli("camera-off")
        await self.cli("dock")

        final_cmds = [c for c, _ in world.wire]
        self.assertNotIn("app_start", final_cmds)
        self.assertNotIn("app_rc_move", final_cmds)
        self.assertIn("app_zoned_clean", final_cmds)
        self.assertIn("app_charge", final_cmds)
        self._assert_no_private_leaks(secret_markers + [insp["inspection_id"]])

    async def test_coarse_guess_off_target_recovers_via_spot_scan_and_reapproach(self) -> None:
        """Coarse photo guess ~1.8 m off & facing away: miss -> 360-deg spot-scan -> smooth re-approach -> lock-on < 50 mm -> clean -> dock."""
        # Start at (1400, 1200) in paused state; coarse guess is (1400, -800) which is 1.8 m off TRUE_SPOT_MM (3200, -800).
        # Standoff 1.0 m short of (1400, -800) puts robot at (1400, 200) — 2059 mm from TRUE_SPOT_MM — and arrival heading faces 180 deg away!
        world = SimulatedWorld(
            start_pos=(1400.0, 1200.0, 180.0),
            initial_state="paused",
            crumbs=[(TRUE_SPOT_MM[0], TRUE_SPOT_MM[1], 48.0)],
            # First arrival faces 180 deg away; second arrival after smooth re-approach faces 90 deg off so spot-scan locks on!
            arrival_headings=[180.0, 90.0],
        )
        await self._start_world(world)

        photo_path = _write_reference_photo(self.home / "secret_coarse_guess.jpg")
        secret_markers = ["secret_coarse_guess", str(self.home)]

        # 1. Single smooth glide to coarse guess standoff (with automatic app_stop teardown of paused state).
        app1 = await self.cli("approach", "--x", 1400, "--y", -800, "--stop-at-mm", 1000)
        self.assertTrue(app1["arrived_standoff"])
        self.assertEqual(app1["hops_executed"], 1)

        cmds_after_app1 = [c for c, _ in world.wire]
        self.assertLess(cmds_after_app1.index("app_stop"), cmds_after_app1.index("app_goto_target"))

        # 2. First spot-inspect faces away (180 deg) -> misses completely.
        miss = await self.cli("spot-inspect", "--photo", str(photo_path))
        self.assertEqual(miss["crops"], [])

        # 3. Stationary 360-deg spot-scan pivots in place (velocity=0) and spots the crumbs ~2.06 m out (reapproach_only).
        scan1 = await self.cli("spot-scan", "--headings", 4, "--photo", str(photo_path))
        self.assertTrue(scan1["crops"])
        far_hit = scan1["crops"][0]
        self.assertTrue(far_hit["reapproach_only"])
        self.assertIsNotNone(far_hit["reapproach_mm"])
        self.assertIsNotNone(far_hit["projected_mm"])

        # Verify spot-scan used ONLY stationary in-place rotations (velocity == 0) and exited manual mode.
        rc_moves = [p[0] for c, p in world.wire if c == "app_rc_move"]
        self.assertTrue(rc_moves)
        self.assertTrue(all(m["velocity"] == 0.0 for m in rc_moves))
        self.assertIn("app_rc_end", [c for c, _ in world.wire])

        # 4. One smooth LiDAR glide to the 1.0 m standoff of the spotted target.
        tx = far_hit["projected_mm"]["x"]
        ty = far_hit["projected_mm"]["y"]
        app2 = await self.cli("approach", "--x", tx, "--y", ty, "--stop-at-mm", 1000)
        self.assertTrue(app2["arrived_standoff"])
        self.assertEqual(app2["hops_executed"], 1)

        # Arrival heading is 90 deg off, so initial forward spot-inspect misses -> 360-deg spot-scan locks on at ~1.0 m!
        miss2 = await self.cli("spot-inspect", "--photo", str(photo_path))
        self.assertEqual(miss2["crops"], [])

        scan2 = await self.cli("spot-scan", "--headings", 4, "--photo", str(photo_path))
        self.assertTrue(scan2["crops"])
        # Manual mode was exited and confirmed stationary before the post-scan map read.
        self.assertTrue(scan2["map_fresh"])
        self.assertTrue(scan2["heading_reconciled"])
        self.assertNotIn("warning", scan2)
        close_hit = scan2["crops"][0]
        self.assertFalse(close_hit["reapproach_only"])
        self.assertEqual(classify_crop_pixels(close_hit["crop_image"]), "dry_debris")

        # 5. Lock onto (3200, -800) within < 50 mm using --from SCAN_ID --heading K, after the
        # agent spent longer than the 15 s map freshness window reading the crops (robot idle).
        self.helper.robot.snapshot.captured -= 20.0
        bx0, by0, bx1, by1 = close_hit["box_px"]
        proj = await self.cli(
            "project-box", bx0, by0, bx1, by1,
            "--from", scan2["scan_id"],
            "--heading", close_hit["heading_index"],
            "--margin-mm", 300,
        )
        err_mm = math.hypot(
            proj["target_mm"]["x"] - TRUE_SPOT_MM[0],
            proj["target_mm"]["y"] - TRUE_SPOT_MM[1],
        )
        self.assertLess(err_mm, 50.0, f"Scan lock-on error {err_mm:.1f} mm >= 50 mm")
        self.assertTrue(proj["map_fresh"])

        # 6. Clean-zone + wait + coverage + post-clean check + camera-off + dock.
        zx0, zy0, zx1, zy1 = proj["zone_mm"]
        await self.cli("mode", "vacuum", "--suction", "max")
        await self.cli("clean-zone", zx0, zy0, zx1, zy1, "--repeats", 2)
        await self.cli("wait")
        cov = await self.cli("coverage", zx0, zy0, zx1, zy1)
        self.assertGreaterEqual(cov["covered_percent"], 95.0)

        post_scan = await self.cli("spot-scan", "--headings", 4, "--photo", str(photo_path))
        self.assertEqual(post_scan["crops"], [])
        await self.cli("camera-off")
        await self.cli("dock")

        all_cmds = [c for c, _ in world.wire]
        self.assertNotIn("app_start", all_cmds)
        self.assertTrue(all(p[0]["velocity"] == 0.0 for c, p in world.wire if c == "app_rc_move"))
        self._assert_no_private_leaks(secret_markers + [scan1["scan_id"], scan2["scan_id"]])

    async def test_empty_first_vantage_recovers_via_room_vantage_points(self) -> None:
        """When Vantage 1 360-deg scan is completely clear (> 3 m away), glide to Vantage 2 from vantage-points and lock on."""
        # Robot starts in far corner (500, 1500), > 3.5 m from TRUE_SPOT_MM (3200, -800).
        world = SimulatedWorld(
            start_pos=(500.0, 1500.0, 180.0),
            initial_state="paused",
            crumbs=[(TRUE_SPOT_MM[0], TRUE_SPOT_MM[1], 46.0)],
        )
        await self._start_world(world)
        photo_path = _write_reference_photo(self.home / "secret_vantage_ref.jpg")

        # 1. Vantage 1 full 360-deg scan finds nothing (out of 2.8 m scan radius).
        scan0 = await self.cli("spot-scan", "--headings", 4, "--photo", str(photo_path))
        self.assertEqual(scan0["crops"], [])

        # 2. Query room vantage-points and glide smoothly across vantages until acquired (at most 3 vantages).
        vp = await self.cli("vantage-points", "--room", "Kitchen", "--max-points", 3, "--min-spacing-mm", 1800)
        self.assertEqual(vp["room"], "Kitchen")
        self.assertGreaterEqual(len(vp["points"]), 2)

        acquired = None
        scan_used = None
        for pt in vp["points"]:
            await self.cli("approach", "--x", pt["x"], "--y", pt["y"], "--stop-at-mm", 300)
            sc = await self.cli("spot-scan", "--headings", 4, "--photo", str(photo_path))
            if sc["crops"]:
                cand = sc["crops"][0]
                if cand["reapproach_only"] and cand["projected_mm"]:
                    await self.cli(
                        "approach",
                        "--x", cand["projected_mm"]["x"],
                        "--y", cand["projected_mm"]["y"],
                        "--stop-at-mm", 1000,
                    )
                    sc = await self.cli("spot-scan", "--headings", 4, "--photo", str(photo_path))
                    cand = sc["crops"][0]
                acquired = cand
                scan_used = sc
                break

        self.assertIsNotNone(acquired, "Expected to acquire mess from room vantage-points")
        assert acquired is not None and scan_used is not None
        self.assertFalse(acquired["reapproach_only"])
        self.assertEqual(classify_crop_pixels(acquired["crop_image"]), "dry_debris")

        bx0, by0, bx1, by1 = acquired["box_px"]
        proj = await self.cli(
            "project-box", bx0, by0, bx1, by1,
            "--from", scan_used["scan_id"],
            "--heading", acquired["heading_index"],
        )
        err_mm = math.hypot(
            proj["target_mm"]["x"] - TRUE_SPOT_MM[0],
            proj["target_mm"]["y"] - TRUE_SPOT_MM[1],
        )
        self.assertLess(err_mm, 50.0)

        zx0, zy0, zx1, zy1 = proj["zone_mm"]
        await self.cli("mode", "vacuum", "--suction", "max")
        await self.cli("clean-zone", zx0, zy0, zx1, zy1, "--repeats", 1)
        await self.cli("wait")
        cov = await self.cli("coverage", zx0, zy0, zx1, zy1)
        self.assertGreaterEqual(cov["covered_percent"], 95.0)
        await self.cli("camera-off")
        await self.cli("dock")
        self.assertNotIn("app_start", [c for c, _ in world.wire])
        self._assert_no_private_leaks(["secret_vantage_ref", str(self.home)])

    async def test_hazard_hold_wet_spill_cable_and_stale_pose_refusals(self) -> None:
        """Negative journeys: wet glare spill, cable hazard, stale mid-motion pose, and horizon box -> zero app_zoned_clean writes."""
        # A. Wet specular spill -> holds safely, cancels, zero app_zoned_clean.
        wet_world = SimulatedWorld(
            start_pos=(1000.0, -800.0, 0.0),
            initial_state="idle",
            wet_spills=[(TRUE_SPOT_MM[0], TRUE_SPOT_MM[1], 110.0)],
            arrival_headings=[0.0],
        )
        await self._start_world(wet_world)
        await self.cli("approach", "--x", 3200, "--y", -800, "--stop-at-mm", 1000)
        wet_insp = await self.cli("spot-inspect")
        self.assertTrue(wet_insp["crops"])
        wet_top = wet_insp["crops"][0]
        self.assertIn("specular_glare", wet_top["local_flags"])
        self.assertEqual(classify_crop_pixels(wet_top["crop_image"]), "wet_liquid")
        # Agent holds & cancels cleanly; zero clean-zone commands dispatched.
        cancel_res = await self.cli("cancel")
        self.assertTrue(cancel_res["cancelled"])
        self.assertNotIn("app_zoned_clean", [c for c, _ in wet_world.wire])

        # B. Cable hazard -> holds safely, cancels, zero app_zoned_clean.
        cable_world = SimulatedWorld(
            start_pos=(1000.0, -800.0, 0.0),
            initial_state="idle",
            cables=[(TRUE_SPOT_MM[0], TRUE_SPOT_MM[1])],
            arrival_headings=[0.0],
        )
        await self._start_world(cable_world)
        await self.cli("approach", "--x", 3200, "--y", -800, "--stop-at-mm", 1000)
        cable_insp = await self.cli("spot-inspect")
        self.assertTrue(cable_insp["crops"])
        cable_top = cable_insp["crops"][0]
        self.assertEqual(classify_crop_pixels(cable_top["crop_image"]), "cable_hazard")
        await self.cli("cancel")
        self.assertNotIn("app_zoned_clean", [c for c, _ in cable_world.wire])

        # C. Stale / mid-motion pose & horizon box refusals -> project-box refused, zero app_zoned_clean.
        stale_world = SimulatedWorld(
            start_pos=(2200.0, -800.0, 0.0),
            initial_state="idle",
            crumbs=[(TRUE_SPOT_MM[0], TRUE_SPOT_MM[1], 44.0)],
        )
        await self._start_world(stale_world)
        insp = await self.cli("spot-inspect")
        self.assertTrue(insp["crops"])
        box = insp["crops"][0]["box_px"]

        # Horizon box must be refused even when stationary.
        horizon_err = await self.cli("project-box", 500, 100, 620, 220, "--from", insp["inspection_id"], fail=True)
        self.assertIn("horizon", horizon_err["error"].lower())

        # Transition robot into motion & invalidate position -> stale pose must refuse project-box!
        stale_world.status.state_name = "going_to_target"
        assert self.helper is not None
        self.helper.robot._invalidate_position()
        stale_from_err = await self.cli(
            "project-box", *box, "--from", insp["inspection_id"], fail=True
        )
        self.assertIn("error", stale_from_err)
        stale_live_err = await self.cli("project-box", *box, fail=True)
        self.assertIn("error", stale_live_err)
        self.assertNotIn("app_zoned_clean", [c for c, _ in stale_world.wire])


if __name__ == "__main__":
    unittest.main()
