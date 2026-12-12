"""Offline arrival, privacy, steering and map checks. No device or service startup."""

import asyncio
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

from av import VideoFrame
from PIL import Image

from roborock_agent import cloud, config, frames, helper, robot, stream


class Vision(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(config, "OUT_DIR", self.home))
        self.enterContext(patch.object(robot, "RUN_DIR", self.home))
        self.enterContext(patch.object(robot, "NAMES_FILE", self.home / "names"))
        self.enterContext(patch.object(cloud, "settings", return_value=("fake", "fake")))
        self.now = 100.0
        for module in (robot, frames):
            self.enterContext(patch.object(module, "time", NS(monotonic=lambda: self.now)))
        self.helper = helper.Helper()
        self.call = self.helper.dispatch
        self.r = self.helper.robot
        self.cam = self.r.camera = robot.Camera(NS(stop_preview=AsyncMock()))
        self.h = self.cam.history
        self.cam._pc = NS(close=AsyncMock())
        self.cam._started = True
        self.cam._got_frame.set()
        self.cam.open = AsyncMock()
        self.status = NS(state_name="idle", error_code_name="none", refresh=AsyncMock(),
                         battery=50, fan_power=None, water_box_mode=None, mop_mode=None)
        self.md = NS(vacuum_position=NS(x=1, y=2, a=3), rooms={})
        self.send = AsyncMock(return_value=["ok"])
        self.r.v1 = NS(status=self.status, command=NS(send=self.send),
                       map_content=NS(refresh=AsyncMock(), map_data=self.md),
                       rooms=NS(refresh=AsyncMock(), room_map={}))
        self.addAsyncCleanup(self.cam.close_local)
        self.frame()

    def frame(self, color="red"):
        self.cam.frame_no += 1
        self.cam.last_frame_at = self.now
        self.cam._latest = VideoFrame.from_image(Image.new("RGB", (480, 270), color))
        self.h.tap(self.cam._latest, self.cam.frame_no, self.now)

    async def advance(self, delay=.5, color="green"):
        self.now += delay
        self.frame(color)
        if self.h._encoder:
            await self.h._encoder

    async def observe(self):
        return await self.call("observe", {})

    async def steer(self, token, **kw):
        return await self.call("steer", {"speed": 0, "turn": 20, "ms": 200, "from": token, **kw})

    @property
    def wire(self):
        return [call.args[0] for call in self.send.await_args_list]

    def subscribed_track(self):
        track = stream.RobotVideoTrack(self.r, NS(check=Mock(), stop=Mock()))
        track.queue = self.cam.subscribe(remote=True)
        return track

    async def test_arrivals_cadence_and_peers(self):
        for fps in (10, 12):
            self.h.end()
            cam = self.cam
            q = asyncio.Queue()
            cam._reader = asyncio.create_task(cam._read(NS(recv=q.get)))
            local, remote = self.subscribed_track(), self.subscribed_track()
            start = self.now
            last = []
            ticks = []
            try:
                for n in range(fps * 30 + 1):
                    self.now = start + n / fps
                    image = Image.new("RGB", (640, 360), (n % 255, 90, 100))
                    video = VideoFrame.from_image(image).reformat(format="yuv420p")
                    q.put_nowait(video)
                    a, b = await asyncio.gather(local.recv(), remote.recv())
                    self.assertEqual(a.pts, b.pts)
                    self.assertEqual(a.pts, video.pts)
                    self.assertEqual(a.time_base, video.time_base)
                    last.append(a.pts)
                    if n == 0:
                        self.assertIsNone(self.h.session)
                        await self.call("watch", {})
                        await self.observe()
                    if self.h._encoder:
                        await self.h._encoder
                    self.assertLessEqual(len(self.h.samples), 48)
                    sample = self.h.samples[-1]
                    if not ticks or ticks[-1] != sample.at:
                        ticks.append(sample.at)
                self.assertEqual(len(set(last)), len(last))
                self.assertEqual(self.cam.subscribers, 2)
                for i in range(3):
                    count = sum(start + 10*i <= t < start + 10*(i+1) for t in ticks)
                    self.assertTrue(18 <= count <= 22, count)
                self.assertEqual(len(self.h.samples), 48)
                self.assertEqual(len({s.id for s in self.h.samples}), 48)
                self.assertLess(self.now - self.h.samples[0].at, 24)
                self.assertTrue(all(s.image.width <= 480 and s.image.height <= 300 for s in self.h.samples))
                self.assertLessEqual(sum(len(s.image.tobytes()) for s in self.h.samples), 48 * 480 * 300 * 3)
                self.status.refresh.assert_not_awaited()
                self.r.v1.map_content.refresh.assert_not_awaited()
                self.cam.open.assert_not_awaited()
            finally:
                local.stop()
                remote.stop()
                cam._reader.cancel()
                await asyncio.gather(cam._reader, return_exceptions=True)

    async def test_page_gaps_stale_and_empty(self):
        first = await self.observe()
        for _ in range(15):
            await self.advance()
        await self.advance(1.5)
        latest = await self.observe()
        self.assertEqual(len(latest["ids"]), 12)
        self.assertEqual(latest["offsets_s"], sorted(latest["offsets_s"]))
        self.assertEqual(latest["gaps_after"], [latest["ids"][-2]])
        self.assertTrue(latest["truncated"])
        self.r.ensure_camera = AsyncMock(side_effect=AssertionError)
        prior = await self.call("observe", {"before": latest["before"]})
        self.assertEqual(prior["ids"][0], first["ids"][0])
        self.assertTrue(prior["historical"])
        self.assertEqual(prior["newest_age_s"], 7)
        self.assertEqual(prior["status"], "stale")
        self.assertNotIn("from", prior)
        for source in (prior["ids"][0], latest["from"]):
            with self.assertRaises(RuntimeError):
                await self.steer(source)
        empty = await self.call("observe", {"before": prior["ids"][0]})
        self.assertEqual(empty["status"], "empty")
        self.assertNotIn("image", empty)
        for value in ("../unsafe", "other-session", None):
            with self.assertRaises(ValueError):
                await self.call("observe", {"before": value})
        self.r.ensure_camera.assert_not_awaited()

    async def test_slow_encoder_drops_and_invalidates(self):
        gate = threading.Event()
        original = frames.thumbnail

        def held(frame):
            gate.wait(3)
            return original(frame)

        with patch.object(frames, "thumbnail", side_effect=held) as convert:
            session = self.h.touch()
            self.frame()
            encoder = self.h._encoder
            for _ in range(40):
                self.now += .5
                self.frame()
                self.assertIs(encoder, self.h._encoder)
            self.h.end()
            self.assertNotEqual(session, self.h.touch())
            gate.set()
            await encoder
            self.assertEqual(convert.call_count, 1)
            self.assertFalse(self.h.samples)
        await self.advance()
        self.assertEqual(len(self.h.samples), 1)

    async def test_overlap_rotation_end_and_restart(self):
        first = await self.observe()
        session = self.h.session
        a = self.h.page()[0]
        await self.advance(color="blue")
        b = list(self.h.samples)[-1:]
        red, blue = await asyncio.gather(self.h.export(session, a), self.h.export(session, b))
        self.assertNotEqual(red["image"], blue["image"])
        for result, channel in [(red, 0), (blue, 2)]:
            path = Path(result["image"])
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(path.parent.stat().st_mode & 0o777, 0o700)
            with Image.open(path) as image:
                self.assertGreater(image.getpixel((100, 100))[channel], 230)
        for _ in range(10):
            await self.observe()
        directory = config.sheet_directory()
        self.assertEqual(len(list(directory.iterdir())), 8)
        self.assertFalse(Path(first["image"]).exists())
        config.sheet_directory(restart=True)
        self.assertFalse(list(directory.iterdir()))
        self.assertIsNone(robot.Camera(None).history.session)
        self.assertEqual((await self.call("observe", {"end": True}))["status"], "ended")
        self.assertTrue(self.cam.is_open)
        self.assertNotEqual(session, (await self.observe())["from"].split("-")[0])
        with self.assertRaises(RuntimeError):
            await self.steer(first["from"])

    async def test_cancel_publication_and_stop_during_render(self):
        await self.observe()
        gate = threading.Event()
        original = frames.render

        def held(*args):
            gate.wait(3)
            return original(*args)

        with patch.object(frames, "render", side_effect=held):
            tasks = [asyncio.create_task(self.observe()) for _ in range(2)]
            async with asyncio.timeout(1):
                while len(self.h._renders) < 2:
                    await asyncio.sleep(.001)
            with self.assertRaises(RuntimeError):
                await self.observe()
            await asyncio.wait_for(self.call("stop", {}), .3)
            await self.call("observe", {"end": True})
            self.assertFalse(list(config.sheet_directory().iterdir()))
            gate.set()
            for task in tasks:
                with self.assertRaises(RuntimeError):
                    await task
        self.assertFalse(list(config.sheet_directory().iterdir()))

    async def test_idle_off_expiry_and_stall(self):
        await self.observe()
        viewer = self.subscribed_track()
        for _ in range(4):
            await self.advance(30)
            self.cam.last_used = self.now
        self.assertFalse(self.h.samples)
        self.assertIsNone(self.h.session)
        self.assertEqual(self.cam.subscribers, 1)
        viewer.stop()
        await self.observe()
        last = self.cam.last_used
        await self.advance(1)
        self.assertEqual(last, self.cam.last_used)
        self.now += 121
        await self.r.close_camera(idle=True)
        self.assertIsNone(self.h.session)
        self.assertFalse(self.r.camera_suppressed)

        async def opened():
            self.cam._started = True
            self.cam._pc = NS(close=AsyncMock())
            self.cam._got_frame.set()
            self.frame()

        self.cam.open.side_effect = opened
        old = await self.observe()
        self.now += 9
        self.status.state_name = "cleaning"
        with self.assertRaises(RuntimeError):
            await self.observe()
        self.assertEqual(self.cam.open.await_count, 1)
        self.status.state_name = "idle"
        await self.r.ensure_camera()
        self.assertIsNone(self.h.session)
        self.assertFalse(Path(old["image"]).exists())
        await self.observe()
        await self.call("camera-off", {})
        self.assertIsNone(self.h.session)
        self.assertTrue(self.r.camera_suppressed)
        with self.assertRaises(ValueError):
            await self.call("observe", {"before": old["from"]})
        self.assertTrue(self.r.camera_suppressed)
        await self.observe()
        self.assertFalse(self.r.camera_suppressed)
        await self.r.close()
        self.assertIsNone(self.h.session)

    async def test_map_metadata(self):
        initial = await self.r.status()
        self.assertIsNone(initial["map_age_s"])
        self.assertFalse(initial["map_fresh"])
        await self.r._fresh_map()
        self.now += 2
        fresh = await self.r.status()
        self.assertTrue(fresh["map_fresh"])
        self.assertEqual(fresh["map_age_s"], 2)
        self.assertEqual(fresh["position"]["heading"], 3)
        self.md.vacuum_position = None
        self.assertFalse((await self.r.status())["map_fresh"])
        self.md.vacuum_position = NS(x=1, y=2, a=3)
        self.now += 14
        self.assertFalse((await self.r.status())["map_fresh"])
        await self.r._fresh_map()
        await self.r.go_to(x=1, y=2)
        self.assertFalse((await self.r.status())["map_fresh"])
        self.now += 31
        self.status.state_name = "going_to_target"
        await self.r.status()
        await self.r._fresh_map()
        self.status.state_name = "idle"
        self.assertFalse((await self.r.status())["map_fresh"])
        await self.r._fresh_map()
        self.assertTrue((await self.r.status())["map_fresh"])
        self.r.v1.map_content.refresh.side_effect = RuntimeError
        with self.assertRaises(RuntimeError):
            await self.r._fresh_map()
        self.assertFalse((await self.r.status())["map_fresh"])
        self.assertEqual(self.r.v1.map_content.refresh.await_count, 5)

    async def test_validate_before_dispatch(self):
        token = (await self.observe())["from"]
        for bad in ({"speed": float("nan")}, {"speed": .301}, {"turn": float("inf")}, {"turn": -91},
                    {"ms": 99}, {"ms": 1001}, {"ms": 300.0}, {"ms": True}, {"speed": "0"}):
            with self.assertRaises(ValueError):
                await self.steer(token, **bad)
        for wait in (-1, float("nan"), 7, True):
            with self.assertRaises(ValueError):
                await self.call("observe", {"wait": wait})
        with self.assertRaises(RuntimeError):
            await self.steer("bad")
        async with self.r._lock:
            with self.assertRaises(RuntimeError):
                await self.steer(token)
        self.now += 1.01
        with self.assertRaises(RuntimeError):
            await self.steer(token)
        await self.advance(10)
        with self.assertRaises(RuntimeError):
            await self.steer(token)
        current = (await self.observe())["from"]
        self.r._generation += 1
        with self.assertRaises(RuntimeError):
            await self.steer(current)
        current = (await self.observe())["from"]
        self.r.camera = None
        with self.assertRaises(RuntimeError):
            await self.steer(current)
        with self.assertRaises(RuntimeError):
            await self.observe()
        self.assertFalse(self.wire)

    async def test_unsafe_unknown_foreign_manual_and_grace(self):
        for state in (None, "remote_control_active", "manual_mode", "going_to_target", "cleaning",
                      "error", "locked", "device_offline", "returning_home", "idle", "paused"):
            self.status.state_name = "idle"
            self.r._job_until = 0
            self.status.error_code_name = "none"
            await self.advance()
            token = (await self.observe())["from"]
            self.status.state_name = state
            if state == "idle":
                self.r._job_until = self.now + 30
            if state == "paused":
                self.status.error_code_name = "bumper_stuck"
            self.assertEqual((await self.steer(token))["motion"], "failed")
            self.assertNotIn("app_rc_start", self.wire)
            self.assertNotIn("app_rc_move", self.wire)
            await self.r.stop()

    async def test_unsafe_after_startup(self):
        token = (await self.observe())["from"]

        async def unsafe(*_):
            self.status.state_name = "cleaning"
            await self.advance()

        self.r._manual_wait = unsafe
        self.assertEqual((await self.steer(token))["motion"], "failed")
        self.assertEqual(self.wire, ["app_rc_start"])

    async def test_stop_and_conflict_during_preflight(self):
        token = (await self.observe())["from"]
        started = asyncio.Event()

        async def held():
            started.set()
            await asyncio.Event().wait()

        self.status.refresh.side_effect = held
        step = asyncio.create_task(self.steer(token))
        await asyncio.wait_for(started.wait(), 1)
        with self.assertRaises(RuntimeError):
            await self.steer(token)
        with self.assertRaises(RuntimeError):
            await self.r.move(.1)
        await asyncio.wait_for(self.r.stop(), .3)
        self.assertEqual((await asyncio.wait_for(step, .3))["motion"], "interrupted")
        self.assertEqual(self.wire, ["app_pause"])
        with self.assertRaises(RuntimeError):
            await self.steer(token)

    async def test_stop_while_rechecking_manual_state(self):
        token = (await self.observe())["from"]
        self.r._manual_wait = AsyncMock()
        started = asyncio.Event()

        async def held():
            if self.r._rc_active:
                started.set()
                await asyncio.Event().wait()

        self.status.refresh.side_effect = held
        step = asyncio.create_task(self.steer(token))
        await asyncio.wait_for(started.wait(), 1)
        await asyncio.wait_for(self.r.stop(), .3)
        self.assertEqual((await step)["motion"], "interrupted")
        self.assertEqual(self.wire, ["app_rc_start", "app_rc_end"])

    async def test_stop_during_settling(self):
        token = (await self.observe())["from"]
        self.r._rc_active = True
        settling = asyncio.Event()
        original = self.r._manual_wait

        async def wait(control, delay):
            settling.set()
            await original(control, delay)

        self.r._manual_wait = wait
        step = asyncio.create_task(self.steer(token))
        await asyncio.wait_for(settling.wait(), 1)
        await self.r.stop()
        result = await step
        self.assertEqual(result["motion"], "interrupted")
        self.assertEqual(result["evidence"], "lost")
        self.assertEqual(self.wire, ["app_rc_move", "app_rc_end"])
        self.assertNotIn("from", result)

    async def test_lost_reply_and_duplicate(self):
        token = (await self.observe())["from"]
        self.r._manual_wait = AsyncMock()
        self.send.side_effect = [["ok"], TimeoutError("private")]
        result = await self.steer(token)
        self.assertEqual(result["motion"], "uncertain")
        self.assertNotIn("private", str(result))
        with self.assertRaises(RuntimeError):
            await self.steer(token)
        self.assertEqual(self.wire, ["app_rc_start", "app_rc_move"])

    async def test_feed_loss(self):
        token = (await self.observe())["from"]
        self.r._manual_wait = AsyncMock()
        start = time.monotonic()
        lost = await self.steer(token)
        self.assertLess(time.monotonic() - start, 2.3)
        self.assertEqual((lost["motion"], lost["evidence"]), ("sent", "lost"))
        self.assertNotIn("image", lost)
        await self.advance()
        self.assertNotIn("from", await self.observe())
        with self.assertRaises(RuntimeError):
            await self.steer(token)
        self.assertEqual(self.wire, ["app_rc_start", "app_rc_move"])

    async def test_render_loss_no_retry(self):
        token = (await self.observe())["from"]
        self.r._manual_wait = AsyncMock()
        with patch.object(frames, "render", side_effect=OSError("private")):
            step = asyncio.create_task(self.steer(token))
            async with asyncio.timeout(1):
                while not step.done():
                    await asyncio.sleep(.01)
                    await self.advance(.2)
            lost = await step
        self.assertEqual((lost["motion"], lost["evidence"]), ("sent", "lost"))
        self.assertNotIn("private", str(lost))
        self.assertNotIn("from", await self.observe())
        self.assertEqual(self.wire, ["app_rc_start", "app_rc_move"])

    async def test_live_activity_and_error_privacy(self):
        async def request(cmd, args, private):
            reader = asyncio.StreamReader()
            reader.feed_data((json.dumps(dict(cmd=cmd, args=args, private=private)) + "\n").encode())
            writer = Mock(drain=AsyncMock())
            await self.helper.handle(reader, writer)
            return json.loads(writer.write.call_args.args[0])

        initial = await request("observe", {}, {})
        source = initial["result"]["from"]
        secret = "private-reference"
        with self.assertLogs(helper.LOG) as logs:
            bad = await request("observe", {}, {"before": secret})
            refused = await request("steer", {"speed": 0, "turn": secret, "ms": 100}, {"from": source})
        self.r._manual_wait = AsyncMock()
        self.send.side_effect = [["ok"], RuntimeError(secret)]
        uncertain = await request("steer", {"speed": 0, "turn": 10, "ms": 100}, {"from": source})
        link = self.helper.cloud
        link._call = AsyncMock()
        await link._push_status()
        payload = json.dumps(link._call.call_args.args[-1])
        self.assertIn("steer", payload)
        self.assertIn("turn=10", payload)
        for value in (source, self.h.session, str(self.home), secret, "image", "sheet-", "observe"):
            self.assertNotIn(value, str((logs.output, bad, refused, uncertain, payload)))

    async def test_superseded_read_and_external_job(self):
        first = await self.observe()
        await self.advance()
        latest = await self.observe()
        with self.assertRaises(RuntimeError):
            await self.steer(first["from"])
        self.status.state_name = "cleaning"
        await self.r.status()
        self.status.state_name = "idle"
        await self.r.status()
        with self.assertRaises(RuntimeError):
            await self.steer(latest["from"])
        self.assertFalse(self.wire)

    async def test_stall_after_start_and_control_change_during_preflight(self):
        token = (await self.observe())["from"]

        async def change():
            self.r._generation += 1

        self.status.refresh.side_effect = change
        self.assertEqual((await self.steer(token))["motion"], "failed")
        self.assertFalse(self.wire)
        await self.r.stop()
        self.status.refresh.side_effect = None
        await self.advance()
        token = (await self.observe())["from"]

        async def stall(*_):
            self.now += 1.1

        self.r._manual_wait = stall
        self.assertEqual((await self.steer(token))["motion"], "failed")
        self.assertEqual(self.wire, ["app_pause", "app_rc_start"])

    async def test_end_fences_pending_start_and_stale_video_never_issues_permission(self):
        entered, released = asyncio.Event(), asyncio.Event()

        async def held(**kwargs):
            self.assertEqual(kwargs, dict(explicit=True, generation=self.r.camera_generation))
            entered.set()
            await released.wait()

        with patch.object(self.r, "ensure_camera", held):
            request = asyncio.create_task(self.observe())
            await asyncio.wait_for(entered.wait(), 1)
            await self.call("observe", {"end": True})
            released.set()
            with self.assertRaises(RuntimeError):
                await request
        self.assertIsNone(self.h.session)
        await self.observe()
        self.now += 2
        stale = await self.call("observe", {"wait": .01})
        self.assertEqual(stale["status"], "stale")
        self.assertNotIn("from", stale)
        self.assertTrue(self.cam.is_open)
