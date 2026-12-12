"""Camera lifecycle with isolated helpers, synthetic frames and no network."""
import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

from aiortc import RTCIceGatherer, RTCPeerConnection
from aiortc.mediastreams import MediaStreamError
from PIL import Image

from roborock_agent import cloud, config, helper, robot, viewer


class CameraOff(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(robot, "RUN_DIR", self.home))
        self.enterContext(patch.object(config, "OUT_DIR", self.home))
        self.enterContext(patch.object(robot, "NAMES_FILE", self.home / "names"))
        self.enterContext(patch.object(cloud, "settings", return_value=("fixture", "fixture")))
        self.enterContext(patch.object(robot.mapviz, "render", return_value=b"map"))
        # Exercise aiortc SDP negotiation, never gather addresses or contact STUN.
        self.enterContext(patch.object(RTCIceGatherer, "gather", AsyncMock()))
        self.now = 100
        for module in (cloud, robot):
            self.enterContext(patch.object(module, "time", NS(monotonic=lambda: self.now)))
        self.restart()

    def restart(self):
        self.helper = helper.Helper()
        self.r, self.link = self.helper.robot, self.helper.cloud
        self.viewer, self.stream = self.helper.viewer, self.helper.stream
        self.addAsyncCleanup(self.stream.close)
        self.viewer._ensure_refresher = Mock()
        self.link._call = AsyncMock(return_value={})
        self.cam = self.r.camera = robot.Camera(NS(stop_preview=AsyncMock()))
        self.cam.open = AsyncMock(side_effect=self.open)
        self.cam.jpeg = AsyncMock(side_effect=self.cam.latest_jpeg)
        self.r.v1 = NS(
            status=NS(refresh=AsyncMock(), state_name="charging", battery=90, fan_power=None,
                      water_box_mode=None, mop_mode=None, error_code_name=None),
            rooms=NS(refresh=AsyncMock(), room_map={}),
            map_content=NS(refresh=AsyncMock(), map_data=NS(
                image=NS(data=None), rooms={}, vacuum_position=None, charger=None)),
        )

    def frame(self):
        self.cam._latest = NS(to_image=lambda: Image.new("RGB", (4, 4), "green"))
        self.cam._got_frame.set()
        self.cam.frame_no += 1
        self.cam.last_frame_at = self.now

    async def open(self):
        self.cam._started = True
        self.cam._pc = NS(close=AsyncMock())
        self.frame()

    def command(self, cmd):
        return self.helper.dispatch(cmd, {})

    async def offer(self, kind="video", direction="recvonly"):
        pc = RTCPeerConnection()
        try:
            pc.addTransceiver(kind, direction=direction)
            return (await pc.createOffer()).sdp
        finally:
            await pc.close()

    def uploads(self, field):
        return [call.args[2] for call in self.link._call.await_args_list
                if call.args[1] == "/ingest" and field in call.args[2]]

    async def passive(self):
        self.link._call.reset_mock()
        self.cam.open.reset_mock()
        self.r.snapshot = None
        for second in (0, 12, 24):
            self.now += 12
            stamp = f"2026-01-01T00:00:{second:02d}Z"
            self.link._note_viewer({"viewer_at": stamp, "server_time": stamp})
            self.assertTrue(self.link.app_open)
            self.link._push()
            await asyncio.gather(*self.link._work.values(), self.viewer._refresh_map(), self.link._push_still())
            self.assertEqual((await self.viewer.stream(None)).status, 503)
            self.assertEqual((await self.viewer.snapshot(None)).status, 404)
        self.assertEqual(self.viewer.viewers, 0)
        self.assertEqual((await self.viewer.map_png(None)).body, b"map")
        self.assertEqual(len(self.uploads("map_png_b64")), 1)
        self.assertEqual([b["status"]["camera_on"] for b in self.uploads("status")], [False] * 3)
        self.assertFalse(self.uploads("camera_jpeg_b64"))
        self.cam.open.assert_not_awaited()

    async def test_polls_map_mjpeg_and_old_peer_across_restart(self):
        offer = {"id": "old", "sdp": await self.offer()}
        await self.link._answer(offer)
        track, = self.stream.peers.values()
        track.queue.put_nowait(self.cam._latest)
        self.assertTrue(self.cam.latest_jpeg())
        self.assertEqual(await self.command("camera-off"), {"camera": "off"})
        self.assertIsNone(self.cam.latest_jpeg())
        self.assertEqual(self.cam.subscribers, 0)
        self.assertFalse(self.stream.peers)
        with self.assertRaises(MediaStreamError):
            await track.recv()
        self.assertEqual((self.home / "camera-off").stat().st_mode & 0o777, 0o600)
        await self.link._answer(offer)
        await self.passive()
        self.restart()
        await self.link._answer(offer)
        await self.passive()
        with patch.object(robot, "RUN_DIR", self.home / "other"):
            self.assertFalse(robot.Robot().camera_suppressed)

    async def test_already_closed_then_local_requests_share_preview_and_recover(self):
        for cmd in ("look", "watch"):
            await self.command("camera-off")
            self.cam.open.reset_mock()
            first, second = await asyncio.gather(self.command(cmd), self.command(cmd))
            self.assertEqual(first, second)
            self.cam.open.assert_awaited_once()
            self.assertIsNone(config.read_camera_off(self.home))
            if cmd == "look":
                self.assertTrue(Path(first["image"]).read_bytes().startswith(b"\xff\xd8"))
            else:
                self.assertIn("url", first)
            await self.link._push_still()
            self.assertEqual(len(self.uploads("camera_jpeg_b64")), 1)
            self.link._call.reset_mock()
            self.now += robot.CAMERA_STALL_S + 1
            await asyncio.gather(self.r.ensure_camera(), self.r.ensure_camera())
            self.assertEqual(self.cam.open.await_count, 2)

    async def test_invalid_duplicate_and_distinct_offers(self):
        await self.command("camera-off")
        sdp = await self.offer()
        incomplete = "\r\n".join(line for line in sdp.splitlines() if not line.startswith("a=fingerprint:"))
        with self.assertRaises(ValueError):
            await self.stream.answer(sdp)  # no offer ID was claimed
        for offer in ({"id": "", "sdp": sdp}, {"id": True, "sdp": sdp}, {"sdp": sdp},
                      {"id": "missing"}, {"id": "broken", "sdp": "bad"},
                      {"id": "incomplete", "sdp": incomplete},
                      {"id": "audio", "sdp": await self.offer("audio")},
                      {"id": "inactive", "sdp": await self.offer(direction="inactive")},
                      {"id": "sender", "sdp": await self.offer(direction="sendonly")},
                      {"id": "broken", "sdp": sdp}):
            await self.link._answer(offer)
            self.assertTrue(self.r.camera_suppressed)
            self.assertEqual(self.cam.subscribers, 0)
        self.cam.open.assert_not_awaited()
        await asyncio.gather(*(self.link._answer({"id": n, "sdp": sdp}) for n in (1, 1, 2)))
        self.cam.open.assert_awaited_once()
        self.assertEqual(self.cam.subscribers, 2)
        self.assertFalse(self.r.camera_suppressed)
        await self.link._push_still()
        self.assertEqual(len(self.uploads("camera_jpeg_b64")), 1)

    async def test_pending_poll_and_negotiation_cannot_rearm(self):
        sdp = await self.offer()
        for stage in ("poll", "negotiation"):
            offer = {"id": stage, "sdp": sdp}
            entered, release = asyncio.Event(), asyncio.Event()

            async def gate(*args):
                entered.set()
                await release.wait()
                return {"offers": [offer]}

            if stage == "poll":
                self.link._call.side_effect = gate
                task = asyncio.create_task(self.link._run())
            else:
                self.stream._gather_candidates = gate
                task = asyncio.create_task(self.link._answer(offer))
            await asyncio.wait_for(entered.wait(), 1)
            await self.command("camera-off")
            release.set()
            if stage == "poll":
                await asyncio.sleep(0)
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                await asyncio.gather(*self.link._work.values())
                self.link._call.side_effect = None
            else:
                await task
            self.cam.open.assert_not_awaited()
            self.restart()
            await self.link._answer(offer)
            self.cam.open.assert_not_awaited()
            self.assertTrue(self.r.camera_suppressed)

    async def test_busy_offer_is_consumed_and_cannot_bypass_cooldown(self):
        await self.command("camera-off")
        sdp = await self.offer()
        self.r.v1.status.state_name = "cleaning"
        await self.link._answer({"id": "busy", "sdp": sdp})
        self.r.v1.status.state_name = "idle"
        self.r.cloud.clock = lambda: self.now
        self.r.cloud._until = self.now + 75
        await self.link._answer({"id": "cooldown", "sdp": sdp})
        self.assertIn("75 s", self.link._call.call_args.args[2]["error"])
        self.now += 76
        for old in ("busy", "cooldown"):
            await self.link._answer({"id": old, "sdp": sdp})
        self.cam.open.assert_not_awaited()
        self.assertTrue(self.r.camera_suppressed)
        await self.link._answer({"id": "fresh", "sdp": sdp})
        self.cam.open.assert_awaited_once()
        self.assertFalse(self.r.camera_suppressed)

    async def test_setup_and_second_off_fence_queued_requests(self):
        await self.command("camera-off")
        started, resume = asyncio.Event(), asyncio.Event()

        async def setup():
            started.set()
            await resume.wait()
            await self.open()

        self.cam.open.side_effect = setup
        opening = asyncio.create_task(self.command("watch"))
        await asyncio.wait_for(started.wait(), 1)
        self.assertIsNotNone(config.read_camera_off(self.home))
        closing = asyncio.create_task(self.command("camera-off"))
        await asyncio.sleep(0)
        resume.set()
        await closing
        await asyncio.gather(opening, return_exceptions=True)
        self.cam._trait.stop_preview.assert_awaited_once()
        self.assertTrue(self.r.camera_suppressed)
        await self.passive()

        async with self.r._camera_lock:
            closing = asyncio.create_task(self.command("camera-off"))
            await asyncio.sleep(0)
            old = asyncio.create_task(self.command("watch"))
            await asyncio.sleep(0)
        await closing
        with self.assertRaises(RuntimeError):
            await old
        self.cam.open.assert_not_awaited()

    async def test_delayed_still_cannot_publish_after_off_even_after_reopen(self):
        await self.r.ensure_camera()
        entered, resume = asyncio.Event(), asyncio.Event()
        ensure = self.r.ensure_camera

        async def delayed(**kwargs):
            await ensure(**kwargs)
            entered.set()
            await resume.wait()

        with patch.object(self.r, "ensure_camera", delayed):
            still = asyncio.create_task(self.link._push_still())
            await asyncio.wait_for(entered.wait(), 1)
            await self.command("camera-off")
        await self.command("watch")
        resume.set()
        await still
        self.assertFalse(self.uploads("camera_jpeg_b64"))
        await self.link._push_still()
        self.assertEqual(len(self.uploads("camera_jpeg_b64")), 1)

    async def test_off_waits_for_an_upload_already_on_the_wire(self):
        entered, resume = asyncio.Event(), asyncio.Event()

        async def upload(*args):
            entered.set()
            await resume.wait()

        self.link._call.side_effect = upload
        still = asyncio.create_task(self.link._push_still())
        await asyncio.wait_for(entered.wait(), 1)
        viewer_waiting = asyncio.create_task(self.r.ensure_camera())
        await asyncio.sleep(0)
        await asyncio.wait_for(self.r.map(), 1)
        closing = asyncio.create_task(self.command("camera-off"))
        await asyncio.sleep(0)
        self.assertFalse(closing.done())
        resume.set()
        await asyncio.gather(still, viewer_waiting, closing)
        await self.link._push_still()
        self.assertEqual(len(self.uploads("camera_jpeg_b64")), 1)
        self.assertTrue(self.r.camera_suppressed)

    async def test_mjpeg_loop_and_subscriber_cannot_follow_a_new_generation(self):
        entered, resume = asyncio.Event(), asyncio.Event()

        async def write(data):
            entered.set()
            await resume.wait()

        resp = NS(prepare=AsyncMock(), write=AsyncMock(side_effect=write))
        with patch.object(viewer.web, "StreamResponse", return_value=resp):
            watching = asyncio.create_task(self.viewer.stream(None))
            await asyncio.wait_for(entered.wait(), 1)
            queue = self.cam.subscribe()
            queue.put_nowait(self.cam._latest)
            await self.command("camera-off")
            await self.command("watch")
            resume.set()
            await asyncio.wait_for(watching, 1)
        self.assertIsNone(queue.get_nowait())
        self.assertEqual(self.cam.subscribers, 0)
        resp.write.assert_awaited_once()

    async def test_refused_close_failed_stop_and_failed_reopen(self):
        await self.r.ensure_camera()
        for state in ("cleaning", None):
            self.r.v1.status.state_name = state
            with self.assertRaises(RuntimeError):
                await self.command("camera-off")
            self.cam._trait.stop_preview.assert_not_awaited()
        self.r.v1.status.state_name = "idle"
        self.cam._trait.stop_preview.side_effect = OSError
        with self.assertRaises(OSError):
            await self.command("camera-off")
        self.assertTrue(self.cam.is_open)
        self.assertFalse(self.r.camera_suppressed)
        self.assertIsNone(config.read_camera_off(self.home))
        self.cam._trait.stop_preview.side_effect = None
        await self.command("camera-off")
        self.cam.open.reset_mock()
        for state in ("cleaning", None):
            self.r.v1.status.state_name = state
            with self.assertRaises(RuntimeError):
                await self.command("watch")
            self.cam.open.assert_not_awaited()
        self.r.v1.status.state_name = "idle"
        self.cam.open.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            await self.command("look")
        self.assertIsNotNone(config.read_camera_off(self.home))
        await self.passive()

    async def test_storage_errors_surface_and_fail_closed(self):
        await self.r.ensure_camera()
        with patch.object(Path, "replace", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                await self.command("camera-off")
        self.assertFalse(self.cam.is_open)
        await self.passive()
        await self.command("camera-off")
        with patch.object(config, "clear_camera_off", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                await self.command("watch")
        self.assertFalse(self.cam._started)
        self.assertFalse(self.cam.is_open)
        await self.passive()
        with patch.object(config, "read_camera_off", side_effect=PermissionError), self.assertLogs(robot.LOG):
            self.restart()
        await self.link._answer({"id": "unknown", "sdp": await self.offer()})
        self.cam.open.assert_not_awaited()
        await self.passive()

    async def test_legacy_home_and_idle_close_allow_normal_viewer_start(self):
        await self.link._push_map()
        self.cam.open.assert_awaited_once()
        self.now += robot.CAMERA_IDLE_S + 1
        await self.r.close_camera(idle=True)
        self.assertFalse(self.cam.is_open)
        self.assertIsNone(config.read_camera_off(self.home))
        resp = NS(prepare=AsyncMock(), write=AsyncMock(side_effect=ConnectionResetError))
        with patch.object(viewer.web, "StreamResponse", return_value=resp):
            await self.viewer.stream(None)
        resp.write.assert_awaited_once()
        self.assertEqual(self.cam.open.await_count, 2)

    async def test_shutdown_with_preview_and_move_write_in_flight(self):
        await self.r.ensure_camera()
        self.r._rc_active = True
        entered, release, local_closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
        trace = []

        async def send(command, params):
            self.assertTrue(self.r._lock.locked())
            self.assertFalse(self.r._camera_lock.locked())
            trace.append(command)
            if command == "app_rc_move":
                entered.set()
                await release.wait()
                trace.append("move reply")
            return ["ok"]

        async def close_local():
            self.assertTrue(self.r._camera_lock.locked())
            trace.append("local close")
            local_closed.set()

        async def stop_preview():
            self.assertTrue(self.r._camera_lock.locked())
            self.assertFalse(self.r._lock.locked())
            self.assertFalse(self.r._rc_active)
            trace.append("preview stop")

        self.cam._pc.close.side_effect = close_local
        self.cam._trait.stop_preview.side_effect = stop_preview
        self.r.v1.command = NS(send=send)
        move = asyncio.create_task(self.helper.dispatch("move", {"speed": 0.1}))
        await asyncio.wait_for(entered.wait(), 1)
        shutdown = asyncio.create_task(self.r.close())
        try:
            await asyncio.wait_for(local_closed.wait(), 1)
            self.assertFalse(shutdown.done())
            self.assertFalse(self.r._camera_lock.locked())
            self.assertIsNone(self.cam.latest_jpeg())
            self.cam._trait.stop_preview.assert_not_awaited()
            with self.assertRaises(RuntimeError):
                await self.r.ensure_camera(explicit=True)
        finally:
            release.set()
        with self.assertRaises(robot.MoveInterrupted):
            await asyncio.wait_for(move, 1)
        await asyncio.wait_for(shutdown, 1)
        self.assertEqual(trace, ["app_rc_move", "local close", "move reply", "app_rc_end", "preview stop"])
        self.assertFalse(self.cam._started)
        self.assertIsNone(config.read_camera_off(self.home))

    async def test_shutdown_does_not_replay_failed_manual_exit_or_stop_unsafe_preview(self):
        await self.r.ensure_camera()
        self.r._rc_active = True
        entered, release = asyncio.Event(), asyncio.Event()

        async def lost_reply(command, params):
            entered.set()
            await release.wait()
            raise TimeoutError

        self.r.v1.command = NS(send=AsyncMock(side_effect=lost_reply))
        stop = asyncio.create_task(self.command("stop"))
        await asyncio.wait_for(entered.wait(), 1)
        shutdown = asyncio.create_task(self.r.close())
        await asyncio.sleep(0)
        release.set()
        with self.assertRaisesRegex(RuntimeError, "unconfirmed"):
            await asyncio.wait_for(stop, 1)
        await asyncio.wait_for(shutdown, 1)
        self.r.v1.command.send.assert_awaited_once_with("app_rc_end", None)
        self.cam._trait.stop_preview.assert_not_awaited()
        self.assertFalse(self.cam.is_open)
        self.assertTrue(self.cam._started)
