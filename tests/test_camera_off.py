"""Camera lifecycle with isolated helpers, synthetic frames and no network."""
import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock, Mock, patch

from aiortc import sdp
from aiortc.mediastreams import MediaStreamError
from PIL import Image

from roborock_agent import cloud, config, helper, robot, stream, viewer


class Peer:
    """Negotiation and sender callbacks only. No ICE, sockets or real media."""

    def __init__(self, config):
        self.config = config
        self.connectionState = "connected"
        self.localDescription = NS(sdp=description(direction="sendonly"))
        self.sender = object()
        self.events = {}

    def on(self, name):
        return lambda callback: self.events.update({name: callback})

    async def setRemoteDescription(self, offer):
        pass

    def addTrack(self, track):
        return self.sender

    async def createAnswer(self):
        return self.localDescription

    async def setLocalDescription(self, answer):
        pass

    def getTransceivers(self):
        return [NS(kind="video", sender=self.sender, currentDirection="sendonly")]

    async def close(self):
        self.connectionState = "closed"


def description(kind="video", direction="recvonly", fingerprints=True, port=9):
    session = sdp.SessionDescription()
    session.origin = "- 1 1 IN IP4 127.0.0.1"
    media = sdp.MediaDescription(kind, port, "UDP/TLS/RTP/SAVPF", [96])
    media.direction = direction
    media.rtcp_mux = True
    media.rtp.muxId = "0"
    media.rtp.codecs = [sdp.RTCRtpCodecParameters(mimeType="video/VP8", clockRate=90000, payloadType=96)]
    media.ice = sdp.RTCIceParameters(usernameFragment="test", password="f" * 24)
    if fingerprints:
        fingerprint = sdp.RTCDtlsFingerprint(algorithm="sha-256", value=":".join(["00"] * 32))
        media.dtls = sdp.RTCDtlsParameters(fingerprints=[fingerprint])
    session.media.append(media)
    return str(session)


class Service:
    """Synthetic single-slot service with separate page and machine bindings."""

    def __init__(self, clock):
        self.clock = clock
        self.phase = "off"
        self.calls = []
        self.number = 0
        self.page = "1" * 64
        self.claimed = asyncio.Event()
        self.answered = asyncio.Event()
        self.confirmed = asyncio.Event()
        self.offer = description()

    def prepare(self):
        if self.phase != "off":
            return "busy"
        self.number += 1
        self.key = f"{self.number:064x}"
        self.phase = "prepared"
        self.deadline = self.clock() + 35
        return self.key

    def viewer(self, op, page, key, challenge=None):
        if (page, key) != (self.page, self.key) or self.phase == "off":
            raise LookupError
        if op == "offer" and self.phase == "prepared":
            self.phase = "pending"
        elif op == "confirm" and self.phase == "challenge" and challenge == self.challenge:
            self.phase = "confirmed"
            self.confirmed.set()
        elif op == "heartbeat" and self.phase in ("answered", "live"):
            self.phase = "live"
            self.deadline = self.clock() + 8
        elif op == "stop":
            self.phase = "off"
        else:
            raise ValueError

    def peek(self):
        return {"waiting": int(self.phase == "pending")}

    async def call(self, method, path, body):
        assert method == "POST"
        if path == "/ingest":
            assert "camera_jpeg_b64" not in body
            return {}
        assert path.startswith("/v2/helper/")
        op = path.split("/")[-1]
        self.calls.append(op)
        now = self.clock()
        if op == "claim":
            assert set(body) == {"instance", "generation"}
            if self.phase != "pending":
                return {"phase": "off"}
            self.challenge = f"{100 + self.number:064x}"
            self.binding = dict(body, challenge=self.challenge)
            self.phase = "challenge"
            self.expires = now + 6
            self.claimed.set()
            return {"phase": "challenge", "challenge": self.challenge}
        if (any(body.get(k) != v for k, v in self.binding.items())
                or self.phase == "off" or now >= min(self.deadline, self.expires)):
            raise LookupError
        extra = {}
        if op == "grant" and self.phase == "challenge":
            return {"phase": "challenge"}
        if op == "grant" and self.phase == "confirmed":
            self.phase = "granted"
            extra["sdp"] = self.offer
        elif op == "answer" and self.phase == "granted" and body.get("sdp"):
            self.phase = "answered"
            self.answered.set()
        elif op == "end":
            assert body["reason"] in ("stopped", "busy", "unavailable")
            self.phase = "off"
            return {"phase": "off"}
        elif op != "lease" or self.phase not in ("granted", "answered", "live"):
            raise ValueError
        self.expires = now + 8
        return dict(phase=self.phase, lease_ms=1000 * min(8, self.deadline - now), **extra)


class CameraOff(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(robot, "RUN_DIR", self.home))
        self.enterContext(patch.object(config, "OUT_DIR", self.home))
        self.enterContext(patch.object(robot, "NAMES_FILE", self.home / "names"))
        self.enterContext(patch.object(cloud, "settings", return_value=("fixture", "fixture")))
        self.enterContext(patch.object(robot.mapviz, "render", return_value=b"map"))
        self.enterContext(patch.object(stream, "RTCPeerConnection", Peer))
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

    def uploads(self, field):
        return [call.args[2] for call in self.link._call.await_args_list
                if call.args[1] == "/ingest" and field in call.args[2]]

    async def passive(self):
        self.link._call.reset_mock()
        self.cam.open.reset_mock()
        self.r.snapshot = None
        self.link._sent.clear()
        self.link._call.return_value = {
            "viewer_at": "2026-01-01T00:00:00Z", "server_time": "2026-01-01T00:00:00Z",
            "waiting": 1, "offers": [{"id": 1, "sdp": description()}],
        }
        start = Mock()
        for _ in range(3):
            self.now += 12
            await self.link._poll()
            cloud._wake(self.link._call.return_value, lambda: False, start)
            self.assertFalse(self.link.app_open)
            self.link._push()
            await asyncio.gather(*self.link._work.values(), self.viewer._refresh_map())
            if self.r.camera_suppressed:
                self.assertEqual((await self.viewer.stream(None)).status, 503)
            self.assertEqual((await self.viewer.snapshot(None)).status, 404)
        start.assert_not_called()
        self.assertEqual(self.viewer.viewers, 0)
        self.assertEqual((await self.viewer.map_png(None)).body, b"map")
        self.assertEqual(len(self.uploads("map_png_b64")), 1)
        self.assertEqual([b["status"]["camera_on"] for b in self.uploads("status")], [False] * 3)
        self.assertFalse(self.uploads("camera_jpeg_b64"))
        self.cam.open.assert_not_awaited()

    async def test_passive_with_and_without_suppression_and_across_restart(self):
        await self.passive()
        await self.command("camera-off")
        self.assertEqual((self.home / "camera-off").stat().st_mode & 0o777, 0o600)
        await self.passive()
        self.restart()
        self.assertTrue(self.r.camera_suppressed)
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
            self.link._push()
            await asyncio.gather(*self.link._work.values())
            self.assertFalse(self.uploads("camera_jpeg_b64"))
            self.link._call.reset_mock()
            self.now += robot.CAMERA_STALL_S + 1
            await asyncio.gather(self.r.ensure_camera(), self.r.ensure_camera())
            self.assertEqual(self.cam.open.await_count, 2)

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
        with self.assertRaises(RuntimeError):
            self.r.claim_offer("a" * 64, self.r.camera_generation)
        self.cam.open.assert_not_awaited()
        await self.passive()

    async def test_legacy_home_and_idle_close_allow_normal_viewer_start(self):
        await self.link._push_map()
        self.cam.open.assert_not_awaited()
        await self.r.ensure_camera()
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

    def pending(self):
        service = self.service = Service(lambda: self.now)
        self.link._call = AsyncMock(side_effect=service.call)
        self.link.instance = "2" * 64
        self.r.remote_generation = "3" * 64
        self.serial = getattr(self, "serial", 0) + 1
        service.number = self.serial
        key = service.prepare()
        service.viewer("offer", service.page, key)
        return service

    async def connected(self, service=None):
        service = service or self.pending()
        async def sleep(delay):
            if not service.confirmed.is_set():
                await service.confirmed.wait()
            else:
                self.assertLessEqual(delay, 2)
                await self.tick.wait()
                self.tick.clear()
                self.now += 2  # Wake the scheduler at two-second intervals, even for shorter leases.

        self.tick = asyncio.Event()
        self.enterContext(patch.object(cloud, "sleep", sleep))
        task = asyncio.create_task(self.link._poll())
        self.link._loops = [task]
        self.addAsyncCleanup(self.link.close)
        await asyncio.wait_for(service.claimed.wait(), 1)
        self.assertEqual(service.peek(), {"waiting": 0})
        service.viewer("confirm", service.page, service.key, service.challenge)
        await asyncio.wait_for(service.answered.wait(), 1)
        track, = self.stream.peers.values()
        return task, track

    async def receive(self, track):
        async with asyncio.timeout(1):
            task = asyncio.create_task(track.recv())
            while track.queue is None and not task.done():
                await asyncio.sleep(0)
            if track.queue is not None:
                track.queue.put_nowait(NS(reformat=lambda **kw: NS(), pts=10, time_base=1))
            return await task

    async def test_single_activation_playback_stop_and_restore(self):
        await self.command("camera-off")
        service = Service(lambda: self.now)
        self.link.instance, self.r.remote_generation = "2" * 64, "3" * 64
        self.link._call.side_effect = service.call
        start = Mock()
        await self.link._poll()
        for invalid in ({}, {"waiting": True}, {"waiting": 2}, {"waiting": "1"}):
            cloud._wake(invalid, lambda: False, start)
        key = service.prepare()
        cloud._wake(service.peek(), lambda: False, start)
        start.assert_not_called()
        self.assertEqual(service.prepare(), "busy")
        service.viewer("offer", service.page, key)
        cloud._wake(service.peek(), lambda: False, start)
        start.assert_called_once()
        self.cam.open.assert_not_awaited()
        task, track = await self.connected(service)
        self.assertEqual(service.binding, dict(instance="2" * 64, generation="3" * 64,
                                               challenge=service.challenge))
        self.assertEqual(service.calls[:6], ["claim", "claim", "grant", "grant", "lease", "answer"])
        self.cam.open.assert_not_awaited()
        await self.link._poll()
        self.assertEqual((await self.receive(track)).pts, 10)
        self.cam.open.assert_awaited_once()
        self.assertTrue(self.r.camera_suppressed)
        self.assertEqual((await self.viewer.stream(None)).status, 503)
        self.assertEqual(self.cam.local_subscribers, 0)
        with self.assertRaises(RuntimeError):
            await self.r.open_remote(track.attempt)
        service.viewer("heartbeat", service.page, key)
        self.now += 2
        await track.attempt.validate()
        self.assertEqual(track.attempt.phase, "live")
        await self.receive(track)
        service.viewer("stop", service.page, key)
        with self.assertRaises(LookupError):
            await track.attempt.validate()
        await asyncio.wait_for(task, 1)
        track.stop()
        with self.assertRaises(MediaStreamError):
            await track.recv()
        self.assertFalse(self.stream.peers)
        self.assertFalse(self.cam.is_open)
        self.cam._trait.stop_preview.assert_awaited_once()
        await self.link._poll()
        cloud._wake(service.peek(), lambda: False, start)
        start.assert_called_once()
        self.cam.open.assert_awaited_once()

    async def test_stop_before_claim_and_replay_after_restart(self):
        service = self.pending()
        service.viewer("stop", service.page, service.key)
        await self.link._poll()
        self.assertEqual(service.calls, ["claim"])
        await self.command("camera-off")
        service = self.pending()
        task, track = await self.connected(service)
        old = track.attempt
        await self.command("camera-off")
        await asyncio.wait_for(task, 1)
        self.assertNotEqual(self.r.remote_generation, old.binding["generation"])
        with self.assertRaises(RuntimeError):
            await self.r.open_remote(old)
        self.cam.open.assert_not_awaited()
        self.restart()
        self.assertNotEqual(self.link.instance, old.binding["instance"])
        self.assertNotEqual(self.r.remote_generation, old.binding["generation"])
        self.link._call.return_value = dict(phase="challenge", challenge=service.challenge)
        await self.link._poll()
        self.link._call.assert_awaited_once()
        with self.assertRaises(MediaStreamError):
            await track.recv()
        self.cam.open.assert_not_awaited()

    async def test_local_off_during_claim_grant_and_negotiation(self):
        for stage in ("claim", "grant", "negotiate"):
            service = self.pending()
            entered, release = asyncio.Event(), asyncio.Event()

            async def delayed(method, path, body):
                if path.endswith("grant"):
                    service.viewer("confirm", service.page, service.key, service.challenge)
                reply = await service.call(method, path, body)
                if path.endswith(stage):
                    entered.set()
                    await release.wait()
                return reply

            async def negotiate(pc, answer):
                entered.set()
                await release.wait()

            self.link._call.side_effect = delayed
            with patch.object(Peer, "setLocalDescription", negotiate):
                task = asyncio.create_task(self.link._poll())
                await asyncio.wait_for(entered.wait(), 1)
                await self.command("camera-off")
                release.set()
                await asyncio.wait_for(task, 1)
            self.cam.open.assert_not_awaited()
            self.assertFalse(self.stream.peers)
            self.assertNotIn("answer", service.calls)
            self.restart()

    async def test_invalid_descriptions_and_grants(self):
        for index, offer in enumerate(("", "bad", description("audio"), description(port=0),
                                       description(fingerprints=False), description(direction="inactive"),
                                       description(direction="sendonly"))):
            self.link._call.side_effect = [
                dict(phase="challenge", challenge=f"{index:064x}"),
                dict(phase="granted", sdp=offer, lease_ms=8000),
                dict(phase="off"),
            ]
            if offer:
                with self.assertRaises(ExceptionGroup) as error:
                    await self.link._poll()
                self.assertIsNotNone(error.exception.subgroup(ValueError))
            else:
                await self.link._poll()
            self.assertFalse(self.stream.peers)
        self.cam.open.assert_not_awaited()

    async def test_lost_grant_is_not_retried(self):
        self.link._call.side_effect = [
            dict(phase="challenge", challenge="f" * 64), TimeoutError(), dict(phase="off"),
            dict(phase="challenge", challenge="f" * 64),
        ]
        with self.assertRaises(ExceptionGroup):
            await self.link._poll()
        await self.link._poll()
        self.assertEqual([c.args[1].split("/")[-1] for c in self.link._call.await_args_list],
                         ["claim", "grant", "end", "claim"])
        self.cam.open.assert_not_awaited()

    async def test_lease_limits_and_inflight_expiry(self):
        for delay, duration, phase in ((1, 1000, "granted"), (6, 8000, "granted"), (0, True, "granted"),
                                       (0, -1, "granted"), (0, None, "granted"), (0, 8000, "off")):
            attempt = self.r.remote = cloud.Attempt(self.link)

            async def slow(*args):
                self.now += delay
                return dict(phase=phase, lease_ms=duration)

            self.link._call.side_effect = slow
            with self.assertRaises(RuntimeError):
                await attempt.validate()
            self.assertTrue(attempt.stopped.is_set())
        attempt = self.r.remote = cloud.Attempt(self.link)
        start = self.now
        delay, phase = 2, "granted"
        await attempt.validate()
        self.assertEqual(attempt.until, start + 8)
        for _ in range(6):
            self.now += 3
            await attempt.validate()
        self.assertEqual(attempt.until, start + 35)
        self.now = start + 35
        with self.assertRaises(RuntimeError):
            await attempt.validate()

    async def test_stop_in_guard_or_shielded_startup(self):
        for stage in ("guard", "opening", "local-off"):
            task, track = await self.connected()
            entered, release = asyncio.Event(), asyncio.Event()

            async def gate():
                entered.set()
                await release.wait()
                if stage != "guard":
                    await self.open()

            if stage == "guard":
                self.r.v1.status.refresh.side_effect = gate
            else:
                self.cam.open.side_effect = gate
            read = asyncio.create_task(track.recv())
            await asyncio.wait_for(entered.wait(), 1)
            if stage == "local-off":
                off = asyncio.create_task(self.command("camera-off"))
                await track.attempt.stopped.wait()
            else:
                self.service.viewer("stop", self.service.page, self.service.key)
                with self.assertRaises(LookupError):
                    await track.attempt.validate()
            release.set()
            with self.assertRaises(MediaStreamError):
                await asyncio.wait_for(read, 1)
            await asyncio.wait_for(task, 1)
            if stage == "local-off":
                await off
            self.assertEqual(self.cam.open.await_count, int(stage != "guard"))
            self.assertEqual(self.cam._trait.stop_preview.await_count, int(stage != "guard"))
            self.assertFalse(self.cam.is_open)
            self.restart()

    async def test_busy_unknown_job_and_network_loss(self):
        for failure in ("cleaning", "device_offline", "locked", None, "busy", "network"):
            task, track = await self.connected()
            if failure == "busy":
                self.r.cloud._until = self.r.cloud.clock() + 75
            elif failure == "network":
                self.link._call.side_effect = OSError
            else:
                self.r.v1.status.state_name = failure
            with self.assertRaises(MediaStreamError):
                await self.receive(track)
            await asyncio.wait_for(task, 1)
            self.cam.open.assert_not_awaited()
            self.assertFalse(self.stream.peers)
            self.restart()

    async def test_shared_local_use_survives_remote_stop(self):
        for join in ("before", "during", "subscriber"):
            if join == "before":
                await self.r.ensure_camera()
            task, track = await self.connected()
            await self.receive(track)
            if join == "during":
                await self.command("look")
            if join == "subscriber":
                self.cam.subscribe()
            pc, = self.stream.peers
            pc.connectionState = "failed"
            await pc.events["connectionstatechange"]()
            await asyncio.wait_for(task, 1)
            self.assertTrue(self.cam.is_open)
            self.cam._trait.stop_preview.assert_not_awaited()
            await self.command("camera-off")
            self.assertFalse(self.cam.is_open)
            self.cam._trait.stop_preview.assert_awaited_once()
            config.clear_camera_off(self.home)
            self.restart()

    async def test_stall_expiry_and_deferred_cleanup(self):
        for loss in ("stall", "expired", "exit", "network"):
            task, track = await self.connected()
            await self.receive(track)
            self.r.v1.status.state_name = "cleaning"
            if loss == "stall":
                with patch.object(stream, "STALL_S", 0), self.assertRaises(MediaStreamError):
                    await track.recv()
            elif loss == "expired":
                self.now += 8
                with self.assertRaises(MediaStreamError):
                    await track.recv()
            elif loss == "network":
                self.link._call.side_effect = OSError
                with self.assertRaises(OSError):
                    await track.attempt.validate()
            else:
                await self.link.close()
            if not task.cancelled():
                await asyncio.wait_for(task, 1)
            self.assertFalse(self.cam.is_open)
            self.assertTrue(self.cam._started)
            self.cam._trait.stop_preview.assert_not_awaited()
            self.r.v1.status.state_name = "charging"
            await self.r.close_camera(idle=True)
            self.cam._trait.stop_preview.assert_awaited_once()
            self.cam.open.assert_awaited_once()
            self.restart()

    async def test_renewal_cannot_replace_viewer_heartbeat(self):
        task, track = await self.connected()
        await self.receive(track)
        service = self.service
        service.viewer("heartbeat", service.page, service.key)
        start = self.now
        for elapsed in (2, 4, 6):
            self.tick.set()
            async with asyncio.timeout(1):
                while self.now < start + elapsed:
                    await asyncio.sleep(0)
            self.assertEqual(track.attempt.phase, "live")
            self.assertEqual(track.attempt.until, start + 8)
        self.tick.set()
        await asyncio.wait_for(task, 1)
        self.assertEqual(self.now, start + 8)
        self.assertFalse(self.cam.is_open)
        self.cam.open.assert_awaited_once()
        self.cam._trait.stop_preview.assert_awaited_once()

    async def test_idle_recovery_ignores_remote_subscription(self):
        task, track = await self.connected()
        await self.receive(track)
        self.cam.last_frame_at -= robot.CAMERA_STALL_S + 1
        clock = NS(**vars(asyncio))
        clock.sleep = AsyncMock(side_effect=[None, asyncio.CancelledError])
        with patch.object(robot, "asyncio", clock), self.assertRaises(asyncio.CancelledError):
            await self.r._close_idle_camera()
        self.cam.open.assert_awaited_once()
        self.cam._trait.stop_preview.assert_not_awaited()
        await self.command("camera-off")
        await asyncio.wait_for(task, 1)
        self.cam._trait.stop_preview.assert_awaited_once()
        self.assertFalse(self.stream.peers)

    async def test_unconfirmed_end_and_late_peer_callback_cannot_drop_successor(self):
        task, track = await self.connected()
        await self.receive(track)
        pc, = self.stream.peers
        self.link._call.side_effect = OSError
        with self.assertLogs(cloud.LOG, level="INFO") as logs:
            track.stop()
            await asyncio.wait_for(task, 1)
        self.assertIn("unconfirmed", logs.output[-1])
        task, current = await self.connected()
        await self.receive(current)
        pc.connectionState = "failed"
        await pc.events["connectionstatechange"]()
        await self.r.release_remote(track.attempt)
        self.assertFalse(current.attempt.stopped.is_set())
        self.assertTrue(self.cam.is_open)
        current.stop()
        await asyncio.wait_for(task, 1)
        self.assertEqual(self.cam.open.await_count, 2)
        self.assertEqual(self.cam._trait.stop_preview.await_count, 2)

    async def test_confirmation_cannot_cross_local_off_or_process_change(self):
        service = self.pending()
        old = self.r.remote = cloud.Attempt(self.link)
        _, reply = await old.request("claim")
        old.binding["challenge"] = reply["challenge"]
        service.viewer("confirm", service.page, service.key, reply["challenge"])
        await self.command("camera-off")
        with self.assertRaises(cloud.Expired):
            await old.approved("grant")
        self.r.remote = None
        for restart in (False, True):
            if restart:
                self.restart()
                self.link._call.side_effect = service.call
            new = self.r.remote = cloud.Attempt(self.link)
            new.binding["challenge"] = reply["challenge"]
            with self.assertRaises(LookupError):
                await new.approved("grant")
            self.r.remote = None
            await self.link._poll()
            self.cam.open.assert_not_awaited()

    async def test_waker_and_machine_request_use_versioned_paths(self):
        opener = Mock()
        response = NS(read=lambda: b'{"waiting":1}')
        opener.open.return_value = MagicMock()
        opener.open.return_value.__enter__.return_value = response
        with patch.object(cloud.urllib.request, "build_opener", return_value=opener):
            self.assertEqual(cloud._peek("https://example.invalid", "fixture"), {"waiting": 1})
        req = opener.open.call_args.args[0]
        self.assertEqual(req.full_url, "https://example.invalid/api/roborock_live/v2/helper/peek")
        self.assertEqual(req.get_method(), "GET")
        self.assertEqual(req.get_header("X-build-server-token"), "fixture")
        session = self.link._session = Mock()
        session.request.return_value = MagicMock()
        session.request.return_value.__aenter__.return_value = NS(status=404)
        with self.assertRaises(RuntimeError):
            await cloud.CloudLink._call(self.link, "POST", "/v2/helper/claim", {})
        session.request.assert_called_once_with("POST", "fixture/api/roborock_live/v2/helper/claim",
                                                json={}, allow_redirects=False)

    async def test_answer_loss_preserves_local_preview(self):
        await self.r.ensure_camera()
        service = self.pending()

        async def lost(method, path, body):
            if path.endswith("grant"):
                service.viewer("confirm", service.page, service.key, service.challenge)
            reply = await service.call(method, path, body)
            if path.endswith("answer"):
                raise OSError
            return reply

        self.link._call.side_effect = lost
        with self.assertRaises(ExceptionGroup):
            await self.link._poll()
        self.assertEqual(service.calls.count("answer"), 1)
        self.assertFalse(self.stream.peers)
        self.assertTrue(self.cam.is_open)
        self.cam.open.assert_awaited_once()
        self.cam._trait.stop_preview.assert_not_awaited()

    async def test_stop_after_start_ack_interrupts_wait_for_first_frame(self):
        task, track = await self.connected()
        started = asyncio.Event()

        async def opening():
            self.cam._started = True
            started.set()
            await asyncio.Event().wait()

        self.cam.open.side_effect = opening
        read = asyncio.create_task(track.recv())
        await asyncio.wait_for(started.wait(), 1)
        track.stop()
        await asyncio.wait_for(task, 1)
        with self.assertRaises(asyncio.CancelledError):
            await read
        self.cam.open.assert_awaited_once()
        self.cam._trait.stop_preview.assert_awaited_once()
        self.assertFalse(self.cam._started)

    async def test_challenge_expires_before_grant(self):
        self.pending()

        async def expire(delay):
            self.now += 6

        with patch.object(cloud, "sleep", expire):
            await self.link._poll()
        self.assertEqual(self.service.calls, ["claim", "grant", "end"])
        self.cam.open.assert_not_awaited()
