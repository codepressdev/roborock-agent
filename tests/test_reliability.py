"""Offline tests using the V1 strategies and camera trait with a fake wire and clock."""

import asyncio
import base64
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

from av import VideoFrame
from roborock.devices.cache import DeviceCacheData
from roborock.devices.rpc.v1_channel import RpcChannel
from roborock.devices.traits.v1.camera import CameraTrait
from roborock.exceptions import RoborockException
from roborock.protocols.camera_signaling import hash_camera_password
from roborock.protocols.v1_protocol import LocalProtocolVersion
from roborock.roborock_message import RoborockMessage, RoborockMessageProtocol
from roborock.roborock_typing import RoborockCommand as C

from roborock_agent import cloud, robot, stream, transport, viewer


class Clock:
    now = 0.0

    def __call__(self):
        return self.now

    async def sleep(self, delay):
        self.now += delay
        await asyncio.sleep(0)


class Peer:
    """aiortc stand-in for both the incoming preview and outgoing browsers."""

    def __init__(self, config=None):
        self.config = config
        self.connectionState = "new"
        self.events = {}
        self.localDescription = NS(sdp="fixture")

    def on(self, event):
        return lambda handler: self.events.update({event: handler})

    def getTransceivers(self):
        return [NS(kind="video")]

    def addTrack(self, *args, **kwargs):
        pass

    addTransceiver = addTrack

    async def createOffer(self, *args):
        return self.localDescription

    createAnswer = setLocalDescription = setRemoteDescription = addIceCandidate = createOffer

    async def close(self):
        self.connectionState = "closed"


class Reliability(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.home = Path(tmp)
        self.clock = Clock()
        for module in (robot, cloud):
            self.enterContext(patch.object(module, "time", NS(monotonic=self.clock)))
        self.enterContext(patch.object(robot, "RUN_DIR", self.home))
        self.enterContext(patch.object(robot, "NAMES_FILE", self.home / "names"))
        self.enterContext(patch.object(robot, "_mqtt_client_id", return_value="fixture"))
        self.enterContext(patch.object(robot, "_read_pattern", return_value="1234"))
        self.enterContext(patch("aiortc.RTCPeerConnection", Peer))
        self.enterContext(patch.object(stream, "RTCPeerConnection", Peer))
        self.enterContext(patch.object(robot.mapviz, "render", return_value=b"map"))
        self.r = robot.Robot()
        self.r.cloud = self.scheduler()
        self.trace = []
        self.active = 0
        self.peak = 0
        self.fail_local = set()
        self.responses = {}
        self.real_rpc = RpcChannel._send_rpc
        self.enterContext(patch.object(RpcChannel, "_send_rpc", side_effect=self.wire))
        cache = NS(get=AsyncMock(return_value=DeviceCacheData()), set=AsyncMock())
        self.lan = NS(is_connected=True, connect=AsyncMock(), subscribe=AsyncMock(), close=Mock())
        self.channel = transport.AgentChannel("fixture", NS(endpoint="fixture"), NS(health_manager=None),
                                              lambda _: self.lan, cache)
        self.channel.scheduler = self.r.cloud
        self.channel._local_channel = self.lan
        adaptive = self.channel.rpc_channel
        md = NS(vacuum_position=NS(x=1, y=2, a=3), vacuum_room=1, charger=None,
                rooms={1: NS(x0=0, y0=0, x1=3, y1=4)}, image=NS(data=None))
        self.r.v1 = NS(
            status=NS(refresh=lambda: adaptive.send_command(C.GET_STATUS), state_name="charging",
                      battery=99, fan_power=None, water_box_mode=None, mop_mode=None, error_code_name=None),
            rooms=NS(refresh=lambda: adaptive.send_command(C.GET_ROOM_MAPPING), room_map={1: NS(name="Test")}),
            map_content=NS(refresh=lambda: self.channel.map_rpc_channel.send_command(C.GET_MAP_V1), map_data=md),
            command=NS(send=lambda cmd, params: adaptive.send_command(cmd, params=params)),
        )
        self.viewer = viewer.Viewer(self.r)
        self.stream = stream.StreamServer(self.r)
        self.link = cloud.CloudLink(self.r, self.stream, self.viewer, "", "")
        self.link._call = AsyncMock(return_value={})

    def scheduler(self):
        return transport.Scheduler(self.home / "retry", self.r._eligible, clock=self.clock,
                                   sleep=self.clock.sleep, wall=self.clock)

    def camera(self, channel=None):
        trait = CameraTrait()
        trait._rpc_channel = self.channel.mqtt_rpc_channel
        self.r.camera = robot.Camera(trait, channel)
        self.responses.update({
            C.GET_TURN_SERVER: {"urls": ["turn:fixture"]},
            C.GET_DEVICE_SDP: {"type": "answer", "sdp": "fixture"},
        })
        return self.r.camera

    def v1_camera(self):
        """Use real V1 local encoding, subscription, response matching and decoding."""
        self.r.dev = self.channel
        self.lan.protocol_version = LocalProtocolVersion.V1
        self.lan.subscribe.return_value = Mock()
        self.starts = []

        async def publish(message):
            self.assertEqual(message.protocol, RoborockMessageProtocol.GENERAL_REQUEST)
            request = json.loads(json.loads(message.payload)["dps"]["101"])
            op = request["method"]
            if op == C.START_CAMERA_PREVIEW:
                self.starts.append(request["params"])
            reply = self.lan.subscribe.call_args.args[0]
            value = self.responses.get(op, "ok")
            result = await value() if callable(value) else value
            data = json.dumps({"id": request["id"], "result": result})
            reply(RoborockMessage(protocol=RoborockMessageProtocol.GENERAL_RESPONSE,
                                  payload=json.dumps({"dps": {"102": data}}).encode()))

        self.lan.publish = publish
        return self.camera(self.channel)

    def frame(self):
        cam = self.r.camera
        cam.last_frame_at = self.clock()
        cam.frame_no += 1
        cam._got_frame.set()
        cam.latest_jpeg = Mock(return_value=b"still")
        cam.jpeg = AsyncMock(return_value=b"still")

    async def wire(self, strategy, request, logger):
        op = request.method
        self.trace.append((self.clock(), strategy.name, op))
        if strategy.name == "local":
            if op in self.fail_local:
                raise RoborockException("LAN error") from TimeoutError()
            if hasattr(strategy.channel, "publish"):
                return await self.real_rpc(strategy, request, logger)
            return {}
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(0)
            if op == C.GET_NETWORK_INFO:
                return {"ip": "127.0.0.1"}
            value = self.responses.get(op, {})
            if callable(value):
                return await value()
            return value
        finally:
            self.active -= 1

    @property
    def mqtt(self):
        return [(t, op) for t, mode, op in self.trace if mode == "mqtt"]

    async def timeout(self):
        raise RoborockException("sensitive detail") from TimeoutError()

    @property
    def local_camera_calls(self):
        return [(round(t, 3), op) for t, mode, op in self.trace
                if mode == "local" and op not in (C.GET_STATUS, C.GET_ROOM_MAPPING)]

    def approved(self):
        attempt = self.r.remote = cloud.Attempt(self.link)
        attempt.binding["challenge"] = "4" * 64
        attempt.answered.set()
        self.link._call.return_value = {"phase": "answered", "lease_ms": 8000}
        return attempt

    async def test_local_and_remote_share_preview_until_frames_then_map(self):
        cam = self.v1_camera()
        await self.channel._local_connect()
        frames = asyncio.Queue()

        async def start():
            await self.clock.sleep(0.2)  # pacing starts at the reply
            return ["ok"]

        async def ice():
            cam._pc.events["track"](NS(kind="video", recv=frames.get))
            # A frame arrives during the gap before the next ICE request.
            frames.put_nowait(VideoFrame(2, 2))
            return [base64.b64encode(b'{"candidate":"1 1 udp 42 127.0.0.1 1234 typ host"}').decode()]

        self.responses.update({C.START_CAMERA_PREVIEW: start, C.GET_DEVICE_ICE: ice})
        with self.assertLogs(transport.LOG, level="INFO") as logs:
            local = cam.subscribe()
            attempt = self.approved()
            remote = stream.RobotVideoTrack(self.r, attempt)
            remote.queue = cam.subscribe(remote=True)
            await asyncio.wait_for(asyncio.gather(self.r.ensure_camera(), self.r.open_remote(attempt)), 2)
            snap = await self.r.watch_map()
        self.assertEqual(len(self.starts), 1)
        self.assertEqual(self.starts[0]["client_id"], "fixture")
        self.assertEqual(self.starts[0]["password"], hash_camera_password("1234"))
        self.assertEqual([r.getMessage() for r in logs.records if r.msg.startswith("lan ")],
                         ["lan start_camera_preview"])
        self.assertEqual(cam._pc.config.iceServers, [])
        self.assertEqual(cam.subscribers, 2)
        self.assertEqual(cam.frame_no, 1)
        self.assertLess(cam.last_frame_at, snap.captured)
        self.assertEqual(self.mqtt, [(0, C.GET_NETWORK_INFO), (5, C.GET_MAP_V1)])

        async def received_pts():
            pair = await asyncio.wait_for(asyncio.gather(local.get(), remote.recv()), 1)
            self.assertEqual(pair[0].pts, pair[1].pts)
            return pair[0].pts

        first = await received_pts()
        await self.clock.sleep(0.1)
        frames.put_nowait(VideoFrame(2, 2))
        self.assertGreater(await received_pts(), first)
        self.assertEqual(cam.frame_no, 2)
        remote.stop()
        cam.unsubscribe(local)
        with self.assertLogs(transport.LOG, level="INFO") as logs:
            await self.r.close_camera()
        self.assertEqual([r.getMessage() for r in logs.records], ["lan stop_camera_preview"])
        self.assertEqual(self.local_camera_calls, [
            (0, C.START_CAMERA_PREVIEW), (0.8, C.SEND_SDP_TO_ROBOT),
            (1.4, C.GET_DEVICE_SDP), (2, C.GET_DEVICE_ICE), (5.1, C.STOP_CAMERA_PREVIEW)])
        self.assertEqual(self.mqtt, [(0, C.GET_NETWORK_INFO), (5, C.GET_MAP_V1)])

    async def test_no_lan_at_start_stays_on_mqtt_after_reconnect(self):
        cam = self.v1_camera()
        self.lan.is_connected = False
        self.camera_ready(cam)

        async def connect():
            self.lan.is_connected = True
            return {}

        self.responses[C.START_CAMERA_PREVIEW] = connect
        await self.r.ensure_camera()
        self.assertEqual(len(cam._pc.config.iceServers), 2)
        await self.r.close_camera()
        self.assertEqual(self.local_camera_calls, [])
        self.assertEqual(self.mqtt, [(0, C.GET_STATUS), (1.5, C.START_CAMERA_PREVIEW),
                                     (3, C.GET_TURN_SERVER), (4.5, C.SEND_SDP_TO_ROBOT),
                                     (6, C.GET_DEVICE_SDP), (7.5, C.GET_DEVICE_ICE),
                                     (9, C.STOP_CAMERA_PREVIEW)])

    async def test_local_loss_after_start_defers_stop_until_lan_returns(self):
        cam = self.v1_camera()

        async def disconnect():
            self.lan.is_connected = False
            return ["ok"]

        self.responses[C.START_CAMERA_PREVIEW] = disconnect
        with self.assertRaises(RoborockException):
            await self.r.ensure_camera()
        self.assertTrue(cam._started)
        self.assertIsNone(cam._pc)
        self.clock.now += 30
        with self.assertRaises(RoborockException):
            await self.r.ensure_camera()
        self.assertEqual(self.local_camera_calls, [(0, C.START_CAMERA_PREVIEW)])
        self.lan.is_connected = True
        await self.r.close_camera()
        self.assertEqual(self.local_camera_calls[-1][1], C.STOP_CAMERA_PREVIEW)
        self.assertFalse(cam._started)
        self.assertEqual(self.mqtt, [])

    async def test_local_rejection_and_ambiguous_start_never_replay_or_stop(self):
        cam = self.v1_camera()
        for result in (["rejected"], self.timeout):
            self.responses[C.START_CAMERA_PREVIEW] = result
            with self.assertRaises(RoborockException):
                await self.r.ensure_camera()
            self.lan.is_connected = False
            with self.assertRaises(RuntimeError):
                await self.r.ensure_camera()
            await self.r._cleanup_preview()
            self.assertFalse(cam._started)
            self.assertEqual(self.mqtt, [])
            self.assertEqual(self.r.cloud.retry_s, 0)
            self.lan.is_connected = True
            self.clock.now += 30
        self.assertEqual(self.local_camera_calls, [(0, C.START_CAMERA_PREVIEW), (30, C.START_CAMERA_PREVIEW)])

    async def test_local_offer_timeout_cleans_up_once_without_fallback(self):
        cam = self.v1_camera()
        self.responses[C.SEND_SDP_TO_ROBOT] = self.timeout
        with self.assertRaises(RoborockException):
            await self.r.ensure_camera()
        self.assertFalse(cam._started)
        self.assertIsNone(cam._pc)
        self.assertEqual(self.local_camera_calls, [
            (0, C.START_CAMERA_PREVIEW), (0.6, C.SEND_SDP_TO_ROBOT), (1.2, C.STOP_CAMERA_PREVIEW)])
        self.assertEqual(self.mqtt, [])

    async def test_local_polling_is_bounded_and_spaced(self):
        cam = self.v1_camera()
        self.responses[C.GET_DEVICE_SDP] = [{"dev_sdp": "retry"}]
        with self.assertRaisesRegex(RuntimeError, "never answered"):
            await self.r.ensure_camera()
        self.assertFalse(cam._started)
        self.assertEqual([t for t, op in self.local_camera_calls if op == C.GET_DEVICE_SDP],
                         [1.2, 1.8, 2.4, 3, 3.6, 4.2, 4.8, 5.4, 6, 6.6])
        self.assertEqual(self.local_camera_calls[-1], (7.2, C.STOP_CAMERA_PREVIEW))
        self.assertEqual(self.mqtt, [])

    async def test_local_idle_stop_rechecks_subscribers_and_does_not_replay_timeout(self):
        cam = self.v1_camera()
        self.camera_ready(cam)
        await self.r.ensure_camera()
        cam.last_used = -200

        async def join(delay):
            await self.clock.sleep(delay)
            self.viewer_queue = cam.subscribe()

        self.r.cloud.sleep = join
        with self.assertNoLogs(transport.LOG, level="INFO"), self.assertRaises(RoborockException):
            await self.r.close_camera(idle=True)
        self.assertTrue(cam.is_open)
        cam.unsubscribe(self.viewer_queue)
        self.responses[C.STOP_CAMERA_PREVIEW] = self.timeout
        with self.assertRaises(RoborockException):
            await self.r.close_camera()
        self.lan.is_connected = False
        with self.assertRaises(RuntimeError):
            await self.r.close_camera()
        self.assertTrue(cam.is_open)
        self.assertEqual([op for _, op in self.local_camera_calls].count(C.STOP_CAMERA_PREVIEW), 1)
        self.assertEqual(self.mqtt, [])
        await cam.close_local()

    async def test_local_job_during_gap_and_unknown_state_prevent_setup_and_stop(self):
        cam = self.v1_camera()
        self.fail_local.add(C.GET_STATUS)
        with self.assertRaises(RoborockException):
            await self.r.ensure_camera()
        self.fail_local.clear()

        async def begin(delay):
            self.r.v1.status.state_name = "cleaning"
            await self.clock.sleep(delay)

        self.r.cloud.sleep = begin
        with self.assertRaises(RoborockException):
            await self.r.ensure_camera()
        self.assertTrue(cam._started)
        self.clock.now += 30
        self.r.v1.status.state_name = None
        await self.r.close()
        self.assertEqual(self.local_camera_calls, [(0, C.START_CAMERA_PREVIEW)])
        self.assertEqual(self.mqtt, [])

    async def test_connect_fallback_coalescing_and_map_gaps(self):
        channel = self.channel
        channel._local_channel = None
        await channel._local_connect()
        self.lan.connect.assert_awaited_once()
        self.fail_local.update((C.GET_STATUS, "app_rc_move"))
        await asyncio.gather(self.r.status(), self.r.status())
        with self.assertRaises(RoborockException):
            await self.r._send("app_rc_move")
        self.assertEqual(self.r.cloud.retry_s, 0)
        self.fail_local.clear()
        await asyncio.gather(self.r.map("Test"), self.r.rooms(), self.r.status())
        await self.r.map()
        await asyncio.gather(channel.mqtt_rpc_channel.send_command(C.GET_DEVICE_SDP),
                             channel.mqtt_rpc_channel.send_command(C.GET_TURN_SERVER))
        self.assertEqual(self.peak, 1)
        self.assertEqual(self.mqtt[:4], [(0, C.GET_NETWORK_INFO), (1.5, C.GET_STATUS),
                                        (6.5, C.GET_MAP_V1), (16.5, C.GET_MAP_V1)])
        self.assertEqual([t for t, _ in self.mqtt[4:]], [21.5, 23])
        self.assertCountEqual([op for _, op in self.mqtt[4:]], [C.GET_DEVICE_SDP, C.GET_TURN_SERVER])

    async def test_no_camera_upload_failure_and_fresh_navigation(self):
        self.assertIsNone((await self.r.status())["position"])
        self.assertEqual(self.mqtt, [])
        self.link._call.side_effect = [OSError(), {}, {}]
        with self.assertRaises(OSError):
            await asyncio.gather(self.link._push_map(), self.viewer._refresh_map())
        self.assertNotIn("map", self.link._sent)
        self.assertEqual(self.viewer._map_png, b"map")
        self.clock.now = 1
        await self.link._push_map()
        self.assertEqual(self.link._sent["map"], 0)
        self.assertEqual((await self.r.status())["room"], "Test")
        self.clock.now = 59
        await self.link._push_map()
        self.assertEqual(self.link._call.await_count, 2)
        self.clock.now = 60
        await asyncio.gather(self.link._push_map(), self.viewer._refresh_map())
        self.assertEqual(self.mqtt, [(0, C.GET_MAP_V1), (60, C.GET_MAP_V1)])
        self.r._room_target = Mock(return_value=(1, 2))
        await self.r.go_to(room="Test")
        self.assertEqual(self.mqtt[-1], (70, C.GET_MAP_V1))
        self.responses[C.GET_MAP_V1] = self.timeout
        for call in (self.r.go_to(room="Test"), self.r.coverage(0, 0, 1, 1), self.r.clean_here()):
            with self.assertRaises(transport.CloudBusy):
                await call
        self.r._room_target.assert_called_once()
        self.assertEqual(self.link._sent["map"], 60)
        self.assertEqual(self.r.snapshot.captured, 70)

    async def test_shared_preview_cancellation_stall_and_responsive_lan(self):
        cam = self.camera()
        waiting, resume = asyncio.Event(), asyncio.Event()

        async def ice():
            waiting.set()
            await resume.wait()
            self.frame()
            return []

        self.responses[C.GET_DEVICE_ICE] = ice
        first = asyncio.create_task(self.r.ensure_camera())
        second = asyncio.create_task(self.r.ensure_camera())
        watch = asyncio.create_task(self.viewer._refresh_map())
        look = asyncio.create_task(self.r.look())
        await asyncio.wait_for(waiting.wait(), 2)
        self.assertFalse(cam.is_open)
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        self.assertFalse(second.done())
        with self.assertRaises(RuntimeError):
            await self.r.map()
        await asyncio.wait_for(asyncio.gather(self.link._push_status(), self.r.stop()), 0.5)
        self.assertTrue(any(op == "app_pause" for _, _, op in self.trace))
        self.assertNotIn(C.GET_MAP_V1, [op for _, op in self.mqtt])
        resume.set()
        _, _, photo = await asyncio.gather(second, watch, look)
        self.assertEqual(photo, b"still")
        self.assertEqual(self.mqtt, [(0, C.START_CAMERA_PREVIEW), (1.5, C.GET_TURN_SERVER),
                                     (3, C.SEND_SDP_TO_ROBOT), (4.5, C.GET_DEVICE_SDP),
                                     (6, C.GET_DEVICE_ICE), (11, C.GET_MAP_V1)])
        self.clock.now += 10
        await asyncio.gather(self.r.ensure_camera(), self.r.ensure_camera())
        self.assertEqual(sum(op == C.START_CAMERA_PREVIEW for _, op in self.mqtt), 2)
        self.assertEqual(cam.subscribers, 0)
        self.assertTrue(cam.is_open)

    async def test_wrapped_timeout_cooldown_restart_and_one_recovery(self):
        cam = self.camera()
        self.responses[C.GET_TURN_SERVER] = self.timeout
        with self.assertRaises(transport.CloudBusy):
            await self.r.open_remote(self.approved())
        self.assertFalse(cam.is_open)
        self.assertEqual(cam.subscribers, 0)
        self.assertEqual(self.r.cloud.retry_s, 75)
        self.clock.now += 7.2
        await self.link._push_status()
        self.assertEqual(self.link._call.call_args.args[-1]["status"]["cloud_retry_s"], 68)
        self.r.cloud = self.channel.scheduler = self.scheduler()
        cam._trait._rpc_channel = self.channel.mqtt_rpc_channel
        with self.assertRaises(transport.CloudBusy):
            await self.r.open_remote(self.approved())
        self.assertEqual(self.r.cloud.retry_s, 68)
        await self.link._push_map()
        await self.r._cleanup_preview()
        with self.assertRaises(RoborockException):
            await self.channel._get_networking_info(prefer_cache=False)
        self.assertEqual(len(self.mqtt), 2)
        self.clock.now = 76.5
        self.assertNotIn("cloud_retry_s", await self.r.status())
        self.camera_ready(cam)
        await asyncio.gather(self.r.ensure_camera(), self.r.ensure_camera())
        self.assertEqual(self.mqtt[2:4], [(76.5, C.STOP_CAMERA_PREVIEW), (78, C.START_CAMERA_PREVIEW)])
        self.assertTrue(cam.is_open)

    def camera_ready(self, cam):
        async def ice():
            self.frame()
            return []
        self.responses[C.GET_TURN_SERVER] = {"urls": ["turn:fixture"]}
        self.responses[C.GET_DEVICE_ICE] = ice

    async def test_late_ice_timeout_keeps_frames_and_quiets_maps(self):
        cam = self.camera()

        async def late():
            if not hasattr(self, "seen"):
                self.seen = True
                return [base64.b64encode(b'{"candidate":"1 1 udp 42 127.0.0.1 1234 typ host"}').decode()]
            asyncio.get_running_loop().call_soon(self.frame)
            await self.timeout()

        self.responses[C.GET_DEVICE_ICE] = late
        await asyncio.wait_for(self.r.ensure_camera(), 2)
        await self.r.ensure_camera()
        await self.link._push_map()
        self.assertTrue(cam.is_open)
        self.assertEqual(self.r.cloud.retry_s, 75)
        self.assertEqual(self.mqtt[-2:], [(6, C.GET_DEVICE_ICE), (7.5, C.GET_DEVICE_ICE)])
        await self.r.close()
        self.assertEqual(len(self.mqtt), 6)
        self.assertFalse(cam.is_open)

    async def test_job_and_failed_status_prevent_cycles_and_shutdown_stop(self):
        cam = self.camera()
        self.camera_ready(cam)
        await self.r.ensure_camera()
        self.clock.now += 200
        self.r.v1.status.state_name = "cleaning"
        for call in (self.r.ensure_camera(), self.r.close_camera(), self.r.close_camera(idle=True)):
            with self.assertRaises(RuntimeError):
                await call
        self.r.v1.status.state_name = "charging"
        self.r.v1.status.refresh = AsyncMock(side_effect=TimeoutError)
        for call in (self.r.ensure_camera(), self.r.close_camera()):
            with self.assertRaises(TimeoutError):
                await call
        self.assertTrue(cam.is_open)
        self.assertTrue(self.r.job_running())
        await self.r.close()
        self.assertFalse(cam.is_open)
        self.assertNotIn(C.STOP_CAMERA_PREVIEW, [op for _, op in self.mqtt])

    async def test_job_begins_while_waiting_for_cloud_gap(self):
        self.camera()
        await self.r.map()

        async def begin(delay):
            await self.r.dock()
            await self.clock.sleep(delay)

        self.r.cloud.sleep = begin
        with self.assertRaises(RoborockException):
            await self.r.ensure_camera()
        self.assertEqual(self.mqtt, [(0, C.GET_MAP_V1)])

    async def test_local_driving_invalidates_a_pending_target(self):
        waiting, resume = asyncio.Event(), asyncio.Event()

        async def slow_map():
            waiting.set()
            await resume.wait()

        self.responses[C.GET_MAP_V1] = slow_map
        self.r._room_target = Mock(return_value=(1, 2))
        target = asyncio.create_task(self.r.go_to(room="Test"))
        await asyncio.wait_for(waiting.wait(), 1)
        with patch.object(self.r, "_manual_wait", AsyncMock()):
            await asyncio.wait_for(self.r.move(0.1), 1)
        await asyncio.wait_for(self.r.stop(), 1)
        resume.set()
        with self.assertRaisesRegex(RuntimeError, "Robot changed"):
            await target
        # Status reads after the manual-mode warm-up are not motion; only the order of the rest matters here.
        self.assertEqual([op for _, mode, op in self.trace if mode == "local" and op != C.GET_STATUS],
                         ["app_rc_start", "app_rc_move", "app_rc_end", C.GET_ROOM_MAPPING])

    async def test_stall_resolves_during_gap(self):
        cam = self.camera()
        self.camera_ready(cam)
        await self.r.ensure_camera()
        self.clock.now += 10
        await self.r.map()

        async def recover(delay):
            await self.clock.sleep(delay)
            self.frame()

        self.r.cloud.sleep = recover
        await self.r.ensure_camera()
        self.assertTrue(cam.is_open)
        self.assertEqual(self.mqtt[-1][1], C.GET_MAP_V1)

    async def test_failed_final_lan_check_cannot_fall_back_inside_scheduler(self):
        self.camera()
        self.r.dev = self.channel
        await self.r.map()

        async def fail(delay):
            await self.clock.sleep(delay)
            self.fail_local.add(C.GET_STATUS)

        self.r.cloud.sleep = fail
        with self.assertRaises(RoborockException):
            await asyncio.wait_for(self.r.ensure_camera(), 1)
        self.assertTrue(self.r.job_running())
        self.assertEqual(self.mqtt, [(0, C.GET_MAP_V1)])
        self.assertEqual(self.r.cloud.retry_s, 0)

    async def test_setup_failure_during_job_defers_cleanup(self):
        cam = self.camera()

        async def fail():
            self.r.v1.status.state_name = "cleaning"
            raise RoborockException("failure")

        self.responses[C.GET_DEVICE_SDP] = fail
        with self.assertRaises(RoborockException):
            await self.r.ensure_camera()
        self.assertIsNone(cam._pc)
        self.assertTrue(cam._started)
        self.assertNotIn(C.STOP_CAMERA_PREVIEW, [op for _, op in self.mqtt])
        self.r.v1.status.state_name = "idle"
        await self.r.close_camera(idle=True)
        self.assertEqual(self.mqtt[-1][1], C.STOP_CAMERA_PREVIEW)
        self.assertFalse(cam._started)

    async def test_raw_timeout_and_waiters_do_not_retry(self):
        async def fail():
            raise TimeoutError()

        self.responses[C.GET_DEVICE_SDP] = fail
        rpc = self.channel.mqtt_rpc_channel
        errors = await asyncio.gather(rpc.send_command(C.GET_DEVICE_SDP),
                                      rpc.send_command(C.GET_TURN_SERVER), return_exceptions=True)
        self.assertTrue(all(isinstance(e, transport.CloudBusy) for e in errors))
        self.assertEqual(self.r.cloud.retry_s, 75)
        self.assertEqual(self.mqtt, [(0, C.GET_DEVICE_SDP)])

    async def test_map_timeout_leaves_local_stream_and_status_running(self):
        cam = self.camera()
        self.camera_ready(cam)
        await self.r.ensure_camera()
        self.responses[C.GET_MAP_V1] = self.timeout
        with self.assertRaises(transport.CloudBusy):
            await self.link._push_map()
        self.clock.now += 5
        self.frame()
        self.link._push()
        await asyncio.gather(*self.link._work.values())
        self.assertTrue(cam.is_open)
        self.assertEqual(self.link._sent["status"], 16)
        self.assertEqual(self.mqtt[-1], (11, C.GET_MAP_V1))
        self.link._call.assert_awaited_once()
        self.assertNotIn("camera_jpeg_b64", self.link._call.call_args.args[-1])

    async def test_revocation_at_paced_start_blocks_dispatch(self):
        cam = self.camera()
        await self.r.map()
        attempt = self.approved()

        async def revoke(delay):
            await self.clock.sleep(delay)
            attempt.stop()

        self.r.cloud.sleep = revoke
        with self.assertRaises(RuntimeError):
            await self.r.open_remote(attempt)
        self.assertEqual(self.mqtt, [(0, C.GET_MAP_V1)])
        self.assertFalse(cam._started)

    async def test_lease_denied_at_last_local_dispatch(self):
        cam = self.v1_camera()
        attempt = self.approved()
        self.link._call.side_effect = [dict(phase="answered", lease_ms=8000), dict(phase="off")]
        with self.assertRaises(RuntimeError):
            await self.r.open_remote(attempt)
        self.assertFalse(cam._started)
        self.assertEqual(self.local_camera_calls, [])
        self.assertEqual(self.mqtt, [])

    async def test_manager_paces_discovery_before_traits_are_ready(self):
        from roborock.devices.cache import CacheData

        product = NS(category=transport.RoborockCategory.VACUUM, product_nickname=None,
                     supported_schema_ids=set(), summary_info=Mock())
        device = NS(duid="fixture", name="fixture", pv="1.0", local_key="fixture", summary_info=Mock())
        home = NS(device_products={"fixture": (device, product)}, rooms_name_map={}, received_devices=[])
        cache = NS(get=AsyncMock(return_value=CacheData(home_data=home)), set=AsyncMock())
        params = NS(user_data=NS(rriot=None, region=None))
        self.responses[C.APP_GET_INIT_STATUS] = [{"local_info": {"location": "fixture"}, "feature_info": [], "new_feature_info": 8}]
        self.responses[C.GET_STATUS] = [{"state": 8}]
        self.fail_local.update((C.GET_STATUS, C.APP_GET_INIT_STATUS))
        self.lan.subscribe.return_value = Mock()
        mqtt = NS(subscribe=AsyncMock(return_value=Mock()), health_manager=None, is_connected=True)
        for name, value in {
            "create_web_api_wrapper": Mock(),
            "create_security_data": NS(endpoint="fixture"),
            "create_mqtt_params": NS(),
            "create_lazy_mqtt_session": NS(close=AsyncMock()),
            "create_local_session": lambda _: self.lan,
            "MqttChannel": mqtt,
        }.items():
            self.enterContext(patch.object(transport, name, return_value=value))
        manager = await transport.device_manager(params, cache, self.r.cloud)
        try:
            dev, = await manager.discover_devices()
            self.assertTrue(dev.is_local_connected)
            self.assertIsNotNone(dev.v1_properties.camera)
            self.camera()
            await dev.v1_properties.camera.rpc_channel.send_command(C.GET_DEVICE_ICE)
            self.assertEqual(self.mqtt, [(0, C.GET_NETWORK_INFO), (1.5, C.APP_GET_INIT_STATUS),
                                         (3, C.GET_STATUS), (4.5, C.GET_DEVICE_ICE)])
        finally:
            await manager.close()

    async def test_held_map_does_not_delay_status_or_lease(self):
        attempt = self.approved()
        uploading = asyncio.Event()
        status = asyncio.Event()

        async def request(method, path, body):
            if "map_png_b64" in body:
                uploading.set()
                await asyncio.Event().wait()
            elif "status" in body:
                status.set()
            elif path == "/v2/helper/lease":
                return {"phase": "live", "lease_ms": 8000}
            return {}

        self.link._call = request
        try:
            self.link._push()
            await asyncio.wait_for(asyncio.gather(status.wait(), uploading.wait(), attempt.validate()), 1)
            self.assertEqual(attempt.phase, "live")
            self.assertNotIn("map", self.link._sent)
        finally:
            await self.link.close()
        self.assertFalse(self.link._work)

    async def test_manual_mode_ends_before_fresh_target_lookup(self):
        self.r._rc_active = True
        with patch.object(robot, "asyncio", wraps=asyncio) as loop:
            loop.sleep = AsyncMock()
            await self.r.clean_here()
        self.assertEqual([op for _, _, op in self.trace],
                         ["app_rc_end", C.GET_MAP_V1, C.GET_ROOM_MAPPING, C.GET_STATUS, "app_zoned_clean"])

    async def test_paused_job_teardown_and_cloud_busy_fail_closed_over_channel(self):
        self.r.v1.status.state_name = "paused"
        orig_wire = self.wire

        async def wire_with_stop(strategy, request, logger):
            res = await orig_wire(strategy, request, logger)
            if request.method == "app_stop":
                self.r.v1.status.state_name = "idle"
            return res

        with patch.object(RpcChannel, "_send_rpc", side_effect=wire_with_stop):
            await self.r.clean_zone(0, 0, 1000, 1000)
        self.assertEqual([op for _, _, op in self.trace],
                         [C.GET_STATUS, "app_stop", C.GET_STATUS, "app_zoned_clean"])

        # CloudBusy on MQTT app_stop fails closed with zero app_zoned_clean
        self.trace.clear()
        self.lan.is_connected = False
        self.r.v1.status.state_name = "paused"
        self.responses["app_stop"] = self.timeout
        with self.assertRaises(transport.CloudBusy):
            await self.r.clean_zone(0, 0, 1000, 1000)
        self.assertNotIn("app_zoned_clean", [op for _, _, op in self.trace])
        self.assertGreater(self.r.cloud.retry_s, 0)

    async def test_busy_robot_without_preview_still_gets_a_map(self):
        self.camera()
        self.r.v1.status.state_name = "cleaning"
        await asyncio.gather(self.link._push_map(), self.viewer._refresh_map())
        self.assertEqual(self.mqtt, [(0, C.GET_MAP_V1)])
        self.assertEqual(self.viewer._map_png, b"map")
        self.assertEqual(self.link._sent["map"], 0)

    async def test_local_jpeg_is_never_published(self):
        from PIL import Image

        cam = self.camera()
        cam._pc = Peer()
        frames = asyncio.Queue()
        cam._reader = asyncio.create_task(cam._read(NS(recv=frames.get)))
        self.assertIsNone(cam.latest_jpeg())
        await frames.put(NS(to_image=lambda: Image.new("RGB", (2, 2))))
        await asyncio.wait_for(cam._got_frame.wait(), 1)
        self.assertTrue(cam.latest_jpeg().startswith(b"\xff\xd8"))
        self.link._push()
        await asyncio.gather(*self.link._work.values())
        for call in self.link._call.await_args_list:
            self.assertNotIn("camera_jpeg_b64", call.args[-1])
        await cam.close_local()
        self.assertIsNone(cam.latest_jpeg())
