"""Control layer for a Roborock V1 vacuum: status, map, rooms, go-to, manual driving, cleaning and camera frames.

Uses python-roborock for the robot and aiortc for the camera's WebRTC stream.
Credentials are read from the private files in config.HOME, never from arguments.
"""

from __future__ import annotations

import asyncio
from asyncio import FIRST_COMPLETED
import fractions
import hashlib
import io
import json
import logging
import math
import secrets
import time
from collections import Counter, deque
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Any

from roborock.data.containers import UserData
from roborock.data.v1.v1_clean_modes import CleanRoutes, VacuumModes, WaterModes
from roborock.devices.device_manager import UserParams
from roborock.devices.file_cache import FileCache
from roborock.roborock_typing import RoborockCommand as C

from . import config, mapviz, projection, spot
from .config import AUTH_FILE, CACHE_FILE, CAMERA_FILE, NAMES_FILE, RUN_DIR
from .frames import AUTHORITY_S, FRESH_S, History, Permission
from .transport import AgentChannel, CloudBusy, Scheduler, device_manager

LOG = logging.getLogger("roborock_agent")

MAX_SPEED = 0.3  # m/s, the limit the Roborock app uses
MAX_TURN_DEG_S = 90.0
MAX_MOVE_MS = 3000
CAMERA_IDLE_S = 120
CAMERA_STALL_S = 8
CAMERA_RETRY_S = 15
MAP_INTERVAL_S = 60
JOB_CHECK_S = 10
JOB_COMMANDS = {"app_goto_target", "app_zoned_clean", "app_segment_clean", "app_spot", "app_charge", "app_start"}
JOB_GRACE_S = 30  # allow time for a new job to appear in status
_CLOCK_START = time.monotonic()
DONE_STATES = {"idle", "charging", "charging_complete", "paused", "error", "charging_problem", "device_offline", "locked"}
CLEAN_JOB_STATES = {"idle", "charging", "charging_complete"}
JOB_TEARDOWN_TIMEOUT_S = 10.0
JOB_TEARDOWN_POLL_S = 0.5
APPROACH_HOP_TIMEOUT_S = 120.0
APPROACH_POLL_S = 1.0
APPROACH_START_GRACE_S = 5.0
SPOT_SCAN_SETTLE_S = 0.4
SPOT_SCAN_TURN_DEG_S = 45.0
SPOT_SCAN_FAST_TURN_DEG_S = 60.0
SPOT_SCAN_FRAME_TIMEOUT_S = 2.0  # wait for a video frame that arrived after each pivot settled
SPOT_SCAN_HEADING_TOLERANCE_DEG = 25.0
# Qrevo Edge 3 Pro firmware answers ["ok"] to app_rc_move but ignores motion for ~4.5-5 s after
# app_rc_start, even after status already reads manual_mode (~2.3 s). Cold starts wait for both.
RC_WARMUP_S = 5.0
RC_READY_POLL_S = 0.5
RC_READY_TIMEOUT_S = 8.0
RC_READY_STATES = {"manual_mode", "remote_control_active"}
# After app_rc_end the firmware takes a moment to report idle again; a map read before then is not stationary.
RC_EXIT_POLL_S = 0.5
RC_EXIT_TIMEOUT_S = 5.0
# project-box --from may re-check an older inspection when the robot stayed put.
INSPECTION_TTL_S = 120.0
MAP_FRESH_S = 15.0
STATIONARY_POS_DRIFT_MM = 50.0
STATIONARY_HEADING_DRIFT_DEG = 5.0
MAX_INSPECTIONS = 8
MAX_PHOTO_BYTES = 20 * 1024 * 1024


def _read_pattern() -> str:
    text = CAMERA_FILE.read_text().strip()
    return text.split("=", 1)[1].strip()


def _mqtt_client_id() -> str:
    import hashlib
    rriot = json.loads(AUTH_FILE.read_text())["user_data"]["rriot"]
    return hashlib.md5(f"{rriot['u']}:{rriot['k']}".encode()).hexdigest()[2:10]


def _trim_offer(sdp: str) -> str:
    def keep(line: str) -> bool:
        if not line.startswith("a=candidate"):
            return True
        ip = line.split()[4]
        return ":" not in ip and not ip.startswith("100.")
    return "\r\n".join(line for line in sdp.split("\r\n") if keep(line))


def _observe(task: asyncio.Task) -> None:
    # All waiters may have disconnected by the time a shared task fails.
    if not task.cancelled():
        task.exception()


class Camera:
    """One WebRTC viewing session that keeps the newest video frame."""

    def __init__(self, trait: Any, channel: AgentChannel | None = None) -> None:
        self._trait = self._mqtt_trait = trait
        self._channel = channel
        self._local_trait = channel.local_camera() if channel else None
        self._retry_at = 0.0
        self._pc = None
        self._latest = None
        self._reader: asyncio.Task | None = None
        self._got_frame = asyncio.Event()
        self._started = False
        self.can_stop = None
        self.starting_for = None
        self.last_used = 0.0
        self.history = History()
        self.frame_no = 0
        self.last_frame_at = 0.0
        self._frame_arrived = asyncio.Event()
        self._jpeg_cache: tuple[int, bytes] | None = None
        self._subscribers: set[asyncio.Queue] = set()
        self._remote_queues: set[asyncio.Queue] = set()

    @property
    def local(self) -> bool:
        return self._trait is self._local_trait

    def select_transport(self) -> None:
        # Only choose for a new session. An acknowledged preview owns its
        # transport until stop succeeds, including deferred cleanup.
        connected = self._channel and self._channel.is_local_connected
        self._trait = self._local_trait if connected else self._mqtt_trait

    def subscribe(self, *, remote=False) -> asyncio.Queue:
        """The newest frame only. Explicit camera-off replaces it with None."""
        q: asyncio.Queue = asyncio.Queue(maxsize=1)
        self._subscribers.add(q)
        if remote:
            self._remote_queues.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subscribers.discard(q)
        self._remote_queues.discard(q)

    def disconnect_viewers(self) -> None:
        for q in self._subscribers:
            if q.full():
                q.get_nowait()
            q.put_nowait(None)
        self._subscribers.clear()
        self._remote_queues.clear()

    @property
    def local_subscribers(self) -> int:
        return len(self._subscribers) - len(self._remote_queues)

    @property
    def subscribers(self) -> int:
        return len(self._subscribers)

    @property
    def is_open(self) -> bool:
        return self._pc is not None and self._got_frame.is_set()

    async def open(self) -> None:
        from aiortc import (
            RTCConfiguration,
            RTCIceServer,
            RTCPeerConnection,
            RTCSessionDescription,
        )
        from aiortc.sdp import candidate_from_sdp

        await self._trait.start_preview(client_id=_mqtt_client_id(), password=_read_pattern())
        self._started = True
        try:
            # Cancellation cannot recall an in-flight start. Keep its acknowledgement
            # for cleanup, but do not start signaling for a revoked request.
            if self.starting_for:
                self.starting_for.check()
            from aiortc.mediastreams import AudioStreamTrack
            from roborock.protocols.camera_signaling import decode_ice_candidates

            servers = []
            if not self.local:
                turn = await self._trait.get_turn_server()
                servers = [RTCIceServer(urls="stun:stun.l.google.com:19302"),
                           RTCIceServer(urls=turn.urls, username=turn.username, credential=turn.credential)]
            pc = RTCPeerConnection(RTCConfiguration(iceServers=servers))
            self._pc = pc
            # The robot expects audio first, then video, both send-and-receive, like the Roborock app.
            pc.addTrack(AudioStreamTrack())
            pc.addTransceiver("video", direction="sendrecv")

            @pc.on("track")
            def on_track(track):  # noqa: ANN001
                if self._pc is pc and track.kind == "video":
                    self._reader = asyncio.create_task(self._read(track))

            await pc.setLocalDescription(await pc.createOffer())
            # The robot silently ignores large offers, so send only IPv4 candidates (no IPv6 or VPN addresses).
            await self._trait.send_sdp_offer(_trim_offer(pc.localDescription.sdp))
            answer = None
            for _ in range(10):
                answer = await self._trait.get_sdp_answer()
                if answer is not None:
                    break
            if answer is None:
                raise RuntimeError("The robot never answered the video request.")
            await pc.setRemoteDescription(RTCSessionDescription(sdp=answer.sdp, type=answer.type))
            channel = self._trait.rpc_channel
            seen: set[str] = set()
            for _ in range(10):
                if self._got_frame.is_set():
                    break
                try:
                    raw = await channel.send_command(C.GET_DEVICE_ICE)
                except CloudBusy:
                    if not seen and not self._got_frame.is_set():
                        raise
                    # A late ICE timeout quiets MQTT, but media may already be on its way.
                    break
                except Exception:
                    if self._got_frame.is_set():
                        break
                    raise
                body = raw[0] if isinstance(raw, list) and raw and isinstance(raw[0], dict) else raw
                cands = [] if isinstance(body, dict) and body.get("dev_ice") == "retry" else decode_ice_candidates(raw)
                for cand in cands:
                    sdp = cand.to_sdp()
                    if sdp in seen:
                        continue
                    seen.add(sdp)
                    ice = candidate_from_sdp(sdp.removeprefix("candidate:"))
                    ice.sdpMid = cand.sdp_mid if cand.sdp_mid is not None else "0"
                    ice.sdpMLineIndex = cand.sdp_mline_index if cand.sdp_mline_index is not None else 0
                    await pc.addIceCandidate(ice)
                if self._got_frame.is_set():
                    break
            await asyncio.wait_for(self._got_frame.wait(), timeout=12)
            self.last_used = time.monotonic()
        except BaseException:
            await self.close_local()
            raise

    async def _read(self, track) -> None:  # noqa: ANN001
        try:
            while True:
                self._latest = frame = await track.recv()
                # Re-stamp by arrival on one shared 90 kHz clock, so every live-video viewer can send it unchanged.
                frame.pts = int((time.monotonic() - _CLOCK_START) * 90_000)
                frame.time_base = fractions.Fraction(1, 90_000)
                self.frame_no += 1
                self.last_frame_at = time.monotonic()
                self._got_frame.set()
                arrived, self._frame_arrived = self._frame_arrived, asyncio.Event()
                arrived.set()
                for q in self._subscribers:
                    if q.full():
                        q.get_nowait()
                    q.put_nowait(frame)
                self.history.tap(frame, self.frame_no, self.last_frame_at)
        except Exception:  # the track ends when the session closes
            LOG.info("camera stream ended")
            return

    async def jpeg(self, max_width: int = 1280) -> bytes:
        self.last_used = time.monotonic()
        await asyncio.sleep(0.3)  # let a fresh frame arrive after any movement
        img = self._latest.to_image()
        if img.width > max_width:
            img = img.resize((max_width, round(img.height * max_width / img.width)))
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=80)
        return buf.getvalue()

    def latest_jpeg(self) -> bytes | None:
        """The newest frame as JPEG, encoded once per frame, for the live viewer. None until a frame arrives."""
        if self._latest is None:
            return None
        if self._jpeg_cache and self._jpeg_cache[0] == self.frame_no:
            return self._jpeg_cache[1]
        buf = io.BytesIO()
        self._latest.to_image().convert("RGB").save(buf, format="JPEG", quality=70)
        self._jpeg_cache = (self.frame_no, buf.getvalue())
        return self._jpeg_cache[1]

    async def wait_next_frame(self, after_frame_no: int, timeout_s: float = 2.0) -> bool:
        """Wait until a frame newer than after_frame_no has arrived. False on timeout or a closed session.

        Never raises for a quiet stream: callers decide what a missing fresh frame means.
        """
        slice_s = 0.05
        deadline = time.monotonic() + max(0.0, timeout_s)
        # Bounded by slice count as well as the clock, so a stalled clock cannot spin forever.
        for _ in range(max(1, math.ceil(max(0.0, timeout_s) / slice_s))):
            if self.frame_no > after_frame_no:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self.is_open:
                return False
            try:
                # Short slices also notice frame counters advanced without the event.
                await asyncio.wait_for(self._frame_arrived.wait(), min(remaining, slice_s))
            except TimeoutError:  # asyncio.TimeoutError is TimeoutError on 3.11+
                pass
        return self.frame_no > after_frame_no

    def native_image(self):  # noqa: ANN201
        """Thread-safe native-resolution RGB PIL.Image copy of the newest camera frame."""
        frame = self._latest
        if frame is None:
            raise RuntimeError("No camera frame available.")
        self.last_used = time.monotonic()
        if hasattr(frame, "planes") and hasattr(frame, "format"):
            from av import VideoFrame

            if isinstance(frame, VideoFrame):
                if frame.width > 4096 or frame.height > 4096 or frame.width * frame.height > 4096 * 2160:
                    raise ValueError("Unsupported video size.")
                private = VideoFrame(frame.width, frame.height, frame.format.name)
                for src, dst in zip(frame.planes, private.planes, strict=True):
                    if src.line_size == dst.line_size:
                        dst.update(src)
                    else:
                        a, b = memoryview(src), memoryview(dst)
                        n = min(src.line_size, dst.line_size)
                        for y in range(src.height):
                            i, j = y * src.line_size, y * dst.line_size
                            b[j:j + n] = a[i:i + n]
                return private.to_image().convert("RGB")
        return frame.to_image().convert("RGB")

    async def close_local(self) -> None:
        self.history.end()
        if self._reader:
            self._reader.cancel()
            await asyncio.gather(self._reader, return_exceptions=True)
            self._reader = None
        pc, self._pc = self._pc, None
        self._got_frame.clear()
        self._latest = self._jpeg_cache = None
        if pc:
            await pc.close()

    async def stop_preview(self, *, when=None) -> None:
        self.can_stop = when
        try:
            await self._trait.stop_preview()
            self._started = False
        except Exception:
            if self.local and (when is None or when()):
                self._retry_at = time.monotonic() + CAMERA_RETRY_S
            raise
        finally:
            self.can_stop = None


@dataclass
class Snapshot:
    data: Any
    rooms: dict[int, dict[str, Any]]
    captured: float
    generation: int
    png: bytes | None = None
    stationary: bool = False


@dataclass(frozen=True)
class HeadingRecord:
    heading_index: int
    heading_deg: float
    image_size: tuple[int, int]


@dataclass(frozen=True)
class SpotInspection:
    inspection_id: str
    kind: str
    captured_at: float
    generation: int
    control_generation: int
    position_epoch: int
    pose_x_mm: float
    pose_y_mm: float
    base_heading_deg: float
    headings: tuple[HeadingRecord, ...]


class MoveInterrupted(RuntimeError):
    """The helper withdrew a manual request, possibly after sending it."""


class Robot:
    def __init__(self) -> None:
        self._mgr = None
        self.dev = None
        self.v1 = None
        self.camera: Camera | None = None
        self._rc_active = False
        self._end_failed = False
        self._seq = 0
        self._lock = asyncio.Lock()
        self._control_generation = 0
        self._steering = self._needs_stop = self._scanning = False
        self._observations = self._observation_epoch = self._read_number = 0
        self._position_epoch = 0
        self._last_control_at = float("-inf")
        self._interrupt = asyncio.Event()
        self._idle_task: asyncio.Task | None = None
        self._camera_lock = asyncio.Lock()
        self.camera_generation = 0
        self.remote_generation = secrets.token_hex(32)
        self.remote = None
        self._remote_owner = None
        self._off_pending = 0
        self._offer_history_known = True
        try:
            offers = config.read_camera_off(RUN_DIR)
        except (OSError, UnicodeError):
            LOG.error("Cannot read camera-off state. Use look or watch to resume locally.")
            self._offer_history_known = False
            offers = []
        self.camera_suppressed = offers is not None
        self._offers = deque(offers or (), maxlen=512)
        self._startup: asyncio.Task | None = None
        self._job_checked = float("-inf")
        self._idle = False
        self._job_until = 0.0
        self._generation = 0
        self._closing = False
        self.cloud = Scheduler(RUN_DIR / "retry", self._eligible)
        self.snapshot: Snapshot | None = None
        self._map_task: asyncio.Task | None = None
        self._watch_task: asyncio.Task | None = None
        self._map_retry = 0.0
        self._spot_store = spot.SpotStore()
        self._inspections: dict[str, SpotInspection] = {}
        self._inspection_order: deque[str] = deque()

    async def start(self) -> None:
        auth = json.loads(AUTH_FILE.read_text())
        params = UserParams(username=auth["email"], user_data=UserData.from_dict(auth["user_data"]))
        self._mgr = await device_manager(params, FileCache(CACHE_FILE), self.cloud)
        devices = await self._mgr.discover_devices()
        if not devices:
            raise RuntimeError("No Roborock V1 vacuum found on this account.")
        self.dev = devices[0]
        # A connected socket can precede feature discovery (including the camera).
        ready = asyncio.Event()
        remove = self.dev.add_ready_callback(lambda _: ready.set())
        try:
            await asyncio.wait_for(ready.wait(), timeout=45 + self.cloud.retry_s)
        finally:
            remove()
        self.v1 = self.dev.v1_properties
        if self.v1.camera is not None:
            self.camera = Camera(self.v1.camera, self.dev._channel)
        self._idle_task = asyncio.create_task(self._close_idle_camera())

    async def close(self) -> None:
        self._closing = True
        self._revoke_remote()
        self.end_observation()
        self._spot_store.clear()
        self._inspections.clear()
        self._inspection_order.clear()
        self._interrupt_moves()
        tasks = [t for t in (self._idle_task, self._startup, self._watch_task, self._map_task) if t]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        try:
            # Never hold the camera lock while waiting for a control reply.
            # Local teardown can run immediately, but stopping the robot's
            # preview needs a fresh job check after manual mode ends.
            try:
                async with self._camera_lock:
                    if self.camera:
                        await self.camera.close_local()
            finally:
                async with self._lock:
                    if self._rc_active and not self._end_failed:
                        await self._control_write("app_rc_end")
            async with self._camera_lock:
                if self.camera:
                    await self._cleanup_preview()
        finally:
            await self.cloud.close()
            if self._mgr:
                await self._mgr.close()

    def job_running(self) -> bool:
        """Unknown state is unsafe. A busy reading never expires into permission."""
        return (not self._idle or self._rc_active or time.monotonic() < self._job_until
                or self.v1.status.state_name not in DONE_STATES)

    async def _eligible(self, op: str) -> bool:
        # Checked at dispatch, even after a queue or spacing delay.
        if op == C.GET_DEVICE_ICE and (self.camera is None or self.camera.is_open):
            return False
        signaling = op in (C.SEND_SDP_TO_ROBOT, C.GET_DEVICE_SDP, C.GET_DEVICE_ICE)
        if op in (C.START_CAMERA_PREVIEW, C.STOP_CAMERA_PREVIEW) or (signaling and self.camera and self.camera.local):
            if self.job_running():
                return False
            if self.dev and self.dev.is_local_connected and time.monotonic() - self._job_checked >= 1:
                await self._refresh_job_state()
                if op == C.GET_DEVICE_ICE and self.camera.is_open:
                    return False  # a frame arrived during the status read
            if self.job_running() or time.monotonic() - self._job_checked >= JOB_CHECK_S:
                return False
            if op == C.STOP_CAMERA_PREVIEW and self.camera.can_stop and not self.camera.can_stop():
                return False
        # Both paced transports pass through here immediately before dispatch.
        remote = self.camera and self.camera.starting_for
        if remote and (op in (C.START_CAMERA_PREVIEW, C.GET_TURN_SERVER) or signaling):
            remote.check()
            if op == C.START_CAMERA_PREVIEW:
                await remote.validate()
            if not self._stationary():
                return False
        if op in (C.GET_MAP_V1, C.GET_ROOM_MAPPING):
            return not self._starting()
        return True

    async def _refresh_job_state(self) -> None:
        generation = self._generation
        try:
            await self.v1.status.refresh()
        except BaseException:
            self._idle = False
            self._invalidate_position()
            raise
        if generation == self._generation:
            self._job_checked = time.monotonic()
            self._idle = self.v1.status.state_name in DONE_STATES
            if not self._stationary():
                self._invalidate_position()
            if self.camera and self.camera.history.session and self._unsafe_steering_state():
                # A poll can discover a job started outside this helper.
                self.camera.history.permission = None
                self._last_control_at = self._job_checked

    def _stationary(self) -> bool:
        return (not self.job_running() and time.monotonic() - self._job_checked < JOB_CHECK_S
                and self.v1.status.state_name in {"idle", "paused", "charging", "charging_complete"}
                and not self._interrupt.is_set())

    def _invalidate_position(self):
        self._position_epoch += 1
        if self.snapshot:
            self.snapshot.stationary = False

    async def _guard(self) -> None:
        self.cloud.check()
        if time.monotonic() < self.camera._retry_at:
            raise RuntimeError("Camera temporarily unavailable.")
        with self.cloud.local_only() if self.camera.local else nullcontext():
            await self._refresh_job_state()
        if self.job_running():
            raise RuntimeError("The camera stays unchanged during a job or when robot state is unknown.")

    async def _cleanup_preview(self) -> None:
        if self.camera._started:
            try:
                await self._guard()
                await self.camera.stop_preview()
            except Exception:
                LOG.info("preview cleanup deferred")

    async def _close_idle_camera(self) -> None:
        while True:
            await asyncio.sleep(2)
            cam = self.camera
            if not cam or self._starting() or self.cloud.retry_s:
                continue
            try:
                if not self.camera_suppressed and cam.local_subscribers and self.camera_stalled():
                    await self.ensure_camera()
                elif not cam.subscribers and cam._started and (
                    not cam.is_open or time.monotonic() - cam.last_used > CAMERA_IDLE_S
                ):
                    await self.close_camera(idle=True)
            except Exception:
                LOG.info("camera change deferred")

    async def _send(self, command: str, params: Any = None) -> Any:
        self._generation += 1
        if command in JOB_COMMANDS or command == "app_rc_start":
            self._idle = False
        if command in JOB_COMMANDS:
            self._job_until = time.monotonic() + JOB_GRACE_S
        try:
            return await self.v1.command.send(command, params)
        finally:
            self._last_control_at = time.monotonic()

    # ---- rooms and names -------------------------------------------------
    def _aliases(self) -> dict[str, int]:
        if not NAMES_FILE.exists():
            return {}
        data = json.loads(NAMES_FILE.read_text())
        return {k.strip().lower(): int(v) for k, v in data.get("aliases", {}).items()}

    async def rooms(self) -> dict[int, dict[str, Any]]:
        return (await self._fresh_map()).rooms

    def _rooms(self, md) -> dict[int, dict[str, Any]]:
        app_names = {seg: r.name for seg, r in self.v1.rooms.room_map.items()}
        aliases: dict[int, list[str]] = {}
        for name, seg in self._aliases().items():
            aliases.setdefault(seg, []).append(name)
        out: dict[int, dict[str, Any]] = {}
        for seg in sorted(set(app_names) | set((md.rooms or {}).keys())):
            out[seg] = {"app_name": app_names.get(seg) or f"Unnamed area {seg}", "aliases": aliases.get(seg, [])}
        return out

    def resolve_room(self, name: str, rooms: dict[int, dict[str, Any]]) -> int:
        key = name.strip().lower()
        for seg, r in rooms.items():
            if key in r["aliases"]:
                return seg
        for seg, r in rooms.items():
            if r["app_name"].lower() == key:
                return seg
        for seg, r in rooms.items():  # loose match, e.g. "kitchen" in "Kitchen"
            if key in r["app_name"].lower() or any(key in a for a in r["aliases"]):
                return seg
        options = ", ".join(f"{r['app_name']}" + (f" ({'/'.join(r['aliases'])})" if r["aliases"] else "") for r in rooms.values())
        raise ValueError(f"No room called '{name}'. Rooms: {options}")

    # ---- map -------------------------------------------------------------
    async def _read_map(self) -> Snapshot:
        generation = self._generation
        stationary = self._stationary()
        self._invalidate_position()
        epoch = self._position_epoch
        await self.v1.map_content.refresh()
        md = self.v1.map_content.map_data
        if md is None:
            raise RuntimeError("No current map available.")
        captured = time.monotonic()
        await self.v1.rooms.refresh()
        self.snapshot = Snapshot(md, self._rooms(md), captured, generation,
                                 stationary=stationary and epoch == self._position_epoch and self._stationary())
        return self.snapshot

    async def _fresh_map(self) -> Snapshot:
        """Explicit requests join a live read, never a completed one."""
        self.cloud.check()
        if self._starting():
            raise RuntimeError("Map unavailable during camera setup.")
        if not self._map_task or self._map_task.done():
            self._map_task = asyncio.create_task(self._read_map())
            self._map_task.add_done_callback(_observe)
        return await asyncio.shield(self._map_task)

    def _check_target(self, snapshot: Snapshot) -> None:
        if snapshot.generation != self._generation or time.monotonic() - snapshot.captured > 15:
            raise RuntimeError("Robot changed or map too old. Request a new map.")

    async def watch_map(self) -> Snapshot | None:
        if not self._watch_task or self._watch_task.done():
            self._watch_task = asyncio.create_task(self._watch_map())
            self._watch_task.add_done_callback(_observe)
        return await asyncio.shield(self._watch_task)

    async def _watch_map(self) -> Snapshot | None:
        now = time.monotonic()
        if not self.snapshot or now - self.snapshot.captured >= MAP_INTERVAL_S:
            if self.cloud.retry_s or now < self._map_retry:
                return None
            if self._starting():
                try:
                    await asyncio.shield(self._startup)
                except Exception:
                    LOG.info("camera unavailable, continuing map refresh")
            self.cloud.check()
            if not self.snapshot or time.monotonic() - self.snapshot.captured >= MAP_INTERVAL_S:
                try:
                    await self._fresh_map()
                except Exception:
                    self._map_retry = time.monotonic() + 10
                    raise
        snap = self.snapshot
        if snap.png is None:
            pos = snap.data.vacuum_position
            marks = [(pos.x, pos.y, "robot")] if pos else []
            snap.png = await asyncio.to_thread(mapviz.render, snap.data, snap.data.image.data,
                                               marks=marks, grid_mm=2000)
        return snap

    async def map(self, room: str | None = None, zone: list[float] | None = None,
                  marks: list[tuple[float, float, str]] | None = None) -> tuple[bytes, dict[str, Any]]:
        """Map picture with a labelled mm grid (optionally cropped to one room) plus positions and rooms."""
        snap = await self._fresh_map()
        md, rooms = snap.data, snap.rooms
        pos = md.vacuum_position
        crop = None
        if room:
            seg = self.resolve_room(room, rooms)
            r = md.rooms[seg]
            crop = (r.x0 - 600, r.y0 - 600, r.x1 + 600, r.y1 + 600)
        all_marks = list(marks or [])
        if pos:
            all_marks.append((pos.x, pos.y, "robot"))
        png = await asyncio.to_thread(mapviz.render, md, md.image.data, crop_mm=crop,
                                      zone=tuple(zone) if zone else None, marks=all_marks)
        info = {
            "units": "millimetres; x grows across, y grows up the picture; heading in degrees",
            "robot": {"x": pos.x, "y": pos.y, "heading": pos.a} if pos else None,
            "robot_room": self._room_name(rooms, self._room_of(md, pos)) if pos else None,
            "dock": {"x": md.charger.x, "y": md.charger.y} if md.charger else None,
            "rooms": {
                str(seg): {**rooms.get(seg, {}), "bbox_mm": [r.x0, r.y0, r.x1, r.y1]}
                for seg, r in (md.rooms or {}).items()
            },
        }
        return png, info

    async def floorplan_source(self) -> tuple[bytes, dict[int, dict[str, Any]]]:
        """The robot's current raw map blob and room names, for `floorplan`.

        Read-only: one ordinary map read (the same as `map`), no control command and no camera change.
        """
        snap = await self._fresh_map()
        raw = self.v1.map_content.raw_api_response
        if not raw:
            raise RuntimeError("The robot returned no raw map data.")
        return bytes(raw), snap.rooms

    @staticmethod
    def _room_name(rooms: dict[int, dict[str, Any]], seg: int | None) -> str | None:
        if seg is None or seg not in rooms:
            return None
        r = rooms[seg]
        return r["app_name"] + (f" ({', '.join(r['aliases'])})" if r["aliases"] else "")

    @staticmethod
    def _room_of(md, p) -> int | None:  # noqa: ANN001
        if getattr(md, "vacuum_room", None) is not None:
            return md.vacuum_room
        for seg, r in (md.rooms or {}).items():
            if r.x0 <= p.x <= r.x1 and r.y0 <= p.y <= r.y1:
                return seg
        return None

    @staticmethod
    def _room_floor_pixels(md, seg: int) -> tuple[Any, Any, int, int, tuple[int, int, int], list[tuple[int, int]]]:  # noqa: ANN001
        if not md.rooms or seg not in md.rooms:
            raise ValueError(f"Room {seg} has no geometry on the current map.")
        room = md.rooms[seg]
        dims = md.image.dimensions
        img = md.image.data.convert("RGB")
        ax, ay = mapviz.to_px(dims, room.x0, room.y0)
        bx, by = mapviz.to_px(dims, room.x1, room.y1)
        x0, x1 = sorted((int(ax), int(bx)))
        y0, y1 = sorted((int(ay), int(by)))
        px = img.load()
        stride = 2 if dims.scale >= 2 else 1
        inside = [(x, y) for x in range(x0, x1 + 1, stride) for y in range(y0, y1 + 1, stride)
                  if 0 <= x < img.width and 0 <= y < img.height]
        counts = Counter(px[x, y] for x, y in inside if mapviz._is_floor(px[x, y]))
        if not counts:
            raise RuntimeError(f"No open floor found in room {seg}.")
        room_colour = counts.most_common(1)[0][0]
        pts = [(x, y) for x, y in inside if px[x, y] == room_colour]
        return dims, px, img.width, img.height, room_colour, pts

    def _room_target(self, md, seg: int) -> tuple[int, int]:  # noqa: ANN001
        """A floor point well inside the room, found from the room's colour on the rendered map."""
        dims, px, width, height, room_colour, pts = self._room_floor_pixels(md, seg)
        step = max(2, int(dims.scale * 6))  # about 30 cm of clearance

        def clear(x: int, y: int) -> int:
            r = 0
            while r < 60:
                r += step
                ring = [(x + r, y), (x - r, y), (x, y + r), (x, y - r)]
                if any(not (0 <= u < width and 0 <= v < height) or px[u, v] != room_colour for u, v in ring):
                    break
            return r

        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        best = max(pts[:: max(1, len(pts) // 1500)], key=lambda p: clear(*p) * 1000 - math.hypot(p[0] - cx, p[1] - cy))
        return mapviz.to_mm(dims, best[0], best[1])

    @staticmethod
    def _is_floor_mm(dims, px, width: int, height: int, x_mm: float, y_mm: float) -> bool:  # noqa: ANN001
        u, v = mapviz.to_px(dims, x_mm, y_mm)
        iu, iv = int(round(u)), int(round(v))
        return 0 <= iu < width and 0 <= iv < height and mapviz._is_floor(px[iu, iv])

    @classmethod
    def _floor_clearance_mm(cls, dims, px, width: int, height: int, cx: float, cy: float) -> int:  # noqa: ANN001
        if not cls._is_floor_mm(dims, px, width, height, cx, cy):
            return 0
        clearance = 50
        for rad in (100, 150, 200, 250, 300):
            for deg in range(0, 360, 45):
                a = math.radians(deg)
                if not cls._is_floor_mm(dims, px, width, height, cx + rad * math.cos(a), cy + rad * math.sin(a)):
                    return clearance
            clearance = rad
        return clearance

    @classmethod
    def _pick_standoff_point(
        cls,
        md,  # noqa: ANN001
        tx: int,
        ty: int,
        rx: int,
        ry: int,
        radius_mm: int,
    ) -> tuple[int, int]:
        """Pick an open-floor standoff point at ~radius_mm from (tx, ty) along the ray toward (rx, ry)."""
        base_angle = math.atan2(ry - ty, rx - tx)
        direct = (round(tx + radius_mm * math.cos(base_angle)), round(ty + radius_mm * math.sin(base_angle)))
        image = getattr(md, "image", None)
        if image is None or getattr(image, "data", None) is None or getattr(image, "dimensions", None) is None:
            return direct
        dims = image.dimensions
        img = image.data.convert("RGB")
        px = img.load()
        width, height = img.width, img.height

        offsets = [0]
        for deg in range(10, 180, 10):
            offsets.extend((deg, -deg))
        offsets.append(180)

        radii = [radius_mm]
        for delta in (150, -150):
            r_alt = radius_mm + delta
            if 300 <= r_alt <= 2500 and r_alt not in radii:
                radii.append(r_alt)

        best_fallback: tuple[tuple[int, int, int], tuple[int, int]] | None = None
        for r_idx, rad in enumerate(radii):
            for deg in offsets:
                angle = base_angle + math.radians(deg)
                cx = round(tx + rad * math.cos(angle))
                cy = round(ty + rad * math.sin(angle))
                clr = cls._floor_clearance_mm(dims, px, width, height, cx, cy)
                if clr >= 200:
                    return cx, cy
                if clr > 0:
                    rank = (clr, -r_idx, -abs(deg))
                    if best_fallback is None or rank > best_fallback[0]:
                        best_fallback = (rank, (cx, cy))
        if best_fallback is not None:
            return best_fallback[1]
        raise RuntimeError("No open-floor standoff point found near target.")

    def _room_vantage_points(
        self,
        md,  # noqa: ANN001
        seg: int,
        max_points: int = 3,
        min_spacing_mm: int = 1800,
    ) -> list[tuple[int, int, int]]:
        """Pick 1..max_points well-spaced, high-clearance open-floor vantage coordinates in a room."""
        dims, px, width, height, room_colour, pts = self._room_floor_pixels(md, seg)
        step = max(1, int(round(dims.scale * 2)))  # ~100 mm per clearance step
        max_r = max(12, int(round(dims.scale * 30)))  # up to ~1500 mm

        def clearance_mm(x: int, y: int) -> int:
            cleared = 0
            r = step
            while r <= max_r:
                diag = max(1, round(r * 0.7071))
                ring = (
                    (x + r, y), (x - r, y), (x, y + r), (x, y - r),
                    (x + diag, y + diag), (x + diag, y - diag),
                    (x - diag, y + diag), (x - diag, y - diag),
                )
                if any(not (0 <= u < width and 0 <= v < height) or px[u, v] != room_colour for u, v in ring):
                    break
                cleared = r
                r += step
            return round(cleared / dims.scale * 50)

        sample = pts[:: max(1, len(pts) // 1500)]
        scored: list[tuple[int, int, int]] = []
        for x_px, y_px in sample:
            x_mm, y_mm = mapviz.to_mm(dims, x_px, y_px)
            scored.append((x_mm, y_mm, clearance_mm(x_px, y_px)))

        cx = sum(p[0] for p in scored) / len(scored)
        cy = sum(p[1] for p in scored) / len(scored)

        candidates = [p for p in scored if p[2] >= 250]
        if not candidates:
            candidates = [p for p in scored if p[2] >= 150] or [p for p in scored if p[2] > 0] or scored

        first = max(candidates, key=lambda p: (p[2], -math.hypot(p[0] - cx, p[1] - cy)))
        selected = [first]
        while len(selected) < max_points:
            eligible = [
                p for p in candidates
                if all(math.hypot(p[0] - s[0], p[1] - s[1]) >= min_spacing_mm for s in selected)
            ]
            if not eligible:
                break
            nxt = max(
                eligible,
                key=lambda p: (
                    min(p[2], 600) * 1.5 + min(math.hypot(p[0] - s[0], p[1] - s[1]) for s in selected),
                    p[2],
                ),
            )
            selected.append(nxt)
        return selected

    async def vantage_points(self, room: str, max_points: int = 3, min_spacing_mm: int = 1800) -> dict[str, Any]:
        """Pick 1..max_points well-spaced, high-clearance open-floor vantage coordinates in a room."""
        if not room or not isinstance(room, str):
            raise ValueError("Give a room name.")
        if isinstance(max_points, bool) or type(max_points) is not int or not 1 <= max_points <= 8:
            raise ValueError("max_points must be between 1 and 8.")
        if isinstance(min_spacing_mm, bool) or type(min_spacing_mm) not in (int, float) or not 300 <= min_spacing_mm <= 6000:
            raise ValueError("min_spacing_mm must be between 300 and 6000.")
        snap = await self._fresh_map()
        seg = self.resolve_room(room, snap.rooms)
        pts = await asyncio.to_thread(self._room_vantage_points, snap.data, seg, max_points, int(min_spacing_mm))
        return {
            "room": self._room_name(snap.rooms, seg),
            "segment": seg,
            "min_spacing_mm": int(min_spacing_mm),
            "points": [{"x": x, "y": y, "clearance_mm": clr} for x, y, clr in pts],
        }

    # ---- status ----------------------------------------------------------
    async def status(self) -> dict[str, Any]:
        await self._refresh_job_state()
        st = self.v1.status
        snap = self.snapshot
        pos = snap.data.vacuum_position if snap else None
        age = time.monotonic() - snap.captured if snap else None

        def name(cls: Any, v: Any) -> Any:
            if v is None:
                return None
            m = cls.from_code_optional(int(v)) if isinstance(v, int) else v
            return getattr(m, "value", m)

        return {
            "state": st.state_name,
            "battery": st.battery,
            "map_age_s": round(age, 3) if age is not None else None,
            "map_fresh": bool(pos and snap.stationary and snap.generation == self._generation
                              and 0 <= age <= 15 and self._stationary()),
            "cleaning_mode": getattr(st, "current_cleaning_mode_name", None),
            "suction": name(VacuumModes, st.fan_power),
            "water": name(WaterModes, st.water_box_mode),
            "route": name(CleanRoutes, st.mop_mode),
            "error": st.error_code_name,
            "manual_driving": self._rc_active,
            "camera_on": bool(self.camera and self.camera.is_open),
            "position": {"x": pos.x, "y": pos.y, "heading": pos.a} if pos else None,
            "room": self._room_name(snap.rooms, self._room_of(snap.data, pos)) if pos else None,
            **({"cloud_retry_s": seconds} if (seconds := self.cloud.retry_s) else {}),
        }

    async def wait(self, timeout_s: int = 900, poll_s: int = 5) -> dict[str, Any]:
        """Wait until the current job ends (robot idle, docked or charging), or timeout."""
        busy_seen = False
        start = time.monotonic()
        last = None
        while time.monotonic() - start < timeout_s:
            await self._refresh_job_state()
            last = self.v1.status.state_name or ""
            if last not in DONE_STATES:
                busy_seen = True
            elif busy_seen or time.monotonic() - start > 20:
                break
            await asyncio.sleep(poll_s)
        return {"state": last, "waited_s": round(time.monotonic() - start), "timed_out": time.monotonic() - start >= timeout_s}

    # ---- modes -----------------------------------------------------------
    async def set_mode(self, mode: str | None = None, suction: str | None = None, water: str | None = None,
                       route: str | None = None) -> dict[str, Any]:
        """mode: vacuum | mop | vac_and_mop. suction: quiet | balanced | turbo | max | max_plus.
        water: off | low | medium | high. route: standard | deep | deep_plus | fast."""
        async with self._lock:
            if mode:
                await self.v1.status.set_cleaning_mode(mode)
            if suction:
                await self._send("set_custom_mode", [VacuumModes[suction.upper()].code])
            if water:
                await self._send("set_water_box_custom_mode", [WaterModes[water.upper()].code])
            if route:
                if mode == "vacuum":
                    raise ValueError("The route (standard, deep, deep_plus, fast) only applies when mopping; "
                                     "this robot refuses it in vacuum mode.")
                await self._send("set_mop_mode", [CleanRoutes[route.upper()].code])
        return await self.status()

    # ---- motion ----------------------------------------------------------
    @property
    def control_generation(self) -> int:
        """Capture before preflight and pass to move to honor intervening stops."""
        return self._control_generation

    def _interrupt_moves(self) -> None:
        self._control_generation += 1
        self._interrupt.set()

    def _check_move(self, generation: int) -> None:
        if self._closing or generation != self._control_generation or self._interrupt.is_set():
            raise MoveInterrupted("Manual move interrupted. Motion may already have started. Confirm stop before driving.")

    async def _manual_wait(self, generation: int, delay: float) -> None:
        self._check_move(generation)
        try:
            async with asyncio.timeout(delay):
                await self._interrupt.wait()
        except TimeoutError:
            pass
        except asyncio.CancelledError:
            if generation == self.control_generation:
                self._interrupt_moves()
            raise
        self._check_move(generation)

    async def _end_manual(self) -> None:
        if self._end_failed:
            raise RuntimeError("Manual exit unconfirmed. Request stop first.")
        if self._rc_active:
            await self._control_write("app_rc_end")
            await asyncio.sleep(0.5)

    async def _wait_rc_ready(self, generation: int, rc_started_at: float) -> bool:
        """After a cold app_rc_start, wait until firmware will act on app_rc_move.

        Requires both RC_WARMUP_S since rc_started_at and a status read showing manual
        mode, bounded by RC_READY_TIMEOUT_S. A stop interrupts every wait and read. A
        status read that fails or never shows manual mode only costs the bounded wait:
        the time floor is what the firmware needs. Returns whether manual mode was seen.
        """
        floor = round(max(0.0, RC_WARMUP_S - (time.monotonic() - rc_started_at)), 3)
        await self._manual_wait(generation, floor)
        # Bound the polls by count too, so a test clock that never advances cannot spin.
        polls = 1 + max(0, math.ceil(max(0.0, RC_READY_TIMEOUT_S - RC_WARMUP_S) / RC_READY_POLL_S))
        for attempt in range(polls):
            self._check_move(generation)
            prev_cloud_last = self.cloud._last
            try:
                await self._refresh_interruptible(generation)
            except MoveInterrupted:
                raise
            except Exception as exc:  # noqa: BLE001 - readiness is advisory past the time floor
                LOG.info("manual mode readiness unconfirmed: %s", type(exc).__name__)
                self._check_move(generation)
                return False
            ready = self.v1.status.state_name in RC_READY_STATES
            # Make any cloud pacing before the next write interruptible by stop.
            await self._pace_after_cloud_read(generation, prev_cloud_last)
            if ready:
                return True
            if attempt == polls - 1 or time.monotonic() - rc_started_at >= RC_READY_TIMEOUT_S:
                break
            await self._manual_wait(generation, RC_READY_POLL_S)
        LOG.info("manual mode not reported after %.1f s; continuing", RC_READY_TIMEOUT_S)
        return False

    async def _wait_rc_exit(self, generation: int) -> bool:
        """After app_rc_end, poll status until the robot reads stationary again (bounded, interruptible)."""
        polls = 1 + max(0, math.ceil(RC_EXIT_TIMEOUT_S / RC_EXIT_POLL_S))
        started = time.monotonic()
        for attempt in range(polls):
            self._check_move(generation)
            prev_cloud_last = self.cloud._last
            await self._refresh_interruptible(generation)
            if self._stationary():
                await self._pace_after_cloud_read(generation, prev_cloud_last)
                return True
            if attempt == polls - 1 or time.monotonic() - started >= RC_EXIT_TIMEOUT_S:
                break
            await self._pace_after_cloud_read(generation, prev_cloud_last)
            await self._manual_wait(generation, RC_EXIT_POLL_S)
        return False

    async def _wait_interruptible(self, delay: float, generation: int) -> None:
        self._check_move(generation)
        try:
            async with asyncio.timeout(delay):
                await self._interrupt.wait()
        except TimeoutError:
            pass
        self._check_move(generation)

    async def _refresh_interruptible(self, generation: int) -> None:
        self._check_move(generation)
        refresh = asyncio.create_task(self._refresh_job_state())
        stopped = asyncio.create_task(self._interrupt.wait())
        try:
            await asyncio.wait({refresh, stopped}, return_when=FIRST_COMPLETED)
            self._check_move(generation)
            await refresh
        finally:
            for task in (refresh, stopped):
                if not task.done():
                    task.cancel()
                task.add_done_callback(_observe)

    async def _pace_after_cloud_read(self, generation: int, prev_cloud_last: float) -> None:
        if self.cloud._last == prev_cloud_last:
            return
        self.cloud.check()
        earliest = max(self.cloud._last + 1.5, self.cloud._map + 5)
        gap = earliest - self.cloud.clock()
        if gap <= 0:
            return
        wait = asyncio.create_task(self.cloud.sleep(gap))
        stopped = asyncio.create_task(self._interrupt.wait())
        try:
            await asyncio.wait({wait, stopped}, return_when=FIRST_COMPLETED)
            self._check_move(generation)
            await wait
        finally:
            for task in (wait, stopped):
                if not task.done():
                    task.cancel()
                task.add_done_callback(_observe)

    async def _ensure_clean_job_state(
        self,
        *,
        timeout_s: float = JOB_TEARDOWN_TIMEOUT_S,
        poll_s: float = JOB_TEARDOWN_POLL_S,
    ) -> str:
        """Exit manual mode and abort any paused/active job before starting a new job.

        Must be called while holding self._lock. Fails closed without dispatching any
        new job if status refresh, app_stop, or post-stop confirmation fails.
        """
        generation = self.control_generation
        self._check_move(generation)
        await self._end_manual()
        self._check_move(generation)
        prev_cloud_last = self.cloud._last
        await self._refresh_interruptible(generation)
        self._check_move(generation)
        state = self.v1.status.state_name
        if state in CLEAN_JOB_STATES:
            await self._pace_after_cloud_read(generation, prev_cloud_last)
            return state
        if state is None:
            raise RuntimeError("Cannot confirm robot state before starting a job.")
        await self._pace_after_cloud_read(generation, prev_cloud_last)
        reply = await self._send("app_stop")
        if reply not in ({}, ["ok"], "ok"):
            raise RuntimeError("app_stop unconfirmed: unexpected robot reply.")
        try:
            async with asyncio.timeout(timeout_s):
                while True:
                    self._check_move(generation)
                    prev_cloud_last = self.cloud._last
                    await self._refresh_interruptible(generation)
                    self._check_move(generation)
                    state = self.v1.status.state_name
                    if state in CLEAN_JOB_STATES:
                        self._job_until = float("-inf")
                        await self._pace_after_cloud_read(generation, prev_cloud_last)
                        return state
                    await self._wait_interruptible(poll_s, generation)
        except TimeoutError:
            raise RuntimeError(
                f"Robot did not reach a clean state after app_stop (last state: {self.v1.status.state_name})."
            ) from None

    async def _target_map(self) -> Snapshot:
        # Leave manual mode before reading coordinates. Release the controls
        # during the read and reject the result if another command intervenes.
        async with self._lock:
            await self._end_manual()
            generation = self._generation
        snap = await self._fresh_map()
        if generation != snap.generation:
            raise RuntimeError("Robot changed during map lookup.")
        return snap

    async def _approach_map(self, generation: int) -> Snapshot:
        async with self._lock:
            self._check_move(generation)
            await self._end_manual()
            await self._refresh_interruptible(generation)
            map_gen = self._generation
        snap = await self._fresh_map()
        self._check_move(generation)
        if map_gen != snap.generation:
            raise RuntimeError("Robot changed during map lookup.")
        return snap

    async def _wait_for_arrival(
        self,
        generation: int,
        *,
        timeout_s: float = APPROACH_HOP_TIMEOUT_S,
        poll_s: float = APPROACH_POLL_S,
        start_grace_s: float = APPROACH_START_GRACE_S,
    ) -> None:
        busy_seen = False
        elapsed = 0.0
        try:
            async with asyncio.timeout(timeout_s):
                while True:
                    self._check_move(generation)
                    await self._refresh_interruptible(generation)
                    self._check_move(generation)
                    state = self.v1.status.state_name
                    if state not in DONE_STATES:
                        busy_seen = True
                    elif state in CLEAN_JOB_STATES:
                        if busy_seen or elapsed >= start_grace_s:
                            self._job_until = float("-inf")
                            return
                    else:
                        raise RuntimeError(f"Approach interrupted by robot state: {state}.")
                    await self._wait_interruptible(poll_s, generation)
                    elapsed += poll_s
        except TimeoutError:
            raise RuntimeError("Timed out waiting for robot to reach standoff.") from None

    async def go_to(self, room: str | None = None, x: int | None = None, y: int | None = None) -> dict[str, Any]:
        snap = await self._target_map() if room else None
        if snap:
            seg = self.resolve_room(room, snap.rooms)
            x, y = await asyncio.to_thread(self._room_target, snap.data, seg)
        if x is None or y is None:
            raise ValueError("Give a room name, or both x and y.")
        async with self._lock:
            if snap:
                self._check_target(snap)
            await self._ensure_clean_job_state()
            result = await self._send("app_goto_target", [int(x), int(y)])
            return {"target": {"x": int(x), "y": int(y)}, "robot_reply": result}

    async def approach(
        self,
        room: str | None = None,
        x: int | None = None,
        y: int | None = None,
        stop_at_mm: int = 1000,
        step_mm: int | None = None,
        max_hops: int = 12,
    ) -> dict[str, Any]:
        """Glide smoothly in one native LiDAR move (or optional bounded hops) to an open-floor standoff point."""
        if not room and (x is None or y is None):
            raise ValueError("Give a room name, or both x and y.")
        if isinstance(stop_at_mm, bool) or type(stop_at_mm) not in (int, float) or not 300 <= stop_at_mm <= 2500:
            raise ValueError("stop_at_mm must be between 300 and 2500.")
        stop_at_mm = int(stop_at_mm)
        if step_mm is not None:
            if isinstance(step_mm, bool) or type(step_mm) not in (int, float) or not 200 <= step_mm <= 2000:
                raise ValueError("step_mm must be between 200 and 2000.")
            step_mm = int(step_mm)
        if isinstance(max_hops, bool) or type(max_hops) is not int or not 1 <= max_hops <= 25:
            raise ValueError("max_hops must be between 1 and 25.")

        generation = self.control_generation
        self._check_move(generation)
        snap = await self._approach_map(generation)
        pos = snap.data.vacuum_position
        if not pos:
            raise RuntimeError("No current position available.")
        if room:
            seg = self.resolve_room(room, snap.rooms)
            tx, ty = await asyncio.to_thread(self._room_target, snap.data, seg)
        else:
            tx, ty = int(x), int(y)

        rx, ry = int(round(pos.x)), int(round(pos.y))
        remaining = math.hypot(tx - rx, ty - ry)
        if remaining <= stop_at_mm:
            return {
                "arrived_standoff": True,
                "hops_executed": 0,
                "remaining_mm": round(remaining),
                "target": {"x": tx, "y": ty},
                "standoff": {"x": rx, "y": ry},
                "position": {"x": pos.x, "y": pos.y, "heading": pos.a},
                "map_fresh": bool(snap.stationary and snap.generation == self._generation and self._stationary()),
            }

        sx, sy = await asyncio.to_thread(self._pick_standoff_point, snap.data, tx, ty, rx, ry, stop_at_mm)
        hops_executed = 0
        arrived = False
        hop_limit = 1 if step_mm is None else max_hops

        for _ in range(hop_limit):
            self._check_move(generation)
            if step_mm is None:
                wx, wy = sx, sy
            else:
                dist_to_standoff = math.hypot(sx - rx, sy - ry)
                if dist_to_standoff <= step_mm or remaining - step_mm <= stop_at_mm:
                    wx, wy = sx, sy
                else:
                    frac = step_mm / dist_to_standoff
                    wx = round(rx + (sx - rx) * frac)
                    wy = round(ry + (sy - ry) * frac)

            async with self._lock:
                self._check_move(generation)
                self._check_target(snap)
                await self._ensure_clean_job_state()
                self._check_move(generation)
                await self._send("app_goto_target", [int(wx), int(wy)])

            hops_executed += 1
            await self._wait_for_arrival(generation)
            snap = await self._fresh_map()
            self._check_move(generation)
            pos = snap.data.vacuum_position
            if not pos:
                raise RuntimeError("No current position available after arrival.")
            rx, ry = int(round(pos.x)), int(round(pos.y))
            remaining = math.hypot(tx - rx, ty - ry)
            standoff_err = math.hypot(sx - rx, sy - ry)
            if (wx, wy) == (sx, sy):
                if remaining <= stop_at_mm + 250 or standoff_err <= 350:
                    arrived = True
                break
            if remaining <= stop_at_mm:
                arrived = True
                break

        return {
            "arrived_standoff": arrived,
            "hops_executed": hops_executed,
            "remaining_mm": round(remaining),
            "target": {"x": tx, "y": ty},
            "standoff": {"x": sx, "y": sy},
            "position": {"x": pos.x, "y": pos.y, "heading": pos.a},
            "map_fresh": bool(snap.stationary and snap.generation == self._generation and self._stationary()),
        }

    async def move(self, speed: float, turn: float = 0.0, ms: int = 1000, *,
                   control_generation: int | None = None, steering=None) -> dict[str, Any]:
        if self._steering and steering is None:
            raise RuntimeError("Steering in progress.")
        generation = self.control_generation if control_generation is None else control_generation
        self._check_move(generation)
        speed = max(-MAX_SPEED, min(MAX_SPEED, float(speed)))
        turn = max(-MAX_TURN_DEG_S, min(MAX_TURN_DEG_S, float(turn)))
        ms = max(100, min(MAX_MOVE_MS, int(ms)))
        async with self._lock:
            self._check_move(generation)
            if not self._rc_active:
                await self._control_write("app_rc_start", generation=generation, steering=steering)
                await self._wait_rc_ready(generation, time.monotonic())
                if steering:
                    await self._steer_status(generation)
            self._seq += 1
            params = [{"velocity": round(speed, 3), "omega": round(math.radians(turn), 3),
                       "duration": ms, "seqnum": self._seq}]
            reply = await self._control_write("app_rc_move", params, generation=generation, steering=steering)
            await self._manual_wait(generation, ms / 1000 + 0.2)
            self._last_control_at = time.monotonic()
            return {"speed_m_s": speed, "turn_deg_s": turn, "ms": ms, "robot_reply": reply}

    async def _control_write(self, command: str, params: Any = None, *, generation: int | None = None,
                             steering=None) -> Any:
        motion = command in ("app_rc_start", "app_rc_move")

        async def write():
            if motion:
                assert generation is not None
                self._check_move(generation)
                if steering:
                    steering(command)
            try:
                reply = await self._send(command, params)
                # V1 decodes a bare "ok" as {} and can also return ["ok"].
                if reply not in ({}, ["ok"], "ok"):
                    raise RuntimeError("Unexpected robot reply.")
            except Exception as exc:
                # Do not let queued moves continue after an uncertain write.
                if not self._interrupt.is_set():
                    self._interrupt_moves()
                if command == "app_rc_end":
                    self._end_failed = True
                raise RuntimeError(f"{command} unconfirmed: {exc}") from exc
            if command == "app_rc_start":
                self._rc_active = True
            elif command == "app_rc_end":
                self._rc_active = self._end_failed = False
            if not motion and generation == self.control_generation:
                self._interrupt.clear()
            return reply

        # asyncio.wait leaves the write running on client cancellation. Keep
        # the lock through its reply and state update, even on repeated cancel.
        task = asyncio.create_task(write())
        cancelled = False
        while not task.done():
            try:
                await asyncio.wait({task})
            except asyncio.CancelledError:
                cancelled = True
                if motion and generation == self.control_generation:
                    self._interrupt_moves()
        reply = task.result()
        if cancelled:
            raise asyncio.CancelledError
        return reply

    async def stop(self) -> dict[str, Any]:
        self._interrupt_moves()
        generation = self.control_generation
        # Join the same FIFO as dock and clean immediately. A cancelled caller
        # must not withdraw a stop while another request still owns the lock.
        cancelled = False
        while True:
            try:
                await self._lock.acquire()
                break
            except asyncio.CancelledError:
                cancelled = True
        try:
            if self._rc_active:
                await self._control_write("app_rc_end", generation=generation)
                result = {"stopped": "manual driving ended"}
            else:
                reply = await self._control_write("app_pause", generation=generation)
                result = {"stopped": "paused", "robot_reply": reply}
            self._needs_stop = False
            if cancelled:
                raise asyncio.CancelledError
            return result
        finally:
            self._lock.release()

    async def cancel(self) -> dict[str, Any]:
        """Explicitly abort a paused or active job without docking."""
        self._interrupt_moves()
        generation = self.control_generation
        cancelled = False
        while True:
            try:
                await self._lock.acquire()
                break
            except asyncio.CancelledError:
                cancelled = True
        try:
            if self._rc_active:
                await self._control_write("app_rc_end", generation=generation)
            reply = await self._control_write("app_stop", generation=generation)
            self._needs_stop = False
            state, clean = await self._await_clean_after_stop(generation)
            if clean:
                self._job_until = float("-inf")
            if cancelled:
                raise asyncio.CancelledError
            return {"cancelled": clean, "state": state, "robot_reply": reply}
        finally:
            self._lock.release()

    async def _await_clean_after_stop(self, generation: int) -> tuple[str | None, bool]:
        """Poll status after app_stop until a clean state, JOB_TEARDOWN_TIMEOUT_S, or a newer stop.

        Firmware settles to idle 1-2 s after app_stop. Only a successful status read that
        shows a clean state counts; a failed read (cloud busy, timeout) keeps polling.
        """
        state = self.v1.status.state_name
        try:
            async with asyncio.timeout(JOB_TEARDOWN_TIMEOUT_S):
                while True:
                    prev_cloud_last = self.cloud._last
                    try:
                        await self._refresh_interruptible(generation)
                    except MoveInterrupted:
                        raise
                    except Exception as exc:  # noqa: BLE001 - keep polling until the deadline
                        LOG.info("status after app_stop unavailable: %s", type(exc).__name__)
                    else:
                        state = self.v1.status.state_name
                        if state in CLEAN_JOB_STATES:
                            return state, True
                        await self._pace_after_cloud_read(generation, prev_cloud_last)
                    await self._wait_interruptible(JOB_TEARDOWN_POLL_S, generation)
        except (TimeoutError, MoveInterrupted):
            # A later stop owns the robot now; report the last confirmed state honestly.
            pass
        return state, False

    async def dock(self) -> dict[str, Any]:
        async with self._lock:
            await self._end_manual()
            return {"robot_reply": await self._send("app_charge")}

    # ---- cleaning --------------------------------------------------------
    async def clean_room(self, room: str, repeats: int = 1) -> dict[str, Any]:
        snap = await self._target_map()
        seg = self.resolve_room(room, snap.rooms)
        async with self._lock:
            self._check_target(snap)
            await self._ensure_clean_job_state()
            await self._send("app_segment_clean", [{"segments": [seg], "repeat": max(1, min(3, repeats))}])
            return {"cleaning_room": seg}

    async def clean_zone(self, x0: float, y0: float, x1: float, y1: float, repeats: int = 1,
                         *, snapshot: Snapshot | None = None) -> dict[str, Any]:
        xa, xb = sorted((int(x0), int(x1)))
        ya, yb = sorted((int(y0), int(y1)))
        if xb - xa < 300 or yb - ya < 300:
            raise ValueError("A zone must be at least 300 mm on each side.")
        async with self._lock:
            if snapshot:
                self._check_target(snapshot)
            await self._ensure_clean_job_state()
            reply = await self._send("app_zoned_clean", [[xa, ya, xb, yb, max(1, min(3, repeats))]])
            return {"zone": [xa, ya, xb, yb], "repeats": repeats, "robot_reply": reply}

    async def clean_here(self, size_mm: int = 1000, repeats: int = 1) -> dict[str, Any]:
        """Zone-clean a square centred on the robot's current position."""
        snap = await self._target_map()
        p = snap.data.vacuum_position
        if not p:
            raise RuntimeError("No current position available.")
        h = max(300, int(size_mm)) / 2
        return await self.clean_zone(p.x - h, p.y - h, p.x + h, p.y + h, repeats, snapshot=snap)

    async def spot(self) -> dict[str, Any]:
        """Roborock's built-in spot clean around the robot."""
        async with self._lock:
            await self._ensure_clean_job_state()
            return {"robot_reply": await self._send("app_spot")}

    async def coverage(self, x0: float, y0: float, x1: float, y1: float) -> tuple[bytes, dict[str, Any]]:
        """How much of a zone the current or last job's path covered, with a picture marking missed cells in red."""
        md = (await self._fresh_map()).data
        cov = await asyncio.to_thread(mapviz.coverage, md, (x0, y0, x1, y1))
        pad = 800
        crop = (min(x0, x1) - pad, min(y0, y1) - pad, max(x0, x1) + pad, max(y0, y1) + pad)
        png = await asyncio.to_thread(mapviz.render, md, md.image.data, crop_mm=crop,
                                      zone=(x0, y0, x1, y1), uncovered=cov["missed_cells"], grid_mm=500)
        missed = cov.pop("missed_cells")
        cov["missed_cells_count"] = len(missed)
        return png, cov

    # ---- camera ----------------------------------------------------------
    def claim_offer(self, challenge: str, generation: int) -> bool:
        """Consume a challenge before requesting its one-time grant."""
        if not self._offer_history_known:
            raise RuntimeError("Cannot verify video request.")
        digest = hashlib.sha256(challenge.encode()).hexdigest()
        if digest in self._offers:
            return False
        self._offers.append(digest)
        if self.camera_suppressed:
            config.write_camera_off(RUN_DIR, list(self._offers))
        return generation == self.camera_generation and not self._closing

    def camera_current(self, generation: int) -> bool:
        return not self._closing and not self.camera_suppressed and generation == self.camera_generation

    @property
    def remote_available(self):
        return not self._closing and not self._off_pending

    def _revoke_remote(self):
        self.remote_generation = secrets.token_hex(32)
        if self.remote:
            self.remote.stop()

    async def open_remote(self, attempt):
        """Join a healthy local preview or start one, at most once for this sender."""
        attempt.check()
        if attempt.used or not attempt.answered.is_set():
            raise RuntimeError("No fresh grant.")
        attempt.used = True
        if self._starting():
            await asyncio.shield(self._startup)
        attempt.check()
        self.cloud.check()
        self._startup = asyncio.create_task(self._start_remote(attempt))
        self._startup.add_done_callback(_observe)
        await asyncio.shield(self._startup)
        attempt.check()

    async def _start_remote(self, attempt):
        async with self._camera_lock:
            attempt.check()
            cam = self.camera
            if not cam._started:
                cam.select_transport()
            await self._guard()
            await attempt.validate()
            if not self._stationary():
                raise RuntimeError("Camera unavailable.")
            if cam._started:
                # A remote request cannot cycle a stalled or deferred local preview.
                if self.camera_stalled():
                    raise RuntimeError("Preview unavailable.")
                return
            self._remote_owner = cam.starting_for = attempt
            try:
                try:
                    async with asyncio.timeout(45):
                        await cam.open()
                finally:
                    cam.starting_for = None
                await attempt.validate()
                if not self._stationary() or not cam.is_open:
                    raise RuntimeError("Camera unavailable.")
            except BaseException:
                attempt.stop("unavailable")
                await cam.close_local()
                await self._cleanup_preview()
                self._remote_owner = None
                if cam.local:
                    cam._retry_at = time.monotonic() + CAMERA_RETRY_S
                raise

    async def release_remote(self, attempt):
        if self._remote_owner is not attempt:
            return
        cam = self.camera
        if cam.starting_for is attempt and cam._started:
            # End an acknowledged setup even if the peer is waiting for its first frame.
            self._startup.cancel()
        async with self._camera_lock:
            if self._remote_owner is not attempt:
                return
            self._remote_owner = None
            if cam.local_subscribers:
                return
            # Stop delivery even if a job or a lost transport defers physical cleanup.
            await cam.close_local()
            await self._cleanup_preview()

    def end_observation(self):
        self._observation_epoch += 1
        if self.camera:
            self.camera.history.end()
        return {"status": "ended"}

    async def observe(self, *, wait=0, before=None):
        generation = self.camera_generation
        epoch = self._observation_epoch
        if self._steering or self._observations >= 2 or not self.camera:
            raise RuntimeError("Observation unavailable.")
        self._observations += 1
        self._read_number += 1
        read = self._read_number
        movement, control = self._generation, self.control_generation
        try:
            cam = self.camera
            h = cam.history
            h.permission = None
            historical = before is not None
            if historical:
                if not h.current(h.session):
                    raise ValueError("History unavailable.")
                frames, more = h.page(before)
                session = h.touch()
            else:
                async with asyncio.timeout(55):
                    await self.ensure_camera(explicit=True, generation=generation)
                if epoch != self._observation_epoch or not self.camera_current(generation):
                    raise RuntimeError("Observation ended.")
                session = h.touch()
                h.tap(cam._latest, cam.frame_no, cam.last_frame_at)
                if wait:
                    await asyncio.sleep(wait)
                else:
                    try:
                        await h.wait(session, self._last_control_at)
                    except TimeoutError:
                        pass
                if not h.current(session) or not self.camera_current(generation):
                    raise RuntimeError("Observation ended.")
                frames, more = h.page()
            result = await h.export(session, frames, more=more, historical=historical)
            if not h.current(session) or not self.camera_current(generation):
                raise RuntimeError("Observation ended.")
            if (read == self._read_number and not historical and not self._needs_stop
                    and result["status"] == "fresh" and frames[-1].at > self._last_control_at
                    and not self._lock.locked() and movement == self._generation
                    and control == self.control_generation and not self._interrupt.is_set()
                    and not self._unsafe_steering_state()):
                h.permission = Permission(frames[-1], control, movement)
                result["from"] = frames[-1].id
            return result
        finally:
            self._observations -= 1

    def _unsafe_steering_state(self) -> bool:
        if time.monotonic() < self._job_until or self.v1.status.error_code_name != "none":
            return True
        return self.v1.status.state_name not in (
            {"manual_mode", "remote_control_active", "idle"} if self._rc_active
            else {"idle", "paused", "charging", "charging_complete"})

    async def _steer_status(self, control):
        # A slow status read during manual startup must not hold stop behind it.
        refresh = asyncio.create_task(self._refresh_job_state())
        stopped = asyncio.create_task(self._interrupt.wait())
        try:
            await asyncio.wait({refresh, stopped}, return_when=asyncio.FIRST_COMPLETED, timeout=5)
            self._check_move(control)
            if not refresh.done():
                raise TimeoutError
            refresh.result()
        finally:
            for task in (refresh, stopped):
                task.cancel()
                task.add_done_callback(_observe)

    @staticmethod
    def validate_steer(speed, turn, ms, source):
        if (not isinstance(source, str) or not source or type(ms) is not int or not 100 <= ms <= 1000
                or any(type(v) not in (int, float) or not -cap <= v <= cap or not math.isfinite(v)
                       for v, cap in ((speed, MAX_SPEED), (turn, MAX_TURN_DEG_S)))):
            raise ValueError("Invalid steering request.")

    async def steer(self, speed, turn, ms, source):
        control, movement, generation = self.control_generation, self._generation, self.camera_generation
        self.validate_steer(speed, turn, ms, source)
        self._check_move(control)
        if self._needs_stop or self._lock.locked() or self._steering or self._scanning or self._observations or not self.camera:
            raise RuntimeError("Steering unavailable.")
        cam = self.camera
        h = cam.history
        session, token = h.session, h.permission
        command_at = None
        motion = "failed"

        def check():
            self._check_move(control)
            now = time.monotonic()
            if (not h.current(session) or not self.camera_current(generation) or not cam.is_open
                    or not token or source != token.sample.id or token.control != control
                    or (command_at is None and now - token.sample.at > AUTHORITY_S)
                    or (not self._rc_active and token.sample.at <= self._last_control_at)
                    or self._generation != movement
                    or now - cam.last_frame_at > FRESH_S or not h.samples
                    or now - h.samples[-1].at > FRESH_S or self._end_failed):
                raise RuntimeError("Observation unavailable.")

        def dispatch(command):
            nonlocal command_at, movement
            self.validate_steer(speed, turn, ms, source)
            check()
            if self._unsafe_steering_state() or time.monotonic() - self._job_checked > FRESH_S:
                raise RuntimeError("Cannot confirm safe manual state.")
            if command == "app_rc_move":
                command_at = time.monotonic()
                h.begin_burst(token, command_at)
            # _send increments this once before yielding, including our own start.
            movement += 1

        check()
        if token.movement != movement:
            raise RuntimeError("Observation superseded.")
        h.permission = None
        h.touch()
        self._steering = self._needs_stop = True
        try:
            await self._steer_status(control)
            check()
            if self._lock.locked() or self._unsafe_steering_state():
                raise RuntimeError("Control busy.")
            await self.move(speed, turn, ms, control_generation=control, steering=dispatch)
            motion = "sent"
            settled = time.monotonic()
            check()
            await h.wait(session, settled, post=True)
            check()
            frames = h.burst
            h.burst = None
            result = await h.export(session, frames, command=command_at)
            check()
            if result["status"] != "fresh":
                raise RuntimeError("Feedback stalled.")
            result.update(motion=motion, evidence="received", settled_s=round(settled - command_at, 3))
            if result["view_change"] == "changed":
                self._needs_stop = False
                h.permission = Permission(frames[-1], control, movement)
                result["from"] = frames[-1].id
            else:
                result["advice"] = "Stop and reassess before driving."
            return result
        except Exception as exc:
            if motion != "sent" and isinstance(exc, MoveInterrupted):
                motion = "interrupted"
            elif motion != "sent" and (command_at is not None or self._interrupt.is_set()):
                motion = "uncertain"
            return {"motion": motion, "evidence": "lost" if command_at is not None else "unavailable",
                    "advice": "Stop and reassess. Do not resend."}
        finally:
            self._steering = False
            h.burst = None

    def _is_map_fresh(self) -> bool:
        snap = self.snapshot
        if snap is None or not snap.data.vacuum_position:
            return False
        age = time.monotonic() - snap.captured
        return bool(snap.stationary and snap.generation == self._generation and 0 <= age <= MAP_FRESH_S
                    and self._stationary())

    def _stationary_by_last_status(self) -> bool:
        """_stationary() without its status-age limit: nothing seen since the last read says it moved."""
        return (self._idle and not self._rc_active and time.monotonic() >= self._job_until
                and self.v1.status.state_name in {"idle", "paused", "charging", "charging_complete"}
                and not self._interrupt.is_set())

    async def _revalidate_inspection(self, record: SpotInspection) -> SpotInspection:
        """Re-check an inspection whose map pose aged past MAP_FRESH_S while the robot stayed put.

        Reads fresh status and map, then fails closed unless the robot is still stationary
        at the same command generation and within STATIONARY_POS_DRIFT_MM and
        STATIONARY_HEADING_DRIFT_DEG of the pose the frame was taken from. On success the
        record is re-anchored to the new map read so later boxes skip this refresh.
        """
        snap = self.snapshot
        if snap is None or not snap.stationary or not self._stationary_by_last_status():
            raise RuntimeError("Map pose is stale or robot is not stationary (map_fresh=false).")
        self.cloud.check()
        await self._refresh_job_state()
        if (not self._stationary() or record.generation != self._generation
                or record.position_epoch != self._position_epoch):
            raise RuntimeError("Robot moved since inspection; re-run spot-inspect or spot-scan.")
        snap = await self._fresh_map()
        pos = snap.data.vacuum_position
        # _read_map advances position_epoch itself; snap.stationary is False if anything
        # else invalidated the pose during the read.
        if (not snap.stationary or not self._stationary() or snap.generation != self._generation
                or record.generation != self._generation or pos is None or pos.a is None):
            raise RuntimeError("Robot moved since inspection; re-run spot-inspect or spot-scan.")
        # A scan ends facing its last heading; an inspect never turned.
        ref_heading = record.headings[-1].heading_deg if record.kind == "scan" else record.base_heading_deg
        drift_mm = math.hypot(float(pos.x) - record.pose_x_mm, float(pos.y) - record.pose_y_mm)
        drift_deg = abs(projection.angle_diff_deg(float(pos.a), ref_heading))
        if drift_mm > STATIONARY_POS_DRIFT_MM or drift_deg > STATIONARY_HEADING_DRIFT_DEG:
            raise RuntimeError(
                f"Robot moved since inspection ({drift_mm:.0f} mm, {drift_deg:.1f} deg); "
                "re-run spot-inspect or spot-scan."
            )
        if not self._is_map_fresh():
            raise RuntimeError("Map pose is stale or robot is not stationary (map_fresh=false).")
        renewed = replace(record, position_epoch=self._position_epoch)
        if record.inspection_id in self._inspections:
            self._inspections[record.inspection_id] = renewed
        return renewed

    def _record_inspection(self, record: SpotInspection) -> None:
        self._inspections[record.inspection_id] = record
        self._inspection_order.append(record.inspection_id)
        while len(self._inspection_order) > MAX_INSPECTIONS:
            evicted = self._inspection_order.popleft()
            self._inspections.pop(evicted, None)

    @staticmethod
    def _validate_photo_bytes(photo_bytes: bytes | None) -> bytes | None:
        if photo_bytes is None:
            return None
        if not isinstance(photo_bytes, (bytes, bytearray)):
            raise ValueError("photo_bytes must be raw image bytes.")
        if not photo_bytes or len(photo_bytes) > MAX_PHOTO_BYTES:
            raise ValueError("Reference photo is empty or exceeds maximum allowed size.")
        return bytes(photo_bytes)

    async def spot_inspect(self, photo_bytes: bytes | None = None) -> dict[str, Any]:
        """Capture a stationary native-res frame + fresh map pose and return annotated overview + 1:1 ROI crops."""
        if self._closing or self._steering or self._scanning:
            raise RuntimeError("Robot is busy.")
        if self.camera is None:
            raise RuntimeError("Camera unavailable.")
        photo = self._validate_photo_bytes(photo_bytes)
        model = projection.load_camera_model()

        # Verify stationary state BEFORE touching the camera preview.
        self.cloud.check()
        await self._refresh_job_state()
        if not self._stationary():
            raise RuntimeError("Robot must be stationary (idle, paused, or charging) for spot-inspect.")

        snap = await self._fresh_map()
        pos = snap.data.vacuum_position
        if not pos or not snap.stationary or not self._stationary():
            raise RuntimeError("Fresh stationary map pose unavailable for spot-inspect.")
        pose_x, pose_y = float(pos.x), float(pos.y)
        heading_deg = float(pos.a if pos.a is not None else 0.0)

        cam_gen = self.camera_generation
        await self.ensure_camera(explicit=True, generation=cam_gen)
        if not self.camera_current(cam_gen) or not self.camera.is_open:
            raise RuntimeError("Camera unavailable.")
        if not self._stationary() or snap.generation != self._generation:
            raise RuntimeError("Robot moved during spot-inspect.")

        frame_img = await asyncio.to_thread(self.camera.native_image)
        if not self.camera_current(cam_gen) or snap.generation != self._generation or not self._stationary():
            raise RuntimeError("Camera or robot state changed during spot-inspect.")

        result = await asyncio.to_thread(
            spot.run_inspect,
            frame_img,
            model,
            pose_x,
            pose_y,
            heading_deg,
            self._spot_store,
            photo_bytes=photo,
        )
        inspection_id = secrets.token_hex(8)
        self._record_inspection(
            SpotInspection(
                inspection_id=inspection_id,
                kind="inspect",
                captured_at=time.monotonic(),
                generation=self._generation,
                control_generation=self.control_generation,
                position_epoch=self._position_epoch,
                pose_x_mm=pose_x,
                pose_y_mm=pose_y,
                base_heading_deg=heading_deg,
                headings=(HeadingRecord(0, heading_deg, (frame_img.width, frame_img.height)),),
            )
        )
        return {
            "inspection_id": inspection_id,
            **result,
            "pose": {"x": pos.x, "y": pos.y, "heading": heading_deg},
            "map_fresh": self._is_map_fresh(),
        }

    async def spot_scan(self, headings: int = 4, photo_bytes: bytes | None = None) -> dict[str, Any]:
        """Rotate smoothly in place (speed=0) across 2..6 stationary headings, exiting manual mode cleanly."""
        if isinstance(headings, bool) or type(headings) is not int or not 2 <= headings <= 6:
            raise ValueError("headings must be an integer between 2 and 6.")
        if self._closing or self._steering or self._scanning or self._needs_stop:
            raise RuntimeError("Robot is busy.")
        if self.camera is None:
            raise RuntimeError("Camera unavailable.")
        photo = self._validate_photo_bytes(photo_bytes)
        model = projection.load_camera_model()

        generation = self.control_generation
        self._check_move(generation)

        # Verify stationary state BEFORE touching the camera preview or entering manual mode.
        self.cloud.check()
        await self._refresh_job_state()
        self._check_move(generation)
        if not self._stationary():
            raise RuntimeError("Robot must be stationary (idle, paused, or charging) for spot-scan.")

        snap = await self._fresh_map()
        self._check_move(generation)
        pos = snap.data.vacuum_position
        if not pos or not snap.stationary or not self._stationary():
            raise RuntimeError("Fresh stationary map pose unavailable for spot-scan.")
        pose_x, pose_y = float(pos.x), float(pos.y)
        heading_0 = float(pos.a if pos.a is not None else 0.0)

        cam_gen = self.camera_generation
        await self.ensure_camera(explicit=True, generation=cam_gen)
        self._check_move(generation)
        if not self.camera_current(cam_gen) or not self.camera.is_open:
            raise RuntimeError("Camera unavailable.")

        step_deg = 360.0 / headings
        turn_deg_s = SPOT_SCAN_FAST_TURN_DEG_S if step_deg > 135.0 else SPOT_SCAN_TURN_DEG_S
        step_ms = round(step_deg / turn_deg_s * 1000.0)

        self._scanning = True
        completed_rotations = False
        raw_frames: list[tuple[int, Any]] = []
        unconfirmed_frames: list[int] = []
        try:
            img0 = await asyncio.to_thread(self.camera.native_image)
            raw_frames.append((0, img0))

            for k in range(1, headings):
                self._check_move(generation)
                if not self.camera_current(cam_gen) or not self.camera.is_open:
                    raise RuntimeError("Camera closed during spot-scan.")
                # The first pivot pays the RC warm-up inside move(); later pivots reuse manual mode.
                await self.move(0.0, turn_deg_s, step_ms, control_generation=generation)
                await self._manual_wait(generation, SPOT_SCAN_SETTLE_S)
                if not self.camera_current(cam_gen) or not self.camera.is_open:
                    raise RuntimeError("Camera closed during spot-scan.")
                # Use a frame that arrived after the pivot settled, never one buffered mid-turn.
                settled_frame_no = self.camera.frame_no
                if not await self.camera.wait_next_frame(settled_frame_no, SPOT_SCAN_FRAME_TIMEOUT_S):
                    unconfirmed_frames.append(k)
                self._check_move(generation)
                if not self.camera_current(cam_gen) or not self.camera.is_open:
                    raise RuntimeError("Camera closed during spot-scan.")
                img_k = await asyncio.to_thread(self.camera.native_image)
                raw_frames.append((k, img_k))

            async with self._lock:
                self._check_move(generation)
                await self._end_manual()
            completed_rotations = True
        finally:
            self._scanning = False
            if self._rc_active and not self._end_failed:
                try:
                    async with self._lock:
                        if self._rc_active and not self._end_failed:
                            await self._control_write("app_rc_end")
                except Exception:
                    if completed_rotations:
                        raise

        # Reconcile headings with a fresh stationary map when available. Firmware keeps
        # reporting manual mode briefly after app_rc_end, so confirm stationary first.
        heading_reconciled = False
        heading_drift: float | None = None
        final_headings = [projection._wrap_deg(heading_0 + k * step_deg) for k in range(headings)]
        try:
            if not await self._wait_rc_exit(generation):
                LOG.info("robot not confirmed stationary after spot-scan")
            end_snap = await self._fresh_map()
            end_pos = end_snap.data.vacuum_position
            if end_pos is not None:
                if math.hypot(float(end_pos.x) - pose_x, float(end_pos.y) - pose_y) <= 250.0:
                    pose_x, pose_y = float(end_pos.x), float(end_pos.y)
                if end_pos.a is not None:
                    expected_final = projection._wrap_deg(heading_0 + (headings - 1) * step_deg)
                    delta = projection.angle_diff_deg(float(end_pos.a), expected_final)
                    heading_drift = delta
                    if abs(delta) <= SPOT_SCAN_HEADING_TOLERANCE_DEG:
                        final_headings = [
                            projection._wrap_deg(heading_0 + k * step_deg + delta * (k / (headings - 1)))
                            for k in range(headings)
                        ]
                        heading_reconciled = True
        except Exception:
            LOG.info("post-scan map refresh deferred")

        framed = [(k, final_headings[k], img) for k, img in raw_frames]
        result = await asyncio.to_thread(
            spot.run_scan,
            framed,
            model,
            pose_x,
            pose_y,
            self._spot_store,
            photo_bytes=photo,
        )
        scan_id = secrets.token_hex(8)
        heading_records = tuple(
            HeadingRecord(k, final_headings[k], (img.width, img.height))
            for k, img in raw_frames
        )
        self._record_inspection(
            SpotInspection(
                inspection_id=scan_id,
                kind="scan",
                captured_at=time.monotonic(),
                generation=self._generation,
                control_generation=self.control_generation,
                position_epoch=self._position_epoch,
                pose_x_mm=pose_x,
                pose_y_mm=pose_y,
                base_heading_deg=heading_0,
                headings=heading_records,
            )
        )
        response = {
            "inspection_id": scan_id,
            "scan_id": scan_id,
            **result,
            "headings": [
                {
                    "heading_index": h.heading_index,
                    "heading_deg": round(h.heading_deg, 2),
                    "image_size": list(h.image_size),
                }
                for h in heading_records
            ],
            "pose": {"x": round(pose_x), "y": round(pose_y), "heading": round(heading_0, 2)},
            "heading_reconciled": heading_reconciled,
            "map_fresh": self._is_map_fresh(),
        }
        warnings = []
        if not heading_reconciled:
            if heading_drift is not None:
                warnings.append(
                    f"Final heading deviated by {abs(heading_drift):.0f} deg from expected; "
                    "scan headings may be unverified."
                )
            else:
                warnings.append(
                    "Final heading could not be confirmed from a fresh stationary map; "
                    "scan headings may be unverified."
                )
        if unconfirmed_frames:
            warnings.append(
                "No new camera frame arrived after the pivot for heading(s) "
                + ", ".join(str(k) for k in unconfirmed_frames)
                + "; those views may repeat an earlier frame."
            )
        if warnings:
            response["warning"] = " ".join(warnings)
        return response

    async def project_box(
        self,
        box: list[float] | tuple[float, float, float, float],
        margin_mm: int = projection.DEFAULT_MARGIN_MM,
        from_inspection: str | None = None,
        heading_index: int | None = None,
    ) -> dict[str, Any]:
        """Project a verified camera pixel box onto world map mm and a padded clean-zone rectangle."""
        model = projection.load_camera_model()

        if from_inspection is not None:
            if not isinstance(from_inspection, str) or from_inspection not in self._inspections:
                raise ValueError("Unknown or expired inspection ID.")
            record = self._inspections[from_inspection]
            if record.generation != self._generation or record.position_epoch != self._position_epoch:
                raise RuntimeError("Robot moved since inspection; re-run spot-inspect or spot-scan.")
            if not 0 <= time.monotonic() - record.captured_at <= INSPECTION_TTL_S:
                raise RuntimeError("Inspection expired; re-run spot-inspect or spot-scan.")
            idx = 0 if heading_index is None else heading_index
            if isinstance(idx, bool) or type(idx) is not int or not 0 <= idx < len(record.headings):
                raise ValueError(f"Invalid heading index: {heading_index!r}.")
            if not self._is_map_fresh():
                # Inspecting crops often takes longer than MAP_FRESH_S. Re-check instead of refusing.
                record = await self._revalidate_inspection(record)
            hrec = record.headings[idx]
            pose_x, pose_y, heading_deg = record.pose_x_mm, record.pose_y_mm, hrec.heading_deg
            image_size = hrec.image_size
        else:
            if heading_index is not None and heading_index != 0:
                raise ValueError("heading_index requires an inspection or scan ID (--from).")
            if not self._is_map_fresh():
                raise RuntimeError("Map pose is stale or robot is not stationary (map_fresh=false).")
            pos = self.snapshot.data.vacuum_position
            pose_x, pose_y = float(pos.x), float(pos.y)
            heading_deg = float(pos.a if pos.a is not None else 0.0)
            latest = self.camera._latest if self.camera else None
            if latest is not None and hasattr(latest, "width") and hasattr(latest, "height"):
                image_size = (int(latest.width), int(latest.height))
            else:
                image_size = model.image_size
            idx = 0

        proj = projection.project_box(
            model,
            box,
            pose_x,
            pose_y,
            heading_deg,
            image_size,
            margin_mm=margin_mm,
            allow_reapproach=False,
        )
        return {
            **proj,
            "pose": {"x": round(pose_x), "y": round(pose_y), "heading": round(heading_deg, 2)},
            "heading_index": idx,
            "map_fresh": True,
        }

    async def look(self) -> bytes:
        generation = self.camera_generation
        await self.ensure_camera(explicit=True)
        jpeg = await self.camera.jpeg()
        if not self.camera_current(generation):
            raise RuntimeError("Camera closed during capture.")
        return jpeg

    def _starting(self) -> bool:
        return self._startup is not None and not self._startup.done()

    def camera_stalled(self) -> bool:
        return not self.camera.is_open or time.monotonic() - self.camera.last_frame_at > CAMERA_STALL_S

    async def ensure_camera(self, *, explicit: bool = False, generation: int | None = None) -> None:
        """Only a new viewing request can lift camera-off, after a successful first frame."""
        if generation is None:
            generation = self.camera_generation
        if self.camera is None or self._closing or generation != self.camera_generation:
            raise RuntimeError("Camera unavailable.")
        if self.camera_suppressed and not explicit:
            raise RuntimeError("Camera is off.")
        if not self._starting() and self._camera_lock.locked():
            # A pending close should not prevent map reads.
            async with self._camera_lock:
                if self._closing or generation != self.camera_generation:
                    raise RuntimeError("Camera request expired.")
        if not self._starting() and self.camera_stalled():
            self.cloud.check()
            self._startup = asyncio.create_task(self._start_camera(generation))
            self._startup.add_done_callback(_observe)
        if self._starting():
            await asyncio.shield(self._startup)
        if self._closing or generation != self.camera_generation or not self.camera.is_open:
            raise RuntimeError("Camera closed during setup.")
        if self.camera_suppressed:
            if not explicit or not self._remote_owner or self.job_running():
                raise RuntimeError("Camera is off.")
            self._resume_local()
        # A successful local request takes responsibility for keeping this preview warm.
        self._remote_owner = None
        self.camera.last_used = time.monotonic()

    def _resume_local(self):
        config.clear_camera_off(RUN_DIR)
        self.camera_suppressed = False
        self._offer_history_known = True
        self._revoke_remote()

    async def _start_camera(self, generation: int) -> None:
        async with self._camera_lock:
            if self._closing or generation != self.camera_generation:
                raise RuntimeError("Camera request expired.")
            cam = self.camera
            if not self.camera_stalled():
                return
            if cam._started:
                await self._guard()
                if not self.camera_stalled():
                    return
                try:
                    await cam.stop_preview(when=self.camera_stalled)
                except Exception:
                    if not self.camera_stalled():
                        return
                    raise
                self._remote_owner = None
                await cam.close_local()
            cam.select_transport()
            await self._guard()
            try:
                async with asyncio.timeout(45):
                    await cam.open()
                if self.camera_suppressed:
                    if self.job_running() or self._closing or not cam.is_open:
                        raise RuntimeError("Camera cannot resume.")
                    self._resume_local()
            except BaseException:
                if self.camera_suppressed:
                    await cam.close_local()
                if not self._closing:
                    await self._cleanup_preview()
                    if cam.local:
                        cam._retry_at = time.monotonic() + CAMERA_RETRY_S
                raise

    async def close_camera(self, *, idle: bool = False) -> None:
        if idle:
            return await self._close_camera(idle=True)
        # Invalidate outstanding polls and shielded setup before waiting for the lock.
        self._off_pending += 1
        self._revoke_remote()
        try:
            await self._close_camera(idle=False)
        finally:
            self._off_pending -= 1

    async def _close_camera(self, *, idle: bool) -> None:
        async with self._camera_lock:
            cam = self.camera
            if cam and cam._started:
                await self._guard()

                def unused():
                    return not cam.subscribers and (
                        not cam.is_open or time.monotonic() - cam.last_used > CAMERA_IDLE_S)

                if idle and not unused():
                    return
                await cam.stop_preview(when=unused if idle else None)
            elif idle:
                return

            if idle:
                await cam.close_local()
                return

            # Stop was acknowledged or no preview was owned. Fence even repeated
            # off requests and remain suppressed in memory if persistence fails.
            self.camera_suppressed = True
            try:
                if cam:
                    cam.disconnect_viewers()
                    await cam.close_local()
            finally:
                self._remote_owner = None
                self.camera_generation += 1
                self._startup = None  # queued starts will fail their generation check under the lock
                config.write_camera_off(RUN_DIR, list(self._offers))
