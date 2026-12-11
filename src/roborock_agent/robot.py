"""Control layer for a Roborock V1 vacuum: status, map, rooms, go-to, manual driving, cleaning and camera frames.

Uses python-roborock for the robot and aiortc for the camera's WebRTC stream.
Credentials are read from the private files in config.HOME, never from arguments.
"""

from __future__ import annotations

import asyncio
import fractions
import io
import json
import logging
import math
import time
from collections import Counter
from typing import Any

from roborock.data.containers import UserData
from roborock.devices.device_manager import UserParams, create_device_manager
from roborock.devices.file_cache import FileCache

from roborock.data.v1.v1_clean_modes import CleanRoutes, VacuumModes, WaterModes

from . import mapviz
from .config import AUTH_FILE, CACHE_FILE, CAMERA_FILE, NAMES_FILE

LOG = logging.getLogger("roborock_agent")

MAX_SPEED = 0.3  # m/s, the limit the Roborock app uses
MAX_TURN_DEG_S = 90.0
MAX_MOVE_MS = 3000
CAMERA_IDLE_S = 120
CAMERA_STALL_S = 8
JOB_CHECK_S = 10
JOB_COMMANDS = {"app_goto_target", "app_zoned_clean", "app_segment_clean", "app_spot", "app_charge", "app_start"}
JOB_GRACE_S = 30  # a job counts as running this long after the last busy reading
_CLOCK_START = time.monotonic()
DONE_STATES = {"idle", "charging", "charging_complete", "paused", "error", "charging_problem", "device_offline", "locked"}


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


class Camera:
    """One WebRTC viewing session that keeps the newest video frame."""

    def __init__(self, trait: Any) -> None:
        self._trait = trait
        self._pc = None
        self._latest = None
        self._reader: asyncio.Task | None = None
        self._got_frame = asyncio.Event()
        self._started = False
        self.opened_at = 0.0
        self.last_used = 0.0
        self.frame_no = 0
        self.last_frame_at = 0.0
        self._jpeg_cache: tuple[int, bytes] | None = None
        self._subscribers: set[asyncio.Queue] = set()

    def subscribe(self) -> asyncio.Queue:
        """A queue that always holds only the newest frame, for a live-video relay."""
        q: asyncio.Queue = asyncio.Queue(maxsize=1)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subscribers.discard(q)

    @property
    def subscribers(self) -> int:
        return len(self._subscribers)

    @property
    def is_open(self) -> bool:
        return self._pc is not None

    async def open(self) -> None:
        from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription
        from aiortc.sdp import candidate_from_sdp

        await self._trait.start_preview(client_id=_mqtt_client_id(), password=_read_pattern())
        self._started = True
        try:
            from aiortc.mediastreams import AudioStreamTrack
            from roborock.protocols.camera_signaling import decode_ice_candidates
            from roborock.roborock_typing import RoborockCommand as C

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
                if track.kind == "video":
                    self._reader = asyncio.create_task(self._read(track))

            await pc.setLocalDescription(await pc.createOffer())
            # The robot silently ignores large offers, so send only IPv4 candidates (no IPv6 or VPN addresses).
            await self._trait.send_sdp_offer(_trim_offer(pc.localDescription.sdp))
            answer = None
            for _ in range(40):
                answer = await self._trait.get_sdp_answer()
                if answer is not None:
                    break
                await asyncio.sleep(0.3)
            if answer is None:
                raise RuntimeError("The robot never answered the video request.")
            await pc.setRemoteDescription(RTCSessionDescription(sdp=answer.sdp, type=answer.type))
            channel = self._trait.rpc_channel
            seen: set[str] = set()
            for _ in range(20):
                raw = await channel.send_command(C.GET_DEVICE_ICE)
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
                await asyncio.sleep(0.5)
            await asyncio.wait_for(self._got_frame.wait(), timeout=20)
            self.last_used = self.opened_at = time.monotonic()
        except BaseException:
            await self.close()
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
                for q in self._subscribers:
                    if q.full():
                        q.get_nowait()
                    q.put_nowait(frame)
        except Exception as e:  # the track ends when the session closes
            LOG.info("camera stream ended: %r", e)
            return

    async def jpeg(self, max_width: int = 1280) -> bytes:
        if not self.is_open:
            await self.open()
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

    async def close(self) -> None:
        if self._reader:
            self._reader.cancel()
            self._reader = None
        if self._pc is not None:
            await self._pc.close()
            self._pc = None
        if self._started:
            self._started = False
            try:
                await self._trait.stop_preview()
            except Exception as e:  # best effort
                LOG.warning("stop_preview failed: %s", e)
        self._got_frame.clear()
        self._latest = None


class Robot:
    def __init__(self) -> None:
        self._mgr = None
        self.dev = None
        self.v1 = None
        self.camera: Camera | None = None
        self._rc_active = False
        self._seq = 0
        self._lock = asyncio.Lock()
        self._idle_task: asyncio.Task | None = None
        self._job_until = 0.0  # monotonic time until which a cleaning job counts as running
        self._job_checked = 0.0

    # ---- lifecycle -------------------------------------------------------
    async def start(self) -> None:
        auth = json.loads(AUTH_FILE.read_text())
        params = UserParams(username=auth["email"], user_data=UserData.from_dict(auth["user_data"]))
        self._mgr = await create_device_manager(params, cache=FileCache(CACHE_FILE))
        devices = await self._mgr.get_devices()
        if not devices:
            raise RuntimeError("No Roborock robot found on this account.")
        self.dev = devices[0]
        for _ in range(90):
            if self.dev.is_connected:
                break
            await asyncio.sleep(0.5)
        if not self.dev.is_connected:
            raise RuntimeError("Could not connect to the robot.")
        await asyncio.sleep(2)
        self.v1 = self.dev.v1_properties
        if self.v1.camera is not None:
            self.camera = Camera(self.v1.camera)
        self._idle_task = asyncio.create_task(self._close_idle_camera())

    async def close(self) -> None:
        if self._idle_task:
            self._idle_task.cancel()
        if self._rc_active:
            await self._rc_end()
        if self.camera:
            await self.camera.close()
        if self._mgr:
            await self._mgr.close()

    def job_running(self) -> bool:
        """True while the robot runs a job (cleaning, going somewhere, docking), from the last status read.

        The camera must not be switched on or off then: starting or stopping the robot's preview mid-job can make
        it drop the job and resume as a whole-home clean.
        """
        return time.monotonic() < self._job_until

    def note_state(self, state: str | None) -> None:
        if state and state not in DONE_STATES:
            self._job_until = time.monotonic() + JOB_GRACE_S
        elif state:
            self._job_until = 0.0

    async def _refresh_job_state(self) -> None:
        if time.monotonic() - self._job_checked < JOB_CHECK_S:
            return
        self._job_checked = time.monotonic()
        try:
            await self.v1.status.refresh()
            self.note_state(self.v1.status.state_name)
        except Exception as e:  # keep the last known state; a lost read must not unlock the camera
            LOG.info("status read failed: %s", e)

    async def _close_idle_camera(self) -> None:
        """Turn the camera off when nobody used it for a while; restart it when live video stalls.

        Neither happens while a job runs (see job_running): the camera then stays exactly as it is.
        """
        while True:
            await asyncio.sleep(2)
            cam = self.camera
            if not cam or not cam.is_open:
                continue
            await self._refresh_job_state()
            if self.job_running():
                continue
            now = time.monotonic()
            if not cam.subscribers and now - cam.last_used > CAMERA_IDLE_S:
                async with self._lock:
                    await cam.close()
            elif cam.subscribers and now - max(cam.last_frame_at, cam.opened_at) > CAMERA_STALL_S:
                LOG.info("camera sent nothing for %ss while live video is on, restarting it", CAMERA_STALL_S)
                try:
                    async with self._lock:
                        await cam.close()
                        await cam.open()
                except Exception as e:  # tried again on the next pass
                    LOG.warning("camera restart failed: %s", e)

    async def _send(self, command: str, params: Any = None) -> Any:
        reply = await self.v1.command.send(command, params)
        if command in JOB_COMMANDS:
            self.note_state("cleaning")  # hold the camera steady from the moment a job starts
        return reply

    # ---- rooms and names -------------------------------------------------
    def _aliases(self) -> dict[str, int]:
        if not NAMES_FILE.exists():
            return {}
        data = json.loads(NAMES_FILE.read_text())
        return {k.strip().lower(): int(v) for k, v in data.get("aliases", {}).items()}

    async def rooms(self) -> dict[int, dict[str, Any]]:
        await self.v1.rooms.refresh()
        app_names = {seg: r.name for seg, r in self.v1.rooms.room_map.items()}
        aliases: dict[int, list[str]] = {}
        for name, seg in self._aliases().items():
            aliases.setdefault(seg, []).append(name)
        md = await self._map_data()
        out: dict[int, dict[str, Any]] = {}
        for seg in sorted(set(app_names) | set((md.rooms or {}).keys())):
            out[seg] = {"app_name": app_names.get(seg) or f"Unnamed area {seg}", "aliases": aliases.get(seg, [])}
        return out

    async def resolve_room(self, name: str) -> int:
        key = name.strip().lower()
        aliases = self._aliases()
        if key in aliases:
            return aliases[key]
        rooms = await self.rooms()
        for seg, r in rooms.items():
            if r["app_name"].lower() == key:
                return seg
        for seg, r in rooms.items():  # loose match, e.g. "kitchen" in "Kitchen"
            if key in r["app_name"].lower() or any(key in a for a in r["aliases"]):
                return seg
        options = ", ".join(f"{r['app_name']}" + (f" ({'/'.join(r['aliases'])})" if r["aliases"] else "") for r in rooms.values())
        raise ValueError(f"No room called '{name}'. Rooms: {options}")

    # ---- map -------------------------------------------------------------
    async def _map_data(self):  # noqa: ANN202
        await self.v1.map_content.refresh()
        return self.v1.map_content.map_data

    async def map(self, room: str | None = None, zone: list[float] | None = None,
                  marks: list[tuple[float, float, str]] | None = None) -> tuple[bytes, dict[str, Any]]:
        """Map picture with a labelled mm grid (optionally cropped to one room) plus positions and rooms."""
        md = await self._map_data()
        rooms = await self.rooms()
        pos = md.vacuum_position
        crop = None
        if room:
            seg = await self.resolve_room(room)
            r = md.rooms[seg]
            crop = (r.x0 - 600, r.y0 - 600, r.x1 + 600, r.y1 + 600)
        all_marks = list(marks or [])
        if pos:
            all_marks.append((pos.x, pos.y, "robot"))
        png = mapviz.render(md, md.image.data, crop_mm=crop, zone=tuple(zone) if zone else None, marks=all_marks)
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

    def _room_target(self, md, seg: int) -> tuple[int, int]:  # noqa: ANN001
        """A floor point well inside the room, found from the room's colour on the rendered map."""
        room = md.rooms[seg]
        dims = md.image.dimensions
        img = md.image.data.convert("RGB")
        ax, ay = mapviz.to_px(dims, room.x0, room.y0)
        bx, by = mapviz.to_px(dims, room.x1, room.y1)
        x0, x1 = sorted((int(ax), int(bx)))
        y0, y1 = sorted((int(ay), int(by)))
        px = img.load()
        inside = [(x, y) for x in range(x0, x1 + 1, 2) for y in range(y0, y1 + 1, 2)
                  if 0 <= x < img.width and 0 <= y < img.height]
        room_colour = Counter(px[x, y] for x, y in inside if mapviz._is_floor(px[x, y])).most_common(1)[0][0]
        pts = [(x, y) for x, y in inside if px[x, y] == room_colour]
        step = max(2, int(dims.scale * 6))  # about 30 cm of clearance

        def clear(x: int, y: int) -> int:
            r = 0
            while r < 60:
                r += step
                ring = [(x + r, y), (x - r, y), (x, y + r), (x, y - r)]
                if any(not (0 <= u < img.width and 0 <= v < img.height) or px[u, v] != room_colour for u, v in ring):
                    break
            return r

        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        best = max(pts[:: max(1, len(pts) // 1500)], key=lambda p: clear(*p) * 1000 - math.hypot(p[0] - cx, p[1] - cy))
        return mapviz.to_mm(dims, best[0], best[1])

    # ---- status ----------------------------------------------------------
    async def status(self) -> dict[str, Any]:
        await self.v1.status.refresh()
        st = self.v1.status
        md = await self._map_data()
        pos = md.vacuum_position
        rooms = await self.rooms()

        def name(cls: Any, v: Any) -> Any:
            if v is None:
                return None
            m = cls.from_code_optional(int(v)) if isinstance(v, int) else v
            return getattr(m, "value", m)

        return {
            "state": st.state_name,
            "battery": st.battery,
            "cleaning_mode": getattr(st, "current_cleaning_mode_name", None),
            "suction": name(VacuumModes, st.fan_power),
            "water": name(WaterModes, st.water_box_mode),
            "route": name(CleanRoutes, st.mop_mode),
            "error": st.error_code_name,
            "manual_driving": self._rc_active,
            "camera_on": bool(self.camera and self.camera.is_open),
            "position": {"x": pos.x, "y": pos.y, "heading": pos.a} if pos else None,
            "room": self._room_name(rooms, self._room_of(md, pos)) if pos else None,
        }

    async def wait(self, timeout_s: int = 900, poll_s: int = 5) -> dict[str, Any]:
        """Wait until the current job ends (robot idle, docked or charging), or timeout."""
        busy_seen = False
        start = time.monotonic()
        last = None
        while time.monotonic() - start < timeout_s:
            await self.v1.status.refresh()
            last = self.v1.status.state_name or ""
            self.note_state(last)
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
    async def _end_manual(self) -> None:
        if self._rc_active:
            await self._rc_end()
            await asyncio.sleep(0.5)

    async def go_to(self, room: str | None = None, x: int | None = None, y: int | None = None) -> dict[str, Any]:
        async with self._lock:
            await self._end_manual()
            if room:
                seg = await self.resolve_room(room)
                x, y = self._room_target(await self._map_data(), seg)
            if x is None or y is None:
                raise ValueError("Give a room name, or both x and y.")
            result = await self._send("app_goto_target", [int(x), int(y)])
            return {"target": {"x": int(x), "y": int(y)}, "robot_reply": result}

    async def move(self, speed: float, turn: float = 0.0, ms: int = 1000) -> dict[str, Any]:
        speed = max(-MAX_SPEED, min(MAX_SPEED, float(speed)))
        turn = max(-MAX_TURN_DEG_S, min(MAX_TURN_DEG_S, float(turn)))
        ms = max(100, min(MAX_MOVE_MS, int(ms)))
        async with self._lock:
            if not self._rc_active:
                await self._send("app_rc_start")
                self._rc_active = True
                await asyncio.sleep(1.0)
            self._seq += 1
            reply = await self._send("app_rc_move", [{"velocity": round(speed, 3), "omega": round(math.radians(turn), 3),
                                                      "duration": ms, "seqnum": self._seq}])
            await asyncio.sleep(ms / 1000 + 0.2)
            return {"speed_m_s": speed, "turn_deg_s": turn, "ms": ms, "robot_reply": reply}

    async def _rc_end(self) -> None:
        try:
            await self._send("app_rc_end")
        finally:
            self._rc_active = False

    async def stop(self) -> dict[str, Any]:
        async with self._lock:
            if self._rc_active:
                await self._rc_end()
                return {"stopped": "manual driving ended"}
            return {"stopped": "paused", "robot_reply": await self._send("app_pause")}

    async def dock(self) -> dict[str, Any]:
        async with self._lock:
            await self._end_manual()
            return {"robot_reply": await self._send("app_charge")}

    # ---- cleaning --------------------------------------------------------
    async def clean_room(self, room: str, repeats: int = 1) -> dict[str, Any]:
        async with self._lock:
            await self._end_manual()
            seg = await self.resolve_room(room)
            await self._send("app_segment_clean", [{"segments": [seg], "repeat": max(1, min(3, repeats))}])
            return {"cleaning_room": seg}

    async def clean_zone(self, x0: float, y0: float, x1: float, y1: float, repeats: int = 1) -> dict[str, Any]:
        xa, xb = sorted((int(x0), int(x1)))
        ya, yb = sorted((int(y0), int(y1)))
        if xb - xa < 300 or yb - ya < 300:
            raise ValueError("A zone must be at least 300 mm on each side.")
        async with self._lock:
            await self._end_manual()
            reply = await self._send("app_zoned_clean", [[xa, ya, xb, yb, max(1, min(3, repeats))]])
            return {"zone": [xa, ya, xb, yb], "repeats": repeats, "robot_reply": reply}

    async def clean_here(self, size_mm: int = 1000, repeats: int = 1) -> dict[str, Any]:
        """Zone-clean a square centred on the robot's current position."""
        md = await self._map_data()
        p = md.vacuum_position
        h = max(300, int(size_mm)) / 2
        return await self.clean_zone(p.x - h, p.y - h, p.x + h, p.y + h, repeats)

    async def spot(self) -> dict[str, Any]:
        """Roborock's built-in spot clean around the robot."""
        async with self._lock:
            await self._end_manual()
            return {"robot_reply": await self._send("app_spot")}

    async def coverage(self, x0: float, y0: float, x1: float, y1: float) -> tuple[bytes, dict[str, Any]]:
        """How much of a zone the current or last job's path covered, with a picture marking missed cells in red."""
        md = await self._map_data()
        cov = mapviz.coverage(md, (x0, y0, x1, y1))
        pad = 800
        png = mapviz.render(md, md.image.data, crop_mm=(min(x0, x1) - pad, min(y0, y1) - pad, max(x0, x1) + pad, max(y0, y1) + pad),
                            zone=(x0, y0, x1, y1), uncovered=cov["missed_cells"], grid_mm=500)
        missed = cov.pop("missed_cells")
        cov["missed_cells_count"] = len(missed)
        return png, cov

    # ---- camera ----------------------------------------------------------
    async def look(self) -> bytes:
        if self.camera is None:
            raise RuntimeError("This robot has no camera.")
        async with self._lock:
            return await self.camera.jpeg()

    async def ensure_camera(self) -> None:
        """Open the camera for the live viewer if it is not already open."""
        if self.camera is None:
            raise RuntimeError("This robot has no camera.")
        if not self.camera.is_open:
            async with self._lock:
                if not self.camera.is_open:
                    await self.camera.open()
        self.camera.last_used = time.monotonic()

    async def close_camera(self) -> None:
        if self.job_running():
            raise RuntimeError("The robot is running a job; the camera stays on until it ends (switching it off "
                               "mid-job can make the robot drop the job).")
        if self.camera:
            async with self._lock:
                await self.camera.close()
