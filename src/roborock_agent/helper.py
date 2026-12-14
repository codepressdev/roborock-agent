"""Background helper that keeps one robot connection (and a warm camera) for the CLI, then quits when idle.

The CLI (or the Roborock Live waker, `roborock-agent serve`) starts it on first use. It listens on a Unix socket in
config.RUN_DIR, answers one JSON request per connection, and exits after IDLE_EXIT_S seconds with no requests, no
local viewer and no active remote viewing attempt.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import gzip
import json
import logging
import os
import sys
import time
from typing import Any

from . import cloud, config
from .robot import Robot
from .stream import StreamServer
from .viewer import Viewer

IDLE_EXIT_S = 600
LOG = logging.getLogger("roborock_agent.helper")


class Helper:
    def __init__(self) -> None:
        self.robot = Robot()
        self.viewer = Viewer(self.robot)
        self.stream = StreamServer(self.robot)
        cfg = cloud.settings()
        self.cloud = cloud.CloudLink(self.robot, self.stream, self.viewer, *cfg) if cfg else None
        self.last_request = time.monotonic()
        self.busy = 0
        self.server: asyncio.base_events.Server | None = None

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.busy += 1
        self.last_request = time.monotonic()
        cmd, args = "?", {}
        try:
            req = json.loads(await reader.readline())
            cmd, args = req.get("cmd", ""), req.get("args", {})
            if cmd in ("observe", "steer", "spot-inspect", "spot-scan", "project-box"):
                args = {**args, **req.get("private", {})}
            result = await self.dispatch(cmd, args)
            resp: dict[str, Any] = {"ok": True, "result": result}
            if cmd == "steer":
                self.viewer.record(cmd, self._motion_args(args), result["motion"] == "sent")
            elif cmd != "observe":
                self.viewer.record(cmd, self._viewer_args(cmd, args), True)
        except Exception as e:  # report every failure to the CLI
            LOG.warning("request failed")
            if cmd == "steer":
                resp = {"ok": False, "error": "Steering refused. Stop and reassess. Do not resend."}
                self.viewer.record(cmd, self._motion_args(args), False, "Command failed.")
            elif cmd == "observe":
                resp = {"ok": False, "error": "Observation unavailable. Check camera, history and robot state."}
            else:
                resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                self.viewer.record(cmd, self._viewer_args(cmd, args), False, "Command failed.")
        finally:
            self.busy -= 1
            self.last_request = time.monotonic()
        writer.write((json.dumps(resp, default=str) + "\n").encode())
        await writer.drain()
        writer.close()

    @staticmethod
    def _motion_args(args):
        if not isinstance(args, dict):
            return {}
        return {k: args[k] for k in ("speed", "turn", "ms") if type(args.get(k)) in (float, int)}

    @staticmethod
    def _viewer_args(cmd: str, args: Any) -> dict[str, Any]:
        if not isinstance(args, dict):
            return {}
        if cmd == "spot-inspect":
            return {}
        if cmd == "spot-scan":
            return {k: args[k] for k in ("headings",) if type(args.get(k)) is int}
        if cmd == "project-box":
            return {k: args[k] for k in ("margin_mm", "heading") if type(args.get(k)) in (int, float)}
        return args

    @staticmethod
    def _decode_photo(args: dict[str, Any]) -> bytes | None:
        if "photo_bytes" in args and args["photo_bytes"] is not None:
            raw = args["photo_bytes"]
            if not isinstance(raw, (bytes, bytearray)):
                raise ValueError("Invalid reference photo payload.")
            return bytes(raw)
        if "photo_b64" in args and args["photo_b64"] is not None:
            encoded = args["photo_b64"]
            if not isinstance(encoded, str):
                raise ValueError("Invalid reference photo encoding.")
            try:
                return base64.b64decode(encoded.encode("ascii"), validate=True)
            except (UnicodeEncodeError, binascii.Error) as exc:
                raise ValueError("Invalid base64 reference photo.") from exc
        return None

    async def dispatch(self, cmd: str, a: dict[str, Any]) -> Any:
        r = self.robot
        out = config.OUT_DIR
        if cmd == "ping":
            return "pong"
        if cmd == "watch":
            if r.camera and r.camera_suppressed:
                await r.ensure_camera(explicit=True)
            return {"url": f"http://127.0.0.1:{self.viewer.port}/", "note": "Live camera, map and agent commands. Local to this machine only.",
                    "roborock_live": "connected" if self.cloud else "not set up"}
        if cmd == "status":
            return await r.status()
        if cmd == "rooms":
            return {str(k): v for k, v in (await r.rooms()).items()}
        if cmd == "map":
            png, info = await r.map(room=a.get("room"), zone=a.get("zone"))
            path = out / "map.png"
            path.write_bytes(png)
            return {"image": str(path), **info}
        if cmd == "floorplan":
            # Only the raw blob and names: the CLI decodes and writes the files, so no path reaches the helper.
            raw, rooms = await r.floorplan_source()
            blob = raw if raw[:2] == b"\x1f\x8b" else gzip.compress(raw, mtime=0)
            return {"raw_b64": base64.b64encode(blob).decode("ascii"), "rooms": {str(k): v for k, v in rooms.items()}}
        if cmd == "observe":
            if set(a) == {"end"} and a["end"] is True:
                return r.end_observation()
            if set(a) == {"before"} and isinstance(a["before"], str):
                return await r.observe(before=a["before"])
            wait = a.get("wait", 0)
            if set(a) - {"wait"} or type(wait) not in (int, float) or not 0 <= wait <= 6:
                raise ValueError("Expected a wait of 0 to 6 seconds.")
            return await r.observe(wait=wait)
        if cmd == "steer":
            if set(a) != {"speed", "turn", "ms", "from"}:
                raise ValueError("Invalid steering request.")
            r.validate_steer(a["speed"], a["turn"], a["ms"], a["from"])
            return await r.steer(a["speed"], a["turn"], a["ms"], a["from"])
        if cmd == "look":
            path = out / "look.jpg"
            path.write_bytes(await r.look())
            return {"image": str(path)}
        if cmd == "spot-inspect":
            return await r.spot_inspect(photo_bytes=self._decode_photo(a))
        if cmd == "spot-scan":
            return await r.spot_scan(headings=a.get("headings", 4), photo_bytes=self._decode_photo(a))
        if cmd == "project-box":
            if "box" not in a:
                raise ValueError("project-box requires a 4-element box [left, top, right, bottom].")
            return await r.project_box(
                a["box"],
                margin_mm=a.get("margin_mm", 300),
                from_inspection=a.get("from"),
                heading_index=a.get("heading"),
            )
        if cmd == "camera-off":
            try:
                await r.close_camera()
            finally:
                await self.stream.drop_stale()
            return {"camera": "off"}
        if cmd == "go-to":
            return await r.go_to(room=a.get("room"), x=a.get("x"), y=a.get("y"))
        if cmd == "approach":
            return await r.approach(
                room=a.get("room"),
                x=a.get("x"),
                y=a.get("y"),
                stop_at_mm=a.get("stop_at_mm", 1000),
                step_mm=a.get("step_mm"),
                max_hops=a.get("max_hops", 12),
            )
        if cmd == "vantage-points":
            return await r.vantage_points(
                a.get("room"),
                max_points=a.get("max_points", 3),
                min_spacing_mm=a.get("min_spacing_mm", 1800),
            )
        if cmd == "move":
            return await r.move(a["speed"], a.get("turn", 0.0), a.get("ms", 1000))
        if cmd == "stop":
            return await r.stop()
        if cmd == "cancel":
            return await r.cancel()
        if cmd == "dock":
            return await r.dock()
        if cmd == "mode":
            return await r.set_mode(a.get("mode"), a.get("suction"), a.get("water"), a.get("route"))
        if cmd == "clean-room":
            return await r.clean_room(a["room"], a.get("repeats", 1))
        if cmd == "clean-zone":
            return await r.clean_zone(*a["zone"], repeats=a.get("repeats", 1))
        if cmd == "clean-here":
            return await r.clean_here(a.get("size", 1000), a.get("repeats", 1))
        if cmd == "spot":
            return await r.spot()
        if cmd == "coverage":
            png, cov = await r.coverage(*a["zone"])
            path = out / "coverage.png"
            path.write_bytes(png)
            return {"image": str(path), **cov}
        if cmd == "wait":
            return await r.wait(a.get("timeout", 900))
        if cmd == "quit":
            asyncio.get_running_loop().call_later(0.2, self.server.close)
            return {"helper": "stopping"}
        raise ValueError(f"Unknown command: {cmd}")

    async def run(self) -> None:
        # Re-check a temp-dir socket location right before binding: never bind through a symlink.
        config.prepare_socket_dir()
        config.SOCKET.unlink(missing_ok=True)
        try:
            try:
                config.sheet_directory(restart=True)
            except (OSError, RuntimeError):
                # A storage problem must not prevent stop or expose private paths.
                LOG.warning("Could not clear previous observation files.")
            await self.robot.start()
            await self.viewer.start(config.VIEWER_PORT)
            if self.cloud:
                await self.cloud.start()
            self.server = await asyncio.start_unix_server(self.handle, path=str(config.SOCKET), limit=2**24)
            os.chmod(config.SOCKET, 0o600)
            LOG.info("helper ready")
            async with self.server:
                while self.server.is_serving():
                    await asyncio.sleep(5)
                    last = max(self.last_request, self.viewer.last_seen)
                    if self.cloud and self.cloud.app_open:
                        last = time.monotonic()
                    if not self.busy and not self.viewer.viewers and time.monotonic() - last > IDLE_EXIT_S:
                        LOG.info("idle, exiting")
                        break
        finally:
            config.SOCKET.unlink(missing_ok=True)
            if self.cloud:
                await self.cloud.close()
            await self.stream.close()
            await self.viewer.close()
            await self.robot.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s",
                        stream=sys.stderr)
    logging.getLogger("roborock").setLevel(logging.WARNING)
    if lock := config.claim_helper():
        with lock:
            asyncio.run(Helper().run())


if __name__ == "__main__":
    main()
