"""Background helper that keeps one robot connection (and a warm camera) for the CLI, then quits when idle.

The CLI (or the Roborock Live waker, `roborock-agent serve`) starts it on first use. It listens on a Unix socket in
config.RUN_DIR, answers one JSON request per connection, and exits after IDLE_EXIT_S seconds with no requests, no
local viewer and the Roborock Live App closed.
"""

from __future__ import annotations

import asyncio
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
            result = await self.dispatch(cmd, args)
            resp: dict[str, Any] = {"ok": True, "result": result}
            self.viewer.record(cmd, args, True)
        except Exception as e:  # report every failure to the CLI
            LOG.warning("request failed")
            resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            self.viewer.record(cmd, args, False, "Command failed.")
        finally:
            self.busy -= 1
            self.last_request = time.monotonic()
        writer.write((json.dumps(resp, default=str) + "\n").encode())
        await writer.drain()
        writer.close()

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
        if cmd == "look":
            path = out / "look.jpg"
            path.write_bytes(await r.look())
            return {"image": str(path)}
        if cmd == "camera-off":
            try:
                await r.close_camera()
            finally:
                await self.stream.drop_stale()
            return {"camera": "off"}
        if cmd == "go-to":
            return await r.go_to(room=a.get("room"), x=a.get("x"), y=a.get("y"))
        if cmd == "move":
            return await r.move(a["speed"], a.get("turn", 0.0), a.get("ms", 1000))
        if cmd == "stop":
            return await r.stop()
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
        config.SOCKET.unlink(missing_ok=True)
        try:
            await self.robot.start()
            await self.viewer.start(config.VIEWER_PORT)
            if self.cloud:
                await self.cloud.start()
            self.server = await asyncio.start_unix_server(self.handle, path=str(config.SOCKET))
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
