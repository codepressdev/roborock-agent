"""Live viewer: a page on this machine showing the robot's camera, map, status and the agent's recent commands.

Served by the background helper on 127.0.0.1 only (never on the network). An open page keeps the helper
alive, but its automatic retries cannot undo camera-off.
"""

from __future__ import annotations

import asyncio
import collections
import json
import logging
import time
from typing import TYPE_CHECKING, Any

from aiohttp import web

if TYPE_CHECKING:
    from .robot import Robot

LOG = logging.getLogger("roborock_agent.viewer")
STREAM_FPS = 10
STATE_REFRESH_S = 4

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Roborock live</title>
<style>
 :root { color-scheme: dark; }
 body { margin: 0; font: 14px/1.4 system-ui, sans-serif; background: #111; color: #eee; }
 header { padding: 8px 12px; display: flex; gap: 12px; align-items: baseline; flex-wrap: wrap; background: #1b1b1b; }
 header b { font-size: 16px; }
 #state { color: #9ad; }
 main { display: grid; grid-template-columns: minmax(0, 2fr) minmax(0, 1fr); gap: 8px; padding: 8px; }
 @media (max-width: 800px) { main { grid-template-columns: 1fr; } }
 .panel { background: #1b1b1b; border-radius: 8px; padding: 8px; min-width: 0; }
 .panel h2 { margin: 0 0 6px; font-size: 12px; text-transform: uppercase; letter-spacing: .05em; color: #999; }
 img { width: 100%; height: auto; display: block; border-radius: 4px; background: #000; }
 #cam-note { color: #999; padding: 40px 8px; text-align: center; }
 ol { margin: 0; padding: 0; list-style: none; max-height: 260px; overflow: auto; font: 12px/1.5 ui-monospace, monospace; }
 .err { color: #f88; }
</style></head>
<body>
<header><b>Roborock live</b><span id="state">connecting…</span></header>
<main>
 <div class="panel"><h2>Camera</h2><div id="cam-note">Turning the camera on…</div><img id="cam" alt="robot camera" hidden></div>
 <div>
  <div class="panel"><h2>Map</h2><img id="map" alt="map with robot position"></div>
  <div class="panel" style="margin-top:8px"><h2>Agent commands</h2><ol id="log"></ol></div>
 </div>
</main>
<script>
const cam = document.getElementById('cam'), note = document.getElementById('cam-note');
function startCam() { cam.src = '/stream?t=' + Date.now(); }
cam.onload = () => { cam.hidden = false; note.hidden = true; };
cam.onerror = () => { cam.hidden = true; note.hidden = false; note.textContent = 'Camera unavailable. Retrying… (close the Roborock app camera view if it is open)'; setTimeout(startCam, 5000); };
startCam();
async function tick() {
  try {
    const s = await (await fetch('/state.json')).json();
    const st = s.status || {};
    document.getElementById('state').textContent = [st.state, st.battery != null ? st.battery + '%' : null,
      st.room, st.cleaning_mode, st.manual_driving ? 'manual driving' : null].filter(Boolean).join(' · ');
    if (s.map_version) document.getElementById('map').src = '/map.png?v=' + s.map_version;
    document.getElementById('log').innerHTML = (s.activity || []).slice().reverse().map(a =>
      `<li class="${a.ok === false ? 'err' : ''}">${a.time} ${a.cmd} ${a.detail || ''}</li>`).join('');
  } catch (e) { document.getElementById('state').textContent = 'helper not reachable'; }
}
tick(); setInterval(tick, 2000);
</script>
</body></html>
"""


class Viewer:
    def __init__(self, robot: Robot) -> None:
        self.robot = robot
        self.viewers = 0
        self.activity: collections.deque[dict[str, Any]] = collections.deque(maxlen=40)
        self._status: dict[str, Any] = {}
        self._map_png: bytes | None = None
        self._map_version = 0
        self._refresher: asyncio.Task | None = None
        self._map_task: asyncio.Task | None = None
        self.runner: web.AppRunner | None = None
        self.port: int | None = None
        self.last_seen = 0.0  # last time a viewer page polled

    def record(self, cmd: str, args: dict[str, Any], ok: bool, error: str | None = None) -> None:
        if cmd in ("ping", "state"):
            return
        detail = " ".join(f"{k}={v}" for k, v in args.items() if v is not None)
        if error:
            detail = f"{detail} → {error}".strip()
        self.activity.append({"time": time.strftime("%H:%M:%S"), "cmd": cmd, "detail": detail, "ok": ok})

    async def start(self, port: int) -> int:
        app = web.Application()
        app.router.add_get("/", self.page)
        app.router.add_get("/stream", self.stream)
        app.router.add_get("/snapshot.jpg", self.snapshot)
        app.router.add_get("/map.png", self.map_png)
        app.router.add_get("/state.json", self.state)
        self.runner = web.AppRunner(app, access_log=None)
        await self.runner.setup()
        for candidate in range(port, port + 10):
            try:
                await web.TCPSite(self.runner, "127.0.0.1", candidate).start()
                self.port = candidate
                return candidate
            except OSError:
                continue
        raise RuntimeError(f"No free port for the live viewer between {port} and {port + 9}.")

    async def close(self) -> None:
        tasks = [t for t in (self._refresher, self._map_task) if t]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self.runner:
            await self.runner.cleanup()

    # ---- handlers --------------------------------------------------------
    async def page(self, _request: web.Request) -> web.Response:
        return web.Response(text=PAGE, content_type="text/html")

    async def stream(self, request: web.Request) -> web.StreamResponse:
        """MJPEG stream of the robot camera; keeps the camera on while connected."""
        generation = self.robot.camera_generation
        self._viewer_joined()
        try:
            await self.robot.ensure_camera()
        except asyncio.CancelledError:
            self._viewer_left()
            raise
        except Exception:  # camera busy in the app, wrong pattern, offline
            self._viewer_left()
            return web.Response(status=503, text="Camera unavailable.")
        resp = web.StreamResponse(headers={"Content-Type": "multipart/x-mixed-replace; boundary=frame",
                                           "Cache-Control": "no-store"})
        cam = self.robot.camera
        last = -1
        try:
            await resp.prepare(request)
            while self.robot.camera_current(generation):
                if self.robot.camera_stalled():
                    await self.robot.ensure_camera(generation=generation)
                cam.last_used = self.last_seen = time.monotonic()
                if cam.frame_no != last and (jpg := cam.latest_jpeg()):
                    last = cam.frame_no
                    await resp.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                await asyncio.sleep(1 / STREAM_FPS)
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        except Exception:
            LOG.info("stream ended")
        finally:
            self._viewer_left()
        return resp

    async def snapshot(self, _request: web.Request) -> web.Response:
        cam = self.robot.camera
        jpg = cam.latest_jpeg() if cam and cam.is_open and not self.robot.camera_suppressed else None
        if jpg is None:
            return web.Response(status=404, text="Camera is off.")
        return web.Response(body=jpg, content_type="image/jpeg")

    async def map_png(self, _request: web.Request) -> web.Response:
        if self._map_png is None:
            return web.Response(status=404, text="Map not loaded yet.")
        return web.Response(body=self._map_png, content_type="image/png", headers={"Cache-Control": "no-store"})

    async def state(self, _request: web.Request) -> web.Response:
        self.last_seen = time.monotonic()
        self._ensure_refresher()
        body = {"status": self._status, "map_version": self._map_version, "activity": list(self.activity),
                "viewers": self.viewers}
        return web.Response(text=json.dumps(body, default=str), content_type="application/json")

    # ---- background refresh while someone is watching ---------------------
    def _viewer_joined(self) -> None:
        self.viewers += 1
        self._ensure_refresher()

    def _viewer_left(self) -> None:
        self.viewers = max(0, self.viewers - 1)

    def _ensure_refresher(self) -> None:
        if self._refresher is None or self._refresher.done():
            self._refresher = asyncio.create_task(self._refresh_loop())

    async def _refresh_map(self) -> None:
        try:
            snap = await self.robot.watch_map()
            if snap and snap.png is not self._map_png:
                self._map_png = snap.png
                self._map_version += 1
        except Exception:
            LOG.info("map refresh deferred")

    async def _refresh_loop(self) -> None:
        while self.viewers or time.monotonic() - self.last_seen < 60:
            if not self._map_task or self._map_task.done():
                self._map_task = asyncio.create_task(self._refresh_map())
            try:
                self._status = await self.robot.status()
            except Exception:
                LOG.info("status refresh failed")
            await asyncio.sleep(STATE_REFRESH_S)
