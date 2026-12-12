"""Roborock Live: show the robot in a CodePress App you can open anywhere, and wake this machine from it.

Set up by putting the App backend's external access in config.CLOUD_FILE:
    ROBOROCK_LIVE_URL=https://api.codepress.dev/v1/build-servers/<backend id>/proxy
    ROBOROCK_LIVE_TOKEN=<external access token>

Two pieces run here:
- CloudLink, inside the helper: answers the App's live-video requests (stream.StreamServer) and, while the App is
  open, pushes status, the map, the command log and a still picture.
- The waker (`roborock-agent serve`): a small loop with no robot connection that checks the App every few seconds
  and starts the helper when the App is opened or asks for video. `roborock-agent service install` runs it at login.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import pathlib
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from typing import Any

from . import config

LOG = logging.getLogger("roborock_agent.cloud")
API = "/api/roborock_live"
VIEWER_ACTIVE_S = 30  # the App polls /live every second; older than this means nobody is looking
POLL_ACTIVE_S = 1.0
POLL_IDLE_S = 3.0
STATUS_EVERY_S = 3.0
STILL_EVERY_S = 10.0  # only a fallback for when live video cannot connect


def settings() -> tuple[str, str] | None:
    env = config.read_env(config.CLOUD_FILE)
    url, token = env.get("ROBOROCK_LIVE_URL", "").rstrip("/"), env.get("ROBOROCK_LIVE_TOKEN", "")
    return (url, token) if url and token else None


def _age_s(iso: str | None, now_iso: str | None) -> float | None:
    if not iso or not now_iso:
        return None
    parse = lambda v: datetime.fromisoformat(v.replace("Z", "+00:00"))  # noqa: E731
    return (parse(now_iso) - parse(iso)).total_seconds()


# ---- inside the helper ----------------------------------------------------------
class CloudLink:
    def __init__(self, robot, stream, viewer, url: str, token: str) -> None:  # noqa: ANN001
        self.robot, self.stream, self.viewer = robot, stream, viewer
        self.url, self.token = url, token
        self.viewer_at: float = float("-inf")  # monotonic time the App was last seen open
        self._loops: list[asyncio.Task] = []
        self._session = None
        self._work: dict[str, asyncio.Task] = {}
        self._sent: dict[str, float] = {}
        self._frame = 0
        self._still_after = 0.0

    @property
    def app_open(self) -> bool:
        return time.monotonic() - self.viewer_at < VIEWER_ACTIVE_S or self.stream.viewers > 0

    async def start(self) -> None:
        import aiohttp

        self._session = aiohttp.ClientSession(headers={"X-Build-Server-Token": self.token},
                                              timeout=aiohttp.ClientTimeout(total=20))
        self._loops = [asyncio.create_task(self._run()), asyncio.create_task(self._publish())]

    async def close(self) -> None:
        for task in self._loops:
            task.cancel()
        await asyncio.gather(*self._loops, return_exceptions=True)
        tasks = list(self._work.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self._session:
            await self._session.close()

    async def _call(self, method: str, path: str, body: Any = None, **params: Any) -> dict[str, Any]:
        async with self._session.request(method, self.url + API + path, json=body, params=params or None) as r:
            text = await r.text()
            if r.status >= 400:
                raise RuntimeError(f"{method} {path} answered {r.status}")
            return json.loads(text) if text else {}

    def _note_viewer(self, poll: dict[str, Any]) -> None:
        age = _age_s(poll.get("viewer_at"), poll.get("server_time"))
        if age is not None and age < VIEWER_ACTIVE_S:
            self.viewer_at = max(self.viewer_at, time.monotonic() - age)

    async def _answer(self, offer: dict[str, Any], generation: int | None = None) -> None:
        if generation is None:
            generation = self.robot.camera_generation
        offer_id = offer.get("id")
        if type(offer_id) not in (str, int) or not str(offer_id).strip():
            return
        try:
            if not self.robot.claim_offer(offer_id, generation):
                return
            sdp = offer.get("sdp")
            if not isinstance(sdp, str) or not sdp.strip():
                raise ValueError("Missing video offer.")
            pc = await self.stream.answer(sdp, generation=generation)
        except Exception:
            seconds = self.robot.cloud.retry_s
            reason = f"Cloud busy. Retrying in {seconds} s." if seconds else "Camera unavailable."
            await self._call("POST", "/helper/answer", {"id": offer["id"], "error": reason})
            return
        try:
            await self._call("POST", "/helper/answer", {"id": offer["id"], "sdp": pc.localDescription.sdp})
        except BaseException:
            await self.stream.drop(pc)
            raise
        if self.robot.camera_current(generation):
            self.viewer.record("live-video", {"viewer": "Roborock Live"}, True)

    async def _push_status(self) -> None:
        body = {"status": await self.robot.status(), "activity": list(self.viewer.activity)}
        await self._call("POST", "/ingest", body)
        self._sent["status"] = time.monotonic()

    async def _push_map(self) -> None:
        snap = await self.robot.watch_map()
        if snap and snap.captured != self._sent.get("map") and not self.robot.cloud.retry_s:
            await self._call("POST", "/ingest", {"map_png_b64": base64.b64encode(snap.png).decode()})
            self._sent["map"] = snap.captured

    async def _push_still(self, generation: int | None = None) -> None:
        if generation is None:
            generation = self.robot.camera_generation
        if not self.robot.camera_current(generation):
            return
        try:
            await self.robot.ensure_camera(generation=generation)
        finally:
            self._still_after = time.monotonic() + STILL_EVERY_S
        async with self.robot.camera_publication(generation) as current:
            cam = self.robot.camera
            number = cam.frame_no
            if current and number != self._frame and (jpeg := cam.latest_jpeg()):
                await self._call("POST", "/ingest", {"camera_jpeg_b64": base64.b64encode(jpeg).decode()})
                self._frame = number
                self._sent["still"] = time.monotonic()

    def _schedule(self, key, operation, *args) -> None:
        if key in self._work:
            return

        async def run():
            try:
                await operation(*args)
            except Exception:
                LOG.info("%s failed", operation.__name__)
            finally:
                self._work.pop(key, None)

        self._work[key] = asyncio.create_task(run())

    def _push(self) -> None:
        now = time.monotonic()
        if now - self._sent.get("status", float("-inf")) >= STATUS_EVERY_S:
            self._schedule("status", self._push_status)
        if self.robot.camera and not self.robot.camera_suppressed and now >= self._still_after:
            self._schedule("still", self._push_still, self.robot.camera_generation)
        if not self.robot.cloud.retry_s:
            self._schedule("map", self._push_map)

    async def _run(self) -> None:
        while True:
            try:
                generation = self.robot.camera_generation
                poll = await self._call("GET", "/helper/poll")
                self._note_viewer(poll)
                for offer in poll.get("offers", []):
                    if isinstance(offer, dict):
                        self._schedule("offer-" + str(offer.get("id")), self._answer, offer, generation)
            except Exception:
                LOG.info("helper poll failed")
            await asyncio.sleep(POLL_ACTIVE_S if self.app_open else POLL_IDLE_S)

    async def _publish(self) -> None:
        while True:
            if self.app_open:
                self._push()
            await asyncio.sleep(POLL_ACTIVE_S)


# ---- the waker ----------------------------------------------------------------
def _peek(url: str, token: str) -> dict[str, Any]:
    req = urllib.request.Request(url + API + "/helper/poll?peek=true", headers={"X-Build-Server-Token": token})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read())


def serve() -> None:
    """Run until stopped: start the helper whenever the Roborock Live App is open or asks for video."""
    from .cli import _helper_alive, _start_helper

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = settings()
    if cfg is None:
        sys.exit(f"Roborock Live is not set up: {config.CLOUD_FILE} needs ROBOROCK_LIVE_URL and ROBOROCK_LIVE_TOKEN.")
    url, token = cfg
    LOG.info("waiting for Roborock Live")
    errors = 0
    while True:
        try:
            poll = _peek(url, token)
            errors = 0
            age = _age_s(poll.get("viewer_at"), poll.get("server_time"))
            wanted = poll.get("waiting", 0) > 0 or (age is not None and age < VIEWER_ACTIVE_S)
            if wanted and not _helper_alive():
                LOG.info("Roborock Live is open, starting the helper")
                _start_helper()
        except SystemExit as e:  # the helper failed to start; keep serving
            LOG.warning("%s", e)
        except (urllib.error.URLError, OSError, ValueError):
            errors += 1
            if errors in (1, 10) or errors % 100 == 0:
                LOG.warning("cannot reach Roborock Live")
        time.sleep(POLL_IDLE_S if errors == 0 else min(60, POLL_IDLE_S * errors))


# ---- running the waker at login ---------------------------------------------------
LABEL = "dev.codepress.roborock-agent"


def _command() -> list[str]:
    exe = shutil.which("roborock-agent")
    return [exe, "serve"] if exe else [sys.executable, "-m", "roborock_agent.cli", "serve"]


def _launchd_plist() -> pathlib.Path:
    return pathlib.Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def _systemd_unit() -> pathlib.Path:
    return pathlib.Path.home() / ".config" / "systemd" / "user" / "roborock-agent.service"


def service(action: str) -> dict[str, Any]:
    if sys.platform == "darwin":
        plist = _launchd_plist()
        domain = f"gui/{os.getuid()}"
        if action == "install":
            if settings() is None:
                sys.exit(f"Set up Roborock Live first: {config.CLOUD_FILE} needs ROBOROCK_LIVE_URL and ROBOROCK_LIVE_TOKEN.")
            config.ensure_home()
            args = "".join(f"<string>{a}</string>" for a in _command())
            plist.parent.mkdir(parents=True, exist_ok=True)
            plist.write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>Label</key><string>{LABEL}</string>
<key>ProgramArguments</key><array>{args}</array>
<key>RunAtLoad</key><true/>
<key>KeepAlive</key><true/>
<key>StandardOutPath</key><string>{config.WAKER_LOG}</string>
<key>StandardErrorPath</key><string>{config.WAKER_LOG}</string>
</dict></plist>
""")
            subprocess.run(["launchctl", "bootout", domain, str(plist)], capture_output=True)
            subprocess.run(["launchctl", "bootstrap", domain, str(plist)], check=True)
            return {"service": "installed", "runs": " ".join(_command()), "log": str(config.WAKER_LOG)}
        if action == "uninstall":
            subprocess.run(["launchctl", "bootout", domain, str(plist)], capture_output=True)
            plist.unlink(missing_ok=True)
            return {"service": "removed"}
        out = subprocess.run(["launchctl", "print", f"{domain}/{LABEL}"], capture_output=True, text=True)
        return {"service": "running" if out.returncode == 0 and "state = running" in out.stdout else
                ("installed, not running" if plist.exists() else "not installed"), "log": str(config.WAKER_LOG)}
    if sys.platform.startswith("linux"):
        unit = _systemd_unit()
        if action == "install":
            if settings() is None:
                sys.exit(f"Set up Roborock Live first: {config.CLOUD_FILE} needs ROBOROCK_LIVE_URL and ROBOROCK_LIVE_TOKEN.")
            unit.parent.mkdir(parents=True, exist_ok=True)
            unit.write_text(f"[Unit]\nDescription=roborock-agent waker for Roborock Live\n\n[Service]\n"
                            f"ExecStart={' '.join(_command())}\nRestart=always\n\n[Install]\nWantedBy=default.target\n")
            subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
            subprocess.run(["systemctl", "--user", "enable", "--now", "roborock-agent.service"], check=True)
            return {"service": "installed", "runs": " ".join(_command())}
        if action == "uninstall":
            subprocess.run(["systemctl", "--user", "disable", "--now", "roborock-agent.service"], capture_output=True)
            unit.unlink(missing_ok=True)
            return {"service": "removed"}
        out = subprocess.run(["systemctl", "--user", "is-active", "roborock-agent.service"], capture_output=True,
                             text=True)
        return {"service": out.stdout.strip() or "not installed"}
    sys.exit("Running the waker at login is not available on Windows. Run `roborock-agent serve` in a terminal instead.")
