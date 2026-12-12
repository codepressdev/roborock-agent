"""Machine-side remote viewing, passive data publication and an optional waker."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import pathlib
import re
import secrets
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from asyncio import sleep
from typing import Any

from . import config

LOG = logging.getLogger("roborock_agent.cloud")
API = "/api/roborock_live"
MACHINE = "/v2/helper/"
POLL_ACTIVE_S = 1.0
POLL_IDLE_S = 3.0
STATUS_EVERY_S = 3.0
CHALLENGE_S = 6
SETUP_S = 35
LEASE_S = 8


def settings() -> tuple[str, str] | None:
    env = config.read_env(config.CLOUD_FILE)
    url, token = env.get("ROBOROCK_LIVE_URL", "").rstrip("/"), env.get("ROBOROCK_LIVE_TOKEN", "")
    return (url, token) if url and token else None


class Expired(RuntimeError):
    """A local fence closed while an operation was pending."""


class Attempt:
    """One machine binding. Serial requests prevent late replies from extending a newer lease."""

    def __init__(self, link: CloudLink):
        self.link = link
        self.robot = link.robot
        self.generation = self.robot.camera_generation
        self.binding = {"instance": link.instance, "generation": self.robot.remote_generation}
        self.stopped = asyncio.Event()
        self.answered = asyncio.Event()
        self.lock = asyncio.Lock()
        now = time.monotonic()
        self.setup_until = now + SETUP_S
        self.until = now + CHALLENGE_S
        self._expiry: asyncio.TimerHandle | None = None
        self.phase = "off"
        self.used = False
        self.reason = "unavailable"

    def stop(self, reason="stopped"):
        if not self.stopped.is_set():
            if self._expiry:
                self._expiry.cancel()
            self.reason = reason
            self.stopped.set()

    def check(self):
        if (self.stopped.is_set() or self.robot.remote is not self
                or self.generation != self.robot.camera_generation
                or self.binding["generation"] != self.robot.remote_generation
                or time.monotonic() >= self.until):
            self.stop()
            raise Expired("Remote request expired.")

    async def request(self, operation, **extra):
        self.check()
        start = time.monotonic()
        async with asyncio.timeout(self.until - start):
            response = await self.link._call("POST", MACHINE + operation, {**self.binding, **extra})
        self.check()
        return start, response

    async def approved(self, operation, **extra):
        async with self.lock:
            try:
                start, response = await self.request(operation, **extra)
                phase = response.get("phase")
                if operation == "grant" and phase == "challenge" and "sdp" not in response:
                    return None
                expected = {
                    "grant": ("granted",),
                    "answer": ("answered",),
                    "lease": ("granted", "answered", "live"),
                }
                ms = response.get("lease_ms")
                if phase not in expected[operation] or type(ms) is not int or ms <= 0:
                    raise RuntimeError("Remote viewing unavailable.")
                self.until = start + min(ms, LEASE_S * 1000) / 1000
                if phase != "live":
                    self.until = min(self.until, self.setup_until)
                self.check()
                self.phase = phase
                if self._expiry:
                    self._expiry.cancel()
                self._expiry = asyncio.get_running_loop().call_later(self.until - time.monotonic(), self.stop)
                return response
            except BaseException:
                self.stop("unavailable")
                raise

    async def validate(self):
        await self.approved("lease")

    async def renew(self):
        while True:
            self.check()
            await sleep(max(0.1, min(2, (self.until - time.monotonic()) / 3)))
            await self.validate()

    async def negotiate(self, sdp):
        pc = await self.link.stream.answer(sdp, self)
        await self.validate()
        await self.approved("answer", sdp=pc.localDescription.sdp)
        self.answered.set()
        self.link.viewer.record("live-video", {"viewer": "Roborock Live"}, True)
        await self.stopped.wait()

    async def run(self):
        _, reply = await self.request("claim")
        challenge = reply.get("challenge")
        if (reply.get("phase") != "challenge" or not isinstance(challenge, str)
                or not re.fullmatch("[0-9a-f]{64}", challenge)
                or not self.robot.claim_offer(challenge, self.generation)):
            return
        self.binding["challenge"] = challenge
        while (grant := await self.approved("grant")) is None:
            await sleep(0.25)
        sdp = grant.get("sdp")
        if not isinstance(sdp, str) or not sdp.strip():
            return
        async with asyncio.TaskGroup() as group:
            renewal = group.create_task(self.renew())
            try:
                await self.negotiate(sdp)
            finally:
                renewal.cancel()

    async def end(self):
        if "challenge" in self.binding:
            try:
                async with asyncio.timeout(2):
                    reply = await self.link._call("POST", MACHINE + "end", {**self.binding, "reason": self.reason})
                    if reply.get("phase") != "off":
                        raise RuntimeError
            except Exception:
                LOG.info("Remote revocation unconfirmed")


class CloudLink:
    def __init__(self, robot, stream, viewer, url: str, token: str) -> None:  # noqa: ANN001
        self.robot, self.stream, self.viewer = robot, stream, viewer
        self.url, self.token = url, token
        self.instance = secrets.token_hex(32)
        self._loops: list[asyncio.Task] = []
        self._session = None
        self._closed = False
        self._work: dict[str, asyncio.Task] = {}
        self._sent: dict[str, float] = {}

    @property
    def app_open(self) -> bool:
        attempt = self.robot.remote
        return bool(attempt and "challenge" in attempt.binding and not attempt.stopped.is_set())

    async def start(self) -> None:
        import aiohttp

        self._session = aiohttp.ClientSession(headers={"X-Build-Server-Token": self.token},
                                              timeout=aiohttp.ClientTimeout(total=20))
        self._loops = [asyncio.create_task(self._run()), asyncio.create_task(self._publish())]

    async def close(self) -> None:
        self._closed = True
        if self.robot.remote and self.robot.remote.link is self:
            self.robot.remote.stop()
        for task in self._loops:
            task.cancel()
        await asyncio.gather(*self._loops, return_exceptions=True)
        tasks = list(self._work.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self._session:
            await self._session.close()

    async def _call(self, method: str, path: str, body: Any = None) -> dict[str, Any]:
        async with self._session.request(method, self.url + API + path, json=body, allow_redirects=False) as r:
            if not 200 <= r.status < 300:
                raise RuntimeError("Machine request failed.")
            text = await r.text()
            return json.loads(text) if text else {}

    async def _poll(self):
        if self._closed or self.robot.remote or not self.robot.remote_available:
            return
        attempt = self.robot.remote = Attempt(self)
        try:
            async with asyncio.TaskGroup() as group:
                work = group.create_task(attempt.run())
                stop = group.create_task(attempt.stopped.wait())
                await asyncio.wait((work, stop), return_when=asyncio.FIRST_COMPLETED)
                stop.cancel()
                work.cancel()
        except* Expired:
            pass
        finally:
            attempt.stop("unavailable")
            try:
                results = await asyncio.gather(self.stream.drop_attempt(attempt), self.robot.release_remote(attempt),
                                               attempt.end(), return_exceptions=True)
                if any(isinstance(result, BaseException) for result in results):
                    LOG.warning("Remote cleanup unconfirmed")
            finally:
                if self.robot.remote is attempt:
                    self.robot.remote = None

    async def _push_status(self) -> None:
        body = {"status": await self.robot.status(), "activity": list(self.viewer.activity)}
        await self._call("POST", "/ingest", body)
        self._sent["status"] = time.monotonic()

    async def _push_map(self) -> None:
        snap = await self.robot.watch_map()
        if snap and snap.captured != self._sent.get("map") and not self.robot.cloud.retry_s:
            await self._call("POST", "/ingest", {"map_png_b64": base64.b64encode(snap.png).decode()})
            self._sent["map"] = snap.captured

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
        if not self.robot.cloud.retry_s:
            self._schedule("map", self._push_map)

    async def _run(self) -> None:
        while True:
            try:
                await self._poll()
            except Exception:
                LOG.info("Remote request unavailable")
            await sleep(POLL_IDLE_S)

    async def _publish(self) -> None:
        while True:
            if self.app_open and self.robot.remote.answered.is_set():
                self._push()
            await sleep(POLL_ACTIVE_S)


# ---- the waker ----------------------------------------------------------------
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def _peek(url: str, token: str) -> dict[str, Any]:
    req = urllib.request.Request(url + API + MACHINE + "peek", headers={"X-Build-Server-Token": token})
    with urllib.request.build_opener(_NoRedirect).open(req, timeout=15) as r:
        return json.loads(r.read())


def _wake(poll, alive, start):
    if isinstance(poll, dict) and poll == {"waiting": 1} and type(poll["waiting"]) is int and not alive():
        start()


def serve() -> None:
    """Run until stopped: start the helper only for a pending viewing request."""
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
            _wake(poll, _helper_alive, _start_helper)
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
