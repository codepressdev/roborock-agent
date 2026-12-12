"""Live video to a browser anywhere: the robot's camera frames, re-sent over a direct WebRTC connection.

The robot streams to this machine (robot.Camera). Each browser that asks gets its own peer connection whose video
track hands on the newest robot frame at the robot's own rate (about 12 per second). The handshake (offer and
answer) travels through the Roborock Live App's backend; the video goes straight from here to the browser.
"""

from __future__ import annotations

import asyncio
import logging
import time

import aioice.ice
from aiortc import (
    RTCConfiguration,
    RTCIceServer,
    RTCPeerConnection,
    RTCSessionDescription,
    VideoStreamTrack,
)
from aiortc.mediastreams import MediaStreamError
from aiortc.sdp import SessionDescription

from .robot import Robot

LOG = logging.getLogger("roborock_agent.stream")
ICE_SERVERS = [RTCIceServer(urls="stun:stun.l.google.com:19302")]
STALL_S = 6  # no robot frame for this long: reopen the camera


def _host_addresses(use_ipv4: bool, use_ipv6: bool) -> list[str]:
    """This machine's addresses for WebRTC: every IPv4 one, but only two global IPv6 ones.

    macOS hands out many temporary IPv6 addresses; offering them all bloats the answer and slows the connection.
    """
    addrs = _all_host_addresses(use_ipv4=use_ipv4, use_ipv6=use_ipv6)
    v6 = [a for a in addrs if ":" in a and a.startswith(("2", "3"))][:2]
    return [a for a in addrs if ":" not in a] + v6


_all_host_addresses = aioice.ice.get_host_addresses
aioice.ice.get_host_addresses = _host_addresses


class RobotVideoTrack(VideoStreamTrack):
    """Sends the robot's newest frame each time one arrives, timestamped by arrival."""

    def __init__(self, robot: Robot) -> None:
        super().__init__()
        self.robot = robot
        self.generation = robot.camera_generation
        self.queue = robot.camera.subscribe()

    async def recv(self):  # noqa: ANN201
        while True:
            if self.readyState != "live" or not self.robot.camera_current(self.generation):
                raise MediaStreamError
            try:
                frame = await asyncio.wait_for(self.queue.get(), STALL_S)
                if frame is None or not self.robot.camera_current(self.generation):
                    raise MediaStreamError
                break
            except asyncio.TimeoutError:
                if self.robot.job_running():
                    continue  # never restart the camera mid-job; the browser keeps the last frame meanwhile
                try:
                    await self.robot.ensure_camera(generation=self.generation)
                except Exception:
                    LOG.info("waiting for camera recovery")
        self.robot.camera.last_used = time.monotonic()
        # Encode a copy: handing the decoder's own frame to an encoder stalls the robot's incoming stream.
        out = frame.reformat(format="rgb24")
        out.pts, out.time_base = frame.pts, frame.time_base  # stamped on the camera's shared clock
        return out

    def stop(self) -> None:
        self.robot.camera.unsubscribe(self.queue)
        super().stop()


class StreamServer:
    def __init__(self, robot: Robot) -> None:
        self.robot = robot
        self.peers: dict[RTCPeerConnection, RobotVideoTrack] = {}
        self._timeouts: dict[RTCPeerConnection, asyncio.TimerHandle] = {}

    @property
    def viewers(self) -> int:
        return sum(1 for pc in self.peers if pc.connectionState in ("new", "connecting", "connected"))

    async def answer(self, offer_sdp: str, *, generation: int | None = None) -> RTCPeerConnection:
        """Each offer owns only its outgoing peer and subscription."""
        if self.robot.camera_suppressed:
            # Only a claimed offer can reopen. aiortc otherwise discovers a
            # missing fingerprint late, when the DTLS connection starts.
            if generation is None or not any(
                media.kind == "video" and media.dtls and media.dtls.fingerprints
                for media in SessionDescription.parse(offer_sdp).media
            ):
                raise ValueError("Incomplete video offer.")
        if generation is None:
            generation = self.robot.camera_generation
        if self.robot.camera is None or generation != self.robot.camera_generation:
            raise RuntimeError("Camera unavailable.")
        pc = RTCPeerConnection(RTCConfiguration(iceServers=ICE_SERVERS))
        track = self.peers[pc] = RobotVideoTrack(self.robot)

        @pc.on("connectionstatechange")
        async def changed() -> None:
            if pc.connectionState in ("failed", "closed", "disconnected"):
                await self.drop(pc)

        try:
            await pc.setRemoteDescription(RTCSessionDescription(sdp=offer_sdp, type="offer"))
            if not any(t.kind == "video" for t in pc.getTransceivers()):
                raise ValueError("The browser did not ask for video.")
            sender = pc.addTrack(track)
            if self.robot.camera_suppressed:
                # A video m-line alone can be inactive, rejected or send-only.
                # Require a negotiated outgoing video track before reopening.
                await self._gather_candidates(pc)
                if pc not in self.peers or not any(
                    t.kind == "video" and t.sender is sender and t.currentDirection in ("sendonly", "sendrecv")
                    for t in pc.getTransceivers()
                ):
                    raise ValueError("The browser cannot receive video.")
                await self.robot.ensure_camera(explicit=True, generation=generation)
            else:
                async with asyncio.TaskGroup() as group:
                    group.create_task(self.robot.ensure_camera(generation=generation))
                    group.create_task(self._gather_candidates(pc))
            if pc not in self.peers or not self.robot.camera_current(generation):
                raise RuntimeError("Viewer disconnected.")
        except BaseException:
            await self.drop(pc)
            raise
        self._timeouts[pc] = asyncio.get_running_loop().call_later(60, self._drop_if_unconnected, pc)
        return pc

    async def _gather_candidates(self, pc) -> None:
        await pc.setLocalDescription(await pc.createAnswer())

    def _drop_if_unconnected(self, pc) -> None:
        if pc in self.peers and pc.connectionState != "connected":
            asyncio.create_task(self.drop(pc))

    async def drop(self, pc) -> None:
        if timer := self._timeouts.pop(pc, None):
            timer.cancel()
        if track := self.peers.pop(pc, None):
            track.stop()
            await pc.close()

    async def drop_stale(self) -> None:
        for pc, track in list(self.peers.items()):
            if track.generation != self.robot.camera_generation:
                await self.drop(pc)

    async def close(self) -> None:
        for pc in list(self.peers):
            await self.drop(pc)
