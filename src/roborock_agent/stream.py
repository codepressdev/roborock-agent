"""One direct outgoing WebRTC peer per approved remote viewing attempt."""

from __future__ import annotations

import asyncio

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

ICE_SERVERS = [RTCIceServer(urls="stun:stun.l.google.com:19302")]
STALL_S = 6  # no robot frame for this long: end the remote attempt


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
    """Only the negotiated sender's first read can request camera access."""

    def __init__(self, robot: Robot, attempt) -> None:
        super().__init__()
        self.robot, self.attempt = robot, attempt
        self.queue = None

    async def recv(self):  # noqa: ANN201
        try:
            self.attempt.check()
            if self.queue is None:
                await self.attempt.answered.wait()
                await self.robot.open_remote(self.attempt)
                self.attempt.check()
                self.queue = self.robot.camera.subscribe(remote=True)
            frame = await asyncio.wait_for(self.queue.get(), STALL_S)
            self.attempt.check()
            if frame is None or self.readyState != "live":
                raise MediaStreamError
            # Encode a copy: encoding a decoder frame directly stalls the incoming stream.
            out = frame.reformat(format="rgb24")
            out.pts, out.time_base = frame.pts, frame.time_base
            return out
        except asyncio.CancelledError:
            self.stop()
            raise
        except Exception:
            self.attempt.stop("busy" if self.robot.cloud.retry_s else "unavailable")
            self.stop()
            raise MediaStreamError from None

    def stop(self) -> None:
        self.attempt.stop()
        if self.queue is not None:
            self.robot.camera.unsubscribe(self.queue)
            if self.queue.full():
                self.queue.get_nowait()
            self.queue.put_nowait(None)
        super().stop()


class StreamServer:
    def __init__(self, robot: Robot) -> None:
        self.robot = robot
        self.peers: dict[RTCPeerConnection, RobotVideoTrack] = {}

    async def answer(self, offer_sdp: str, attempt) -> RTCPeerConnection:
        attempt.check()
        if self.peers or self.robot.camera is None or not any(
            m.kind == "video" and m.port and m.dtls and m.dtls.fingerprints
            and m.direction in ("recvonly", "sendrecv")
            for m in SessionDescription.parse(offer_sdp).media
        ):
            raise ValueError("No available video receiver.")
        pc = RTCPeerConnection(RTCConfiguration(iceServers=ICE_SERVERS))
        track = self.peers[pc] = RobotVideoTrack(self.robot, attempt)

        @pc.on("connectionstatechange")
        async def changed() -> None:
            if pc.connectionState in ("failed", "closed", "disconnected"):
                await self.drop(pc)

        try:
            await pc.setRemoteDescription(RTCSessionDescription(sdp=offer_sdp, type="offer"))
            attempt.check()
            sender = pc.addTrack(track)
            answer = await pc.createAnswer()
            attempt.check()
            await pc.setLocalDescription(answer)
            attempt.check()
            if pc not in self.peers or not any(
                t.kind == "video" and t.sender is sender and t.currentDirection in ("sendonly", "sendrecv")
                for t in pc.getTransceivers()
            ):
                raise ValueError("The browser cannot receive video.")
            return pc
        except BaseException:
            await self.drop(pc)
            raise

    async def drop(self, pc) -> None:
        if track := self.peers.pop(pc, None):
            track.stop()
            await pc.close()

    async def drop_attempt(self, attempt) -> None:
        for pc, track in list(self.peers.items()):
            if track.attempt is attempt:
                await self.drop(pc)

    async def drop_stale(self) -> None:
        for pc, track in list(self.peers.items()):
            if track.attempt.stopped.is_set():
                await self.drop(pc)

    async def close(self) -> None:
        for pc in list(self.peers):
            await self.drop(pc)
