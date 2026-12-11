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

from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription, VideoStreamTrack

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
        self.queue = robot.camera.subscribe()

    async def recv(self):  # noqa: ANN201
        while True:
            try:
                frame = await asyncio.wait_for(self.queue.get(), STALL_S)
                break
            except asyncio.TimeoutError:
                if self.robot.job_running():
                    continue  # never restart the camera mid-job; the browser keeps the last frame meanwhile
                LOG.info("no robot frame for %ss, reopening the camera", STALL_S)
                await self.robot.ensure_camera()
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
        self.peers: set[RTCPeerConnection] = set()

    @property
    def viewers(self) -> int:
        return sum(1 for pc in self.peers if pc.connectionState in ("new", "connecting", "connected"))

    async def answer(self, offer_sdp: str) -> str:
        """Answer one browser's offer; the camera is turned on first so video starts as soon as it connects."""
        camera = asyncio.create_task(self.robot.ensure_camera())  # turns on while candidates are gathered
        pc = RTCPeerConnection(RTCConfiguration(iceServers=ICE_SERVERS))
        self.peers.add(pc)
        track = RobotVideoTrack(self.robot)

        @pc.on("connectionstatechange")
        async def changed() -> None:
            LOG.info("viewer connection %s", pc.connectionState)
            if pc.connectionState in ("failed", "closed"):
                track.stop()
                self.peers.discard(pc)
                await pc.close()

        try:
            await pc.setRemoteDescription(RTCSessionDescription(sdp=offer_sdp, type="offer"))
            if not any(t.kind == "video" for t in pc.getTransceivers()):
                raise ValueError("The browser did not ask for video.")
            pc.addTrack(track)  # takes the browser's receive-only video slot
            await pc.setLocalDescription(await pc.createAnswer())  # waits until every local candidate is gathered
            await camera
        except BaseException:
            camera.cancel()
            track.stop()
            self.peers.discard(pc)
            await pc.close()
            raise
        # A browser that never connects (blocked network) is dropped after a minute.
        asyncio.get_running_loop().call_later(60, self._drop_if_unconnected, pc, track)
        return pc.localDescription.sdp

    def _drop_if_unconnected(self, pc: RTCPeerConnection, track: RobotVideoTrack) -> None:
        if pc in self.peers and pc.connectionState != "connected":
            track.stop()
            self.peers.discard(pc)
            asyncio.ensure_future(pc.close())

    async def close(self) -> None:
        for pc in list(self.peers):
            await pc.close()
        self.peers.clear()
