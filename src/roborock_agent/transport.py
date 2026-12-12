"""Pace V1 MQTT RPCs and keep local camera signaling on the LAN."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Awaitable, Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from roborock.data import RoborockCategory
from roborock.devices.cache import DeviceCache
from roborock.devices.device import RoborockDevice
from roborock.devices.device_manager import (
    DeviceManager,
    UnsupportedDeviceError,
    UserParams,
    create_web_api_wrapper,
)
from roborock.devices.rpc.v1_channel import RpcChannel, V1Channel
from roborock.devices.traits import v1
from roborock.devices.traits.v1.camera import CameraTrait
from roborock.devices.transport.local_channel import create_local_session
from roborock.devices.transport.mqtt_channel import MqttChannel
from roborock.diagnostics import Diagnostics
from roborock.exceptions import RoborockException, RoborockTimeout
from roborock.mqtt.roborock_session import create_lazy_mqtt_session
from roborock.protocol import create_mqtt_params
from roborock.protocols.v1_protocol import (
    create_map_response_decoder,
    create_security_data,
)
from roborock.roborock_typing import RoborockCommand as C

LOG = logging.getLogger(__name__)
QUIET_S = 75
LAN_CAMERA_GAP_S = 0.6
MAP = C.GET_MAP_V1
READS = {C.GET_NETWORK_INFO, C.APP_GET_INIT_STATUS, C.GET_STATUS, C.GET_ROOM_MAPPING, MAP}


class CloudBusy(RoborockException):
    def __init__(self, seconds: int):
        super().__init__(f"Cloud busy. Retrying in {seconds} s.")


def timed_out(error: BaseException) -> bool:
    seen = set()
    while error and id(error) not in seen:
        if isinstance(error, (TimeoutError, RoborockTimeout)):
            return True
        seen.add(id(error))
        error = error.__cause__ or error.__context__
    return False


class Scheduler:
    """One FIFO for cloud calls. LAN calls never enter it."""

    def __init__(self, deadline: Path, eligible: Callable[[str], Awaitable[bool]], *,
                 clock=time.monotonic, sleep=asyncio.sleep, wall=time.time):
        self.clock, self.sleep, self.wall = clock, sleep, wall
        self.deadline, self.eligible = deadline, eligible
        self._slot = asyncio.Lock()
        self._pending = 0
        self._checking = set()
        self._reads: dict[str, asyncio.Task] = {}
        self._last = self._map = float("-inf")
        self._until = 0.0
        # Only cross the wall-clock boundary on restart. Never store device data.
        try:
            remaining = float(deadline.read_text()) - wall()
        except FileNotFoundError:
            return
        except ValueError:
            remaining = QUIET_S
        self._until = clock() + min(QUIET_S, max(0, remaining))

    @property
    def retry_s(self) -> int:
        return max(0, math.ceil(self._until - self.clock()))

    def check(self) -> None:
        if seconds := self.retry_s:
            raise CloudBusy(seconds)

    def _quiet(self) -> None:
        self._until = self.clock() + QUIET_S
        temp = self.deadline.with_suffix(".new")
        temp.write_text(str(self.wall() + QUIET_S))
        temp.replace(self.deadline)

    async def close(self) -> None:
        tasks = list(self._reads.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    @contextmanager
    def local_only(self):
        """Keep a guard's status refresh from falling back to the cloud queue."""
        task = asyncio.current_task()
        self._checking.add(task)
        try:
            yield
        finally:
            self._checking.remove(task)

    async def run(self, op: str, send: Callable[[], Awaitable[Any]], *, immediate=False) -> Any:
        self.check()
        if asyncio.current_task() in self._checking:
            # A final LAN state check failed. Don't recurse into our own queue.
            raise RoborockException("Local state unavailable.")
        if op not in READS:
            return await self._run(op, send, immediate)
        # The reads used by this helper have no parameters. Share only in-flight work.
        task = self._reads.get(op)
        if task is None or task.done():
            task = self._reads[op] = asyncio.create_task(self._run(op, send, False))
            task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
        return await asyncio.shield(task)

    async def _run(self, op: str, send: Callable[[], Awaitable[Any]], immediate: bool) -> Any:
        if self._pending >= 8 or (immediate and self._pending):
            raise RoborockException("Cloud unavailable.")
        self._pending += 1
        try:
            # Reserve the gap as well, so frequent status fallback can't starve
            # a map. Queue and pacing deadlines are not transport timeouts.
            deadline = self.clock() + 16
            try:
                async with asyncio.timeout(16):
                    await self._slot.acquire()
            except TimeoutError:
                raise RoborockException("Cloud queue full.") from None
            try:
                self.check()
                now = self.clock()
                earliest = max(self._last + (5 if op == MAP else 1.5),
                               self._map + (10 if op == MAP else 5))
                if max(earliest, now) > deadline or (immediate and earliest > now):
                    raise RoborockException("Cloud unavailable.")
                if earliest > now:
                    await self.sleep(earliest - now)
                self.check()
                with self.local_only():
                    if not await self.eligible(op) or self.clock() > deadline:
                        raise RoborockException("Operation no longer available.")
                return await self._dispatch(op, send)
            finally:
                self._slot.release()
        finally:
            self._pending -= 1

    async def _dispatch(self, op, send):
        start = self.clock()
        try:
            async with asyncio.timeout(15):
                return await send()
        except Exception as exc:
            if timed_out(exc):
                self._quiet()
                raise CloudBusy(QUIET_S) from None
            raise
        finally:
            self._last = self.clock()
            if op == MAP:
                self._map = self._last
            name = C(op).value if op in C._value2member_map_ else "command"
            LOG.info("mqtt %s start=%.3f duration=%.3f", name, start, self._last - start)


class MqttRpc(RpcChannel):
    @staticmethod
    async def _send_rpc(strategy, request, logger):
        # 7.40 wraps reply timeouts, but a raw subscription timeout would
        # otherwise lose its cause in send_command's generic exception handler.
        try:
            return await RpcChannel._send_rpc(strategy, request, logger)
        except TimeoutError as exc:
            raise RoborockTimeout("MQTT timeout") from exc


class PacedRpc:
    def __init__(self, scheduler: Scheduler, mqtt, local=None):
        self.scheduler, self.mqtt, self.local = scheduler, mqtt, local

    async def send_command(self, method, **kwargs):
        # The stock adaptive channel retries even writes after an ambiguous LAN
        # failure. Select just one strategy for writes and never queue movement.
        if self.local and (lan := self.local()):
            try:
                return await lan.send_command(method, **kwargs)
            except RoborockException:
                if method not in READS:
                    raise
        return await self.scheduler.run(method, lambda: self.mqtt.send_command(method, **kwargs),
                                        immediate=bool(self.local and method not in READS))


class LocalCameraRpc:
    """One shared preview serializes these calls. Never use adaptive fallback."""

    def __init__(self, channel: AgentChannel):
        self.channel = channel
        self._next = 0.0

    async def send_command(self, method, **kwargs):
        scheduler = self.channel.scheduler
        delay = self._next - scheduler.clock()
        if delay > 0:
            await scheduler.sleep(delay)
        with scheduler.local_only():
            if not await scheduler.eligible(method):
                raise RoborockException("Camera operation no longer available.")
        # A reconnect may have replaced the socket during pacing or the job check.
        lan = self.channel._lan()
        if lan is None:
            raise RoborockException("Local camera connection unavailable.")
        if method == C.START_CAMERA_PREVIEW:
            LOG.info("lan start_camera_preview")
        elif method == C.STOP_CAMERA_PREVIEW:
            LOG.info("lan stop_camera_preview")
        try:
            return await lan.send_command(method, **kwargs)
        finally:
            self._next = scheduler.clock() + LAN_CAMERA_GAP_S


class AgentChannel(V1Channel):
    """7.40 asks for a fresh mqtt_rpc_channel on every network lookup/reconnect."""

    scheduler: Scheduler

    def _lan(self):
        strategy = self._create_local_rpc_strategy()
        return RpcChannel(lambda: [strategy], self._logger) if strategy else None

    def _mqtt(self):
        return MqttRpc(lambda: [self._create_mqtt_rpc_strategy()], self._logger)

    def local_camera(self) -> CameraTrait:
        trait = CameraTrait()
        trait._rpc_channel = LocalCameraRpc(self)
        return trait

    @property
    def rpc_channel(self):
        return PacedRpc(self.scheduler, self._mqtt(), self._lan)

    @property
    def mqtt_rpc_channel(self):
        return PacedRpc(self.scheduler, self._mqtt())

    @property
    def map_rpc_channel(self):
        decoder = create_map_response_decoder(self._security_data)
        rpc = MqttRpc(lambda: [self._create_mqtt_rpc_strategy(decoder)], self._logger)
        return PacedRpc(self.scheduler, rpc)


async def device_manager(params: UserParams, cache, scheduler: Scheduler) -> DeviceManager:
    """Build the first V1 vacuum with paced channels *before* discovery starts it."""
    api = create_web_api_wrapper(params, cache=cache)
    user = params.user_data
    diagnostics = Diagnostics()
    mqtt = create_mqtt_params(user.rriot)
    mqtt.diagnostics = diagnostics.subkey("mqtt_session")
    session = await create_lazy_mqtt_session(mqtt)
    selected = False

    def create(home, device, product):
        nonlocal selected
        if selected or device.pv != "1.0" or product.category != RoborockCategory.VACUUM:
            raise UnsupportedDeviceError("Only the first V1 vacuum is used.")
        selected = True
        uid, key = device.duid, device.local_key
        store = DeviceCache(uid, cache)
        channel = AgentChannel(uid, create_security_data(user.rriot),
                               MqttChannel(session, uid, key, user.rriot, mqtt),
                               create_local_session(key, uid), store)
        channel.scheduler = scheduler
        traits = v1.create(uid, product, home, channel.rpc_channel, channel.mqtt_rpc_channel,
                           channel.map_rpc_channel, channel.blob_rpc_channel, channel.add_dps_listener,
                           api, store, region=user.region)
        return RoborockDevice(device, product, channel, traits)

    return DeviceManager(api, create, session, cache, diagnostics)
