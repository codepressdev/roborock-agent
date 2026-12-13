"""Manual commands through the helper, with held timers and fake LAN and MQTT writes."""

import asyncio
import io
import json
import math
import tempfile
import unittest
from contextlib import asynccontextmanager, redirect_stdout
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image, ImageDraw
from roborock.exceptions import RoborockException
from roborock.roborock_typing import RoborockCommand as C
from vacuum_map_parser_base.map_data import ImageDimensions, Point

from roborock_agent import cli, config, helper, mapviz, robot, transport


def make_synthetic_map(
    *,
    width_mm: int = 6000,
    height_mm: int = 5000,
    left_mm: int = -1000,
    top_mm: int = -1000,
    scale: float = 2.0,
    floor_rgb: tuple[int, int, int] = (200, 220, 180),
    wall_rgb: tuple[int, int, int] = (93, 109, 126),
    obstacles_mm: list[tuple[int, int, int, int]] = (),
    rooms: dict[int, tuple[int, int, int, int]] | None = None,
    position: tuple[int, int, int] = (0, 0, 0),
):
    """Build a synthetic Roborock-style map with real ImageDimensions and PIL image."""
    left_cells = left_mm // 50
    top_cells = top_mm // 50
    w_cells = width_mm // 50
    h_cells = height_mm // 50
    dims = ImageDimensions(
        top=top_cells,
        left=left_cells,
        height=h_cells,
        width=w_cells,
        scale=scale,
        rotation=0,
        img_transformation=lambda p: Point(p.x / 50, p.y / 50),
    )
    img = Image.new("RGB", (int(w_cells * scale), int(h_cells * scale)), wall_rgb)
    draw = ImageDraw.Draw(img)
    room_map = rooms or {1: (left_mm + 200, top_mm + 200, left_mm + width_mm - 200, top_mm + height_mm - 200)}
    room_objs = {}
    for seg, (rx0, ry0, rx1, ry1) in room_map.items():
        ax, ay = mapviz.to_px(dims, rx0, ry0)
        bx, by = mapviz.to_px(dims, rx1, ry1)
        draw.rectangle([min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)], fill=floor_rgb)
        room_objs[seg] = NS(x0=rx0, y0=ry0, x1=rx1, y1=ry1)
    for ox0, oy0, ox1, oy1 in obstacles_mm:
        ax, ay = mapviz.to_px(dims, ox0, oy0)
        bx, by = mapviz.to_px(dims, ox1, oy1)
        draw.rectangle([min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)], fill=wall_rgb)
    return NS(
        vacuum_position=NS(x=position[0], y=position[1], a=position[2]),
        vacuum_room=next(iter(room_objs), None),
        charger=None,
        rooms=room_objs,
        image=NS(data=img, dimensions=dims),
    )


class Motion(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(robot, "RUN_DIR", home))
        self.enterContext(patch.object(robot, "NAMES_FILE", home / "names"))
        self.enterContext(patch.object(helper.cloud, "settings", return_value=None))
        self.helper = helper.Helper()
        self.r = self.helper.robot
        self.now = 0.0
        self.r.cloud = transport.Scheduler(home / "retry", self.r._eligible, clock=lambda: self.now)
        self.local = True
        self.trace = []
        self.params = []
        self.active = self.peak = 0
        self.reply = ["ok"]
        self.block = self.fail = None
        self.entered, self.release = asyncio.Event(), asyncio.Event()
        self.on_write = None
        self.on_status = None
        self.map_refreshes = 0
        lan = NS(send_command=lambda op, **kw: self.write("lan", op, **kw))
        mqtt = NS(send_command=lambda op, **kw: self.write("mqtt", op, **kw))
        rpc = transport.PacedRpc(self.r.cloud, mqtt, lambda: lan if self.local else None)

        async def refresh_status():
            res = await rpc.send_command(C.GET_STATUS, params=None)
            if self.on_status:
                self.on_status()
            return res

        async def refresh_map():
            self.map_refreshes += 1

        self.md = make_synthetic_map()
        self.r.v1 = NS(
            command=NS(send=lambda op, params: rpc.send_command(op, params=params)),
            status=NS(state_name="idle", error_code_name="none", battery=90,
                      fan_power=None, water_box_mode=None, mop_mode=None,
                      refresh=refresh_status),
            map_content=NS(refresh=refresh_map, map_data=self.md),
            rooms=NS(refresh=AsyncMock(), room_map={1: NS(name="Kitchen")}),
        )

        # Only the robot's manual deadlines use the controlled clock. The test
        # watchdog and the real scheduler keep their own asyncio timeouts.
        self.timers = asyncio.Queue()
        self.deadlines = {}
        loop = self.enterContext(patch.object(robot, "asyncio", wraps=asyncio))
        loop.timeout = self.timeout
        loop.CancelledError = asyncio.CancelledError
        loop.sleep = AsyncMock()  # manual exit before another job

    @asynccontextmanager
    async def timeout(self, delay):
        async with asyncio.timeout(None) as timer:
            self.deadlines[timer] = self.now + delay
            self.timers.put_nowait(delay)
            try:
                yield
            finally:
                del self.deadlines[timer]

    def advance(self, seconds):
        self.now += seconds
        for timer, deadline in self.deadlines.items():
            if self.now >= deadline:
                timer.reschedule(0)

    async def timer(self, expected, *, advance=False):
        delay = await asyncio.wait_for(self.timers.get(), 1)
        self.assertAlmostEqual(delay, expected)
        if advance:
            self.advance(delay)

    async def write(self, route, op, params):
        self.trace.append((route, op))
        self.params.append(params)
        self.active += 1
        self.peak = max(self.active, self.peak)
        try:
            if self.block == op:
                self.entered.set()
                await self.release.wait()
            if self.fail == op:
                raise RoborockException("Lost reply")
            # Like the firmware, report manual mode once driving starts and idle once it ends.
            if op == "app_rc_start":
                self.r.v1.status.state_name = "manual_mode"
            elif op == "app_rc_end" and self.r.v1.status.state_name == "manual_mode":
                self.r.v1.status.state_name = "idle"
            if self.on_write:
                self.on_write(op, params)
            return self.reply
        finally:
            self.active -= 1

    def dispatch(self, cmd, **args):
        return asyncio.create_task(self.helper.dispatch(cmd, args))

    def assertWire(self, *ops, route="lan"):
        self.assertEqual(self.trace, [(route, op) for op in ops])
        self.assertEqual(self.peak, 1)

    async def test_stop_during_startup_and_stale_preflight(self):
        before = self.r.control_generation
        move = self.dispatch("move", speed=0.1)
        await self.timer(robot.RC_WARMUP_S)
        self.assertEqual(await asyncio.wait_for(self.dispatch("stop"), 1), {"stopped": "manual driving ended"})
        with self.assertRaises(robot.MoveInterrupted):
            await move
        self.assertEqual(self.now, 0)
        self.assertFalse(self.r._rc_active)
        self.advance(2)
        await asyncio.sleep(0)
        self.assertWire("app_rc_start", "app_rc_end")
        self.assertGreater(self.r.control_generation, before)
        with self.assertRaises(robot.MoveInterrupted):
            await self.r.move(0.1, control_generation=before)
        self.assertWire("app_rc_start", "app_rc_end")

    async def test_max_burst_and_pending_move_interrupted_then_fresh_move(self):
        move = self.dispatch("move", speed=1, turn=-180, ms=4000)
        await self.timer(robot.RC_WARMUP_S, advance=True)
        await self.timer(3.2)
        queued = self.dispatch("move", speed=0.2)
        await asyncio.sleep(0)
        self.assertFalse(queued.done())
        self.assertEqual(await asyncio.wait_for(self.dispatch("stop"), 1), {"stopped": "manual driving ended"})
        for task in (move, queued):
            with self.assertRaises(robot.MoveInterrupted):
                await task
        self.assertEqual(self.now, robot.RC_WARMUP_S)
        self.advance(4)
        await asyncio.sleep(0)
        self.assertWire("app_rc_start", C.GET_STATUS, "app_rc_move", "app_rc_end")
        self.assertEqual(self.params[2], [{"velocity": 0.3, "omega": -1.571, "duration": 3000, "seqnum": 1}])

        fresh = self.dispatch("move", speed=-1, turn=180, ms=0)
        await self.timer(robot.RC_WARMUP_S, advance=True)
        await self.timer(0.3, advance=True)
        self.assertEqual(await fresh, {"speed_m_s": -0.3, "turn_deg_s": 90, "ms": 100, "robot_reply": ["ok"]})
        self.assertEqual(self.params[-1], [{"velocity": -0.3, "omega": 1.571, "duration": 100, "seqnum": 2}])
        self.assertWire("app_rc_start", C.GET_STATUS, "app_rc_move", "app_rc_end", "app_rc_start", C.GET_STATUS, "app_rc_move")

    async def test_stop_during_move_write_waits_for_one_reply(self):
        self.block = "app_rc_move"
        move = self.dispatch("move", speed=0.1)
        await self.timer(robot.RC_WARMUP_S, advance=True)
        await asyncio.wait_for(self.entered.wait(), 1)
        stop = self.dispatch("stop")
        await asyncio.sleep(0)
        self.assertFalse(stop.done())
        self.assertWire("app_rc_start", C.GET_STATUS, "app_rc_move")
        self.release.set()
        with self.assertRaises(robot.MoveInterrupted):
            await asyncio.wait_for(move, 1)
        await asyncio.wait_for(stop, 1)
        self.assertTrue(self.timers.empty())
        self.assertWire("app_rc_start", C.GET_STATUS, "app_rc_move", "app_rc_end")

    async def test_failed_move_during_stop_is_reported_without_replay(self):
        self.block = self.fail = "app_rc_move"
        move = self.dispatch("move", speed=0.1)
        await self.timer(robot.RC_WARMUP_S, advance=True)
        await asyncio.wait_for(self.entered.wait(), 1)
        stop = self.dispatch("stop")
        await asyncio.sleep(0)
        self.release.set()
        with self.assertRaisesRegex(RuntimeError, "unconfirmed.*Lost reply"):
            await move
        await stop
        self.assertWire("app_rc_start", C.GET_STATUS, "app_rc_move", "app_rc_end")

    async def test_failed_end_is_reported_to_cli_and_not_replayed(self):
        self.r._rc_active = True
        self.fail = "app_rc_end"
        reader = asyncio.StreamReader()
        reader.feed_data(b'{"cmd":"stop"}\n')
        writer = Mock(drain=AsyncMock())
        with self.assertLogs(helper.LOG, "WARNING"):
            await self.helper.handle(reader, writer)
        response = json.loads(writer.write.call_args.args[0])
        self.assertFalse(response["ok"])
        self.assertIn("Lost reply", response["error"])
        with self.assertRaisesRegex(RuntimeError, "unconfirmed"):
            await self.r.dock()
        await self.r.close()
        self.assertWire("app_rc_end")

    async def test_cancelled_clients_during_start_leave_stop_in_control(self):
        self.block = "app_rc_start"
        move = self.dispatch("move", speed=0.1)
        await asyncio.wait_for(self.entered.wait(), 1)
        move.cancel()
        stop = self.dispatch("stop")
        await asyncio.sleep(0)
        stop.cancel()
        await asyncio.sleep(0)
        self.assertEqual(self.active, 1)
        self.release.set()
        for task in (move, stop):
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, 1)
        await asyncio.wait_for(self.r.dock(), 1)
        self.assertWire("app_rc_start", "app_rc_end", "app_charge")
        self.assertFalse(self.r._rc_active)

    async def test_cloud_stop_rejected_during_gap_never_queues_or_replays(self):
        self.local = False
        move = self.dispatch("move", speed=0.1)
        await self.timer(robot.RC_WARMUP_S)
        with self.assertRaisesRegex(RuntimeError, "unconfirmed.*Cloud unavailable"):
            await self.r.stop()
        with self.assertRaises(robot.MoveInterrupted):
            await move
        self.advance(10)
        await asyncio.sleep(0)
        self.assertWire("app_rc_start", route="mqtt")
        with self.assertRaises(robot.MoveInterrupted):
            await self.r.move(0.2)
        await self.r.stop()
        self.assertWire("app_rc_start", "app_rc_end", route="mqtt")

    async def test_nonmanual_stop_still_pauses_on_cloud(self):
        self.local = False
        self.reply = {}
        self.assertEqual(await self.r.stop(), {"stopped": "paused", "robot_reply": {}})
        self.assertWire("app_pause", route="mqtt")

    async def test_close_interrupts_without_motion_and_rejects_late_move(self):
        move = self.dispatch("move", speed=0.1)
        await self.timer(robot.RC_WARMUP_S)
        await asyncio.wait_for(self.r.close(), 1)
        with self.assertRaises(robot.MoveInterrupted):
            await move
        with self.assertRaises(robot.MoveInterrupted):
            await self.r.move(0.2)
        self.assertWire("app_rc_start", "app_rc_end")

    async def test_dock_waits_for_burst_and_exits_manual_first(self):
        move = self.dispatch("move", speed=0.1234)
        await self.timer(robot.RC_WARMUP_S, advance=True)
        await self.timer(1.2)
        dock = self.dispatch("dock")
        await asyncio.sleep(0)
        self.assertTrue(self.r.job_running())
        self.assertWire("app_rc_start", C.GET_STATUS, "app_rc_move")
        self.advance(1.2)
        await asyncio.wait_for(asyncio.gather(move, dock), 1)
        self.assertFalse(self.r._rc_active)
        self.assertTrue(self.r.job_running())
        self.assertWire("app_rc_start", C.GET_STATUS, "app_rc_move", "app_rc_end", "app_charge")

    async def test_stop_preempts_start_queued_behind_another_write(self):
        self.block = "app_charge"
        dock = self.dispatch("dock")
        await asyncio.wait_for(self.entered.wait(), 1)
        queued = self.dispatch("move", speed=0.1)
        stop = self.dispatch("stop")
        await asyncio.sleep(0)
        self.release.set()
        await asyncio.wait_for(asyncio.gather(dock, stop), 1)
        with self.assertRaises(robot.MoveInterrupted):
            await queued
        self.assertWire("app_charge", "app_pause")

    async def test_cancelled_cloud_owner_and_stop_do_not_strand_the_lock(self):
        self.local = False
        self.block = "app_rc_start"
        move = self.dispatch("move", speed=0.1)
        await asyncio.wait_for(self.entered.wait(), 1)
        move.cancel()
        await asyncio.sleep(0)
        self.release.set()
        with self.assertRaises(asyncio.CancelledError):
            await move
        self.advance(2)
        self.block = "app_rc_end"
        self.entered.clear()
        self.release.clear()
        stop = self.dispatch("stop")
        await asyncio.wait_for(self.entered.wait(), 1)
        stop.cancel()
        await asyncio.sleep(0)
        self.assertEqual(self.active, 1)
        self.release.set()
        with self.assertRaises(asyncio.CancelledError):
            await stop
        self.advance(2)
        await asyncio.wait_for(self.r.dock(), 1)
        self.assertWire("app_rc_start", "app_rc_end", "app_charge", route="mqtt")

    async def test_cloud_failure_and_rejected_pause_never_report_success(self):
        self.local = False
        self.fail = "app_pause"
        with self.assertRaisesRegex(RuntimeError, "unconfirmed.*Lost reply"):
            await self.r.stop()
        self.advance(2)
        self.fail = None
        self.reply = ["rejected"]
        with self.assertRaisesRegex(RuntimeError, "unconfirmed"):
            await self.r.stop()
        self.assertWire("app_pause", "app_pause", route="mqtt")

    async def test_stop_before_dock_keeps_fifo_order(self):
        self.r._rc_active = True
        stop = self.dispatch("stop")
        dock = self.dispatch("dock")
        await asyncio.wait_for(asyncio.gather(stop, dock), 1)
        self.assertEqual(stop.result(), {"stopped": "manual driving ended"})
        self.assertWire("app_rc_end", "app_charge")

    async def test_cancelled_startup_invalidates_waiting_move(self):
        move = self.dispatch("move", speed=0.1)
        await self.timer(robot.RC_WARMUP_S)
        queued = self.dispatch("move", speed=0.2)
        await asyncio.sleep(0)
        move.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await move
        with self.assertRaises(robot.MoveInterrupted):
            await asyncio.wait_for(queued, 1)
        await asyncio.wait_for(self.r.stop(), 1)
        self.assertWire("app_rc_start", "app_rc_end")

    async def test_close_waits_for_start_reply_before_manual_exit(self):
        self.block = "app_rc_start"
        move = self.dispatch("move", speed=0.1)
        await asyncio.wait_for(self.entered.wait(), 1)
        close = asyncio.create_task(self.r.close())
        await asyncio.sleep(0)
        self.assertFalse(close.done())
        self.release.set()
        with self.assertRaises(robot.MoveInterrupted):
            await asyncio.wait_for(move, 1)
        await asyncio.wait_for(close, 1)
        self.assertWire("app_rc_start", "app_rc_end")

    async def test_failed_start_invalidates_waiting_move_without_replay(self):
        self.block = self.fail = "app_rc_start"
        move = self.dispatch("move", speed=0.1)
        await asyncio.wait_for(self.entered.wait(), 1)
        queued = self.dispatch("move", speed=0.2)
        await asyncio.sleep(0)
        self.release.set()
        with self.assertRaisesRegex(RuntimeError, "unconfirmed.*Lost reply"):
            await move
        with self.assertRaises(robot.MoveInterrupted):
            await queued
        self.assertWire("app_rc_start")
        self.assertTrue(self.timers.empty())

    # ---- paused-job teardown, cancel, approach, vantage-points -----------
    async def test_paused_job_teardown_before_clean_zone_clean_here_and_go_to(self):
        def on_write(op, params):
            if op == "app_stop":
                self.r.v1.status.state_name = "idle"

        self.on_write = on_write
        self.r.v1.status.state_name = "paused"
        res = await self.dispatch("clean-zone", zone=[0, 0, 1000, 1000], repeats=1)
        self.assertEqual(res["zone"], [0, 0, 1000, 1000])
        self.assertWire(C.GET_STATUS, "app_stop", C.GET_STATUS, "app_zoned_clean")

        self.trace.clear()
        self.params.clear()
        self.r.v1.status.state_name = "paused"
        await self.dispatch("clean-here", size=800, repeats=1)
        self.assertWire(C.GET_STATUS, "app_stop", C.GET_STATUS, "app_zoned_clean")

        self.trace.clear()
        self.params.clear()
        self.r.v1.status.state_name = "paused"
        await self.dispatch("go-to", x=1500, y=500)
        self.assertWire(C.GET_STATUS, "app_stop", C.GET_STATUS, "app_goto_target")

        self.trace.clear()
        self.params.clear()
        self.r.v1.status.state_name = "paused"
        await self.dispatch("spot")
        self.assertWire(C.GET_STATUS, "app_stop", C.GET_STATUS, "app_spot")

        self.trace.clear()
        self.params.clear()
        self.r.v1.status.state_name = "paused"
        await self.dispatch("clean-room", room="Kitchen", repeats=1)
        self.assertWire(C.GET_STATUS, "app_stop", C.GET_STATUS, "app_segment_clean")

    async def test_paused_job_teardown_polls_until_idle_with_controlled_clock(self):
        polls = 0

        def on_status():
            nonlocal polls
            polls += 1
            if polls >= 3:
                self.r.v1.status.state_name = "idle"

        self.on_status = on_status
        self.r.v1.status.state_name = "paused"
        task = self.dispatch("clean-zone", zone=[0, 0, 1000, 1000], repeats=1)
        await self.timer(robot.JOB_TEARDOWN_TIMEOUT_S)
        await self.timer(robot.JOB_TEARDOWN_POLL_S, advance=True)
        await asyncio.wait_for(task, 1)
        self.assertWire(C.GET_STATUS, "app_stop", C.GET_STATUS, C.GET_STATUS, "app_zoned_clean")

    async def test_paused_job_teardown_fails_closed_on_stop_error_timeout_and_cloud_busy(self):
        # 1. app_stop lost reply -> raises and sends zero app_zoned_clean
        self.r.v1.status.state_name = "paused"
        self.fail = "app_stop"
        with self.assertRaises(RoborockException):
            await self.dispatch("clean-zone", zone=[0, 0, 1000, 1000])
        self.assertNotIn("app_zoned_clean", [op for _, op in self.trace])
        self.fail = None

        # 2. app_stop rejected reply -> raises and sends zero app_zoned_clean
        self.trace.clear()
        self.reply = ["rejected"]
        with self.assertRaisesRegex(RuntimeError, "app_stop unconfirmed"):
            await self.dispatch("clean-zone", zone=[0, 0, 1000, 1000])
        self.assertNotIn("app_zoned_clean", [op for _, op in self.trace])
        self.reply = ["ok"]

        # 3. status stays paused past timeout -> raises and sends zero app_zoned_clean
        self.trace.clear()
        task = self.dispatch("clean-zone", zone=[0, 0, 1000, 1000])
        await self.timer(robot.JOB_TEARDOWN_TIMEOUT_S)
        await self.timer(robot.JOB_TEARDOWN_POLL_S)
        self.advance(robot.JOB_TEARDOWN_TIMEOUT_S)
        with self.assertRaisesRegex(RuntimeError, "clean state after app_stop"):
            await asyncio.wait_for(task, 1)
        self.assertNotIn("app_zoned_clean", [op for _, op in self.trace])

        # 4. CloudBusy on app_stop (LAN down, cloud cooling down) -> raises CloudBusy, zero app_zoned_clean
        self.trace.clear()
        self.local = False
        self.r.cloud._until = self.now + 60
        with self.assertRaises(transport.CloudBusy):
            await self.dispatch("clean-zone", zone=[0, 0, 1000, 1000])
        self.assertEqual(self.trace, [])

        # 5. CloudBusy on post-stop status refresh -> raises CloudBusy, zero app_zoned_clean
        self.trace.clear()
        self.r.cloud._until = 0.0
        self.local = True

        def trigger_cloud_busy(op, params):
            if op == "app_stop":
                self.local = False
                self.r.cloud._until = self.now + 60

        self.on_write = trigger_cloud_busy
        with self.assertRaises(transport.CloudBusy):
            await self.dispatch("clean-zone", zone=[0, 0, 1000, 1000])
        self.assertNotIn("app_zoned_clean", [op for _, op in self.trace])

    async def test_cancel_while_paused_cleaning_and_manual_never_docks(self):
        def on_write(op, params):
            if op == "app_stop":
                self.r.v1.status.state_name = "idle"

        self.on_write = on_write

        # Paused job
        self.r.v1.status.state_name = "paused"
        res = await self.dispatch("cancel")
        self.assertEqual(res["cancelled"], True)
        self.assertEqual(res["state"], "idle")
        self.assertWire("app_stop", C.GET_STATUS)
        self.assertNotIn("app_charge", [op for _, op in self.trace])

        # Cleaning job
        self.trace.clear()
        self.r.v1.status.state_name = "cleaning"
        res = await self.dispatch("cancel")
        self.assertEqual(res["cancelled"], True)
        self.assertEqual(res["state"], "idle")
        self.assertWire("app_stop", C.GET_STATUS)
        self.assertNotIn("app_charge", [op for _, op in self.trace])

        # Active manual mode + paused job
        self.trace.clear()
        self.r._rc_active = True
        self.r.v1.status.state_name = "paused"
        res = await self.dispatch("cancel")
        self.assertFalse(self.r._rc_active)
        self.assertEqual(res["cancelled"], True)
        self.assertEqual(res["state"], "idle")
        self.assertWire("app_rc_end", "app_stop", C.GET_STATUS)
        self.assertNotIn("app_charge", [op for _, op in self.trace])

    async def test_approach_single_glide_open_floor_and_obstacle_detour(self):
        # Open floor from (0, 0) to (3000, 0) with stop_at_mm=1000 -> one glide to (2000, 0)
        self.md = make_synthetic_map(
            width_mm=6000, height_mm=4000, left_mm=-1000, top_mm=-2000,
            rooms={1: (-800, -1800, 4800, 1800)}, position=(0, 0, 0),
        )
        self.r.v1.map_content.map_data = self.md
        dest = []

        def on_write(op, params):
            if op == "app_goto_target":
                dest.append(tuple(params))
                self.r.v1.status.state_name = "going_to_target"

        self.on_write = on_write
        task = self.dispatch("approach", x=3000, y=0, stop_at_mm=1000)
        await self.timer(robot.APPROACH_HOP_TIMEOUT_S)
        await self.timer(robot.APPROACH_POLL_S)
        self.assertEqual(dest, [(2000, 0)])
        self.md.vacuum_position = NS(x=2000, y=0, a=0)
        self.r.v1.status.state_name = "idle"
        self.advance(robot.APPROACH_POLL_S)
        res = await asyncio.wait_for(task, 1)
        self.assertTrue(res["arrived_standoff"])
        self.assertEqual(res["hops_executed"], 1)
        self.assertEqual(res["remaining_mm"], 1000)
        self.assertEqual(res["standoff"], {"x": 2000, "y": 0})
        self.assertTrue(res["map_fresh"])
        self.assertEqual([op for _, op in self.trace].count("app_goto_target"), 1)
        self.assertEqual(self.map_refreshes, 2)

        # Now put an obstacle directly at (2000, 0) -> must pick adjacent clear angle on ~1000 mm ring
        self.trace.clear()
        self.params.clear()
        dest.clear()
        self.map_refreshes = 0
        self.md = make_synthetic_map(
            width_mm=6000, height_mm=4000, left_mm=-1000, top_mm=-2000,
            rooms={1: (-800, -1800, 4800, 1800)},
            obstacles_mm=[(1800, -250, 2200, 250)],
            position=(0, 0, 0),
        )
        self.r.v1.map_content.map_data = self.md
        task = self.dispatch("approach", x=3000, y=0, stop_at_mm=1000)
        await self.timer(robot.APPROACH_HOP_TIMEOUT_S)
        await self.timer(robot.APPROACH_POLL_S)
        self.assertEqual(len(dest), 1)
        sx, sy = dest[0]
        self.assertNotEqual((sx, sy), (2000, 0))
        self.assertAlmostEqual(math.hypot(3000 - sx, 0 - sy), 1000, delta=30)
        dims = self.md.image.dimensions
        px = self.md.image.data.convert("RGB").load()
        u, v = mapviz.to_px(dims, sx, sy)
        self.assertTrue(mapviz._is_floor(px[int(round(u)), int(round(v))]))
        self.md.vacuum_position = NS(x=sx, y=sy, a=15)
        self.r.v1.status.state_name = "idle"
        self.advance(robot.APPROACH_POLL_S)
        res = await asyncio.wait_for(task, 1)
        self.assertTrue(res["arrived_standoff"])
        self.assertEqual(res["hops_executed"], 1)
        self.assertTrue(res["map_fresh"])
        self.assertEqual([op for _, op in self.trace].count("app_goto_target"), 1)

    async def test_approach_stepped_mode_without_overshoot(self):
        self.md = make_synthetic_map(
            width_mm=6000, height_mm=4000, left_mm=-1000, top_mm=-2000,
            rooms={1: (-800, -1800, 4800, 1800)}, position=(0, 0, 0),
        )
        self.r.v1.map_content.map_data = self.md
        waypoints = []

        def on_write(op, params):
            if op == "app_goto_target":
                waypoints.append(tuple(params))
                self.r.v1.status.state_name = "going_to_target"

        self.on_write = on_write
        task = self.dispatch("approach", x=3000, y=0, stop_at_mm=1000, step_mm=800, max_hops=12)
        for expected_wp in ((800, 0), (1600, 0), (2000, 0)):
            await self.timer(robot.APPROACH_HOP_TIMEOUT_S)
            await self.timer(robot.APPROACH_POLL_S)
            self.assertEqual(waypoints[-1], expected_wp)
            self.md.vacuum_position = NS(x=expected_wp[0], y=expected_wp[1], a=0)
            self.r.v1.status.state_name = "idle"
            self.advance(robot.APPROACH_POLL_S)
        res = await asyncio.wait_for(task, 1)
        self.assertTrue(res["arrived_standoff"])
        self.assertEqual(res["hops_executed"], 3)
        self.assertEqual(res["remaining_mm"], 1000)
        self.assertTrue(res["map_fresh"])
        self.assertEqual(waypoints, [(800, 0), (1600, 0), (2000, 0)])

    async def test_approach_already_within_standoff_and_mid_glide_stop_interruption(self):
        # 1. Already within standoff -> zero app_goto_target writes
        self.md = make_synthetic_map(
            width_mm=6000, height_mm=4000, left_mm=-1000, top_mm=-2000,
            rooms={1: (-800, -1800, 4800, 1800)}, position=(2200, 0, 0),
        )
        self.r.v1.map_content.map_data = self.md
        res = await self.dispatch("approach", x=3000, y=0, stop_at_mm=1000)
        self.assertTrue(res["arrived_standoff"])
        self.assertEqual(res["hops_executed"], 0)
        self.assertEqual(res["remaining_mm"], 800)
        self.assertTrue(res["map_fresh"])
        self.assertNotIn("app_goto_target", [op for _, op in self.trace])

        # 2. Concurrent stop mid-approach -> immediate interrupt, sends app_pause, zero further goto
        self.trace.clear()
        self.md.vacuum_position = NS(x=0, y=0, a=0)

        def on_write(op, params):
            if op == "app_goto_target":
                self.r.v1.status.state_name = "going_to_target"
            elif op == "app_pause":
                self.r.v1.status.state_name = "paused"

        self.on_write = on_write
        approach = self.dispatch("approach", x=3000, y=0, stop_at_mm=1000, step_mm=800)
        await self.timer(robot.APPROACH_HOP_TIMEOUT_S)
        await self.timer(robot.APPROACH_POLL_S)
        stop_res = await asyncio.wait_for(self.dispatch("stop"), 1)
        self.assertEqual(stop_res["stopped"], "paused")
        with self.assertRaises(robot.MoveInterrupted):
            await asyncio.wait_for(approach, 1)
        ops = [op for _, op in self.trace]
        self.assertEqual(ops.count("app_goto_target"), 1)
        self.assertIn("app_pause", ops)
        self.assertGreater(ops.index("app_pause"), ops.index("app_goto_target"))

        # 3. Concurrent cancel mid-approach -> immediate interrupt, sends app_stop, zero further goto
        self.trace.clear()
        self.r.v1.status.state_name = "idle"
        self.md.vacuum_position = NS(x=0, y=0, a=0)

        def on_write_cancel(op, params):
            if op == "app_goto_target":
                self.r.v1.status.state_name = "going_to_target"
            elif op == "app_stop":
                self.r.v1.status.state_name = "idle"

        self.on_write = on_write_cancel
        approach = self.dispatch("approach", x=3000, y=0, stop_at_mm=1000)
        await self.timer(robot.APPROACH_HOP_TIMEOUT_S)
        await self.timer(robot.APPROACH_POLL_S)
        cancel_res = await asyncio.wait_for(self.dispatch("cancel"), 1)
        self.assertTrue(cancel_res["cancelled"])
        self.assertEqual(cancel_res["state"], "idle")
        with self.assertRaises(robot.MoveInterrupted):
            await asyncio.wait_for(approach, 1)
        ops = [op for _, op in self.trace]
        self.assertEqual(ops.count("app_goto_target"), 1)
        self.assertIn("app_stop", ops)
        self.assertGreater(ops.index("app_stop"), ops.index("app_goto_target"))

    async def test_approach_from_paused_tears_down_before_glide_and_supports_room(self):
        self.md = make_synthetic_map(
            width_mm=6000, height_mm=4000, left_mm=-1000, top_mm=-2000,
            rooms={1: (1500, -1000, 4500, 1000)}, position=(0, 0, 0),
        )
        self.r.v1.map_content.map_data = self.md
        self.r.v1.status.state_name = "paused"
        sent = []

        def on_write(op, params):
            if op == "app_stop":
                self.r.v1.status.state_name = "idle"
            elif op == "app_goto_target":
                sent.append(tuple(params))
                self.r.v1.status.state_name = "going_to_target"

        self.on_write = on_write
        task = self.dispatch("approach", room="Kitchen", stop_at_mm=1000)
        await self.timer(robot.JOB_TEARDOWN_TIMEOUT_S)
        await self.timer(robot.APPROACH_HOP_TIMEOUT_S)
        await self.timer(robot.APPROACH_POLL_S)
        self.assertEqual(len(sent), 1)
        self.md.vacuum_position = NS(x=sent[0][0], y=sent[0][1], a=0)
        self.r.v1.status.state_name = "idle"
        self.advance(robot.APPROACH_POLL_S)
        res = await asyncio.wait_for(task, 1)
        self.assertTrue(res["arrived_standoff"])
        self.assertEqual(res["hops_executed"], 1)
        self.assertTrue(res["map_fresh"])
        ops = [op for _, op in self.trace]
        self.assertIn("app_stop", ops)
        self.assertLess(ops.index("app_stop"), ops.index("app_goto_target"))

    async def test_approach_validates_bounds(self):
        for bad in (
            {"x": 3000, "y": 0, "stop_at_mm": 200},
            {"x": 3000, "y": 0, "stop_at_mm": 3000},
            {"x": 3000, "y": 0, "stop_at_mm": 1000, "step_mm": 100},
            {"x": 3000, "y": 0, "stop_at_mm": 1000, "step_mm": 2500},
            {"x": 3000, "y": 0, "stop_at_mm": 1000, "step_mm": 500, "max_hops": 0},
            {"x": 3000, "y": 0, "stop_at_mm": 1000, "step_mm": 500, "max_hops": 30},
            {"stop_at_mm": 1000},
        ):
            with self.assertRaises(ValueError):
                await self.dispatch("approach", **bad)
        self.assertEqual(self.trace, [])

    async def test_vantage_points_kitchen_with_central_island(self):
        # 5000x4000 mm Kitchen [0..5000] x [0..4000] with central island [1800..3200] x [1500..2500]
        island = (1800, 1500, 3200, 2500)
        self.md = make_synthetic_map(
            width_mm=6000, height_mm=5000, left_mm=-500, top_mm=-500,
            rooms={1: (0, 0, 5000, 4000)},
            obstacles_mm=[island],
            position=(500, 500, 0),
        )
        self.r.v1.map_content.map_data = self.md
        res = await self.dispatch("vantage-points", room="Kitchen", max_points=3)
        pts = res["points"]
        self.assertEqual(res["room"], "Kitchen")
        self.assertEqual(len(pts), 3)
        dims = self.md.image.dimensions
        px = self.md.image.data.convert("RGB").load()
        for pt in pts:
            x, y = pt["x"], pt["y"]
            # Inside kitchen and clear of outer walls
            self.assertGreaterEqual(x, 250)
            self.assertLessEqual(x, 4750)
            self.assertGreaterEqual(y, 250)
            self.assertLessEqual(y, 3750)
            # Strictly outside the central island + clearance buffer
            in_island = (island[0] - 200 <= x <= island[2] + 200 and island[1] - 200 <= y <= island[3] + 200)
            self.assertFalse(in_island, f"Point {pt} too close to central island")
            u, v = mapviz.to_px(dims, x, y)
            self.assertTrue(mapviz._is_floor(px[int(round(u)), int(round(v))]))
            self.assertGreaterEqual(pt["clearance_mm"], 250)
        # All pairs well spaced (>= 1800 mm)
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                dist = math.hypot(pts[i]["x"] - pts[j]["x"], pts[i]["y"] - pts[j]["y"])
                self.assertGreaterEqual(dist, 1800)
        # Spans distinct sides of the island (both left and right of island center x=2500)
        self.assertTrue(any(p["x"] < 1800 for p in pts))
        self.assertTrue(any(p["x"] > 3200 for p in pts))

        # Small room where geometry cannot fit a second point >= 1800 mm away -> returns 1 point cleanly
        self.md = make_synthetic_map(
            width_mm=2000, height_mm=2000, left_mm=-400, top_mm=-400,
            rooms={1: (0, 0, 1200, 1200)}, position=(600, 600, 0),
        )
        self.r.v1.map_content.map_data = self.md
        small = await self.dispatch("vantage-points", room="Kitchen", max_points=3, min_spacing_mm=1800)
        self.assertEqual(len(small["points"]), 1)
        self.assertGreaterEqual(small["points"][0]["clearance_mm"], 250)


    # ---- manual-mode warm-up (Qrevo Edge 3 Pro ignores app_rc_move for ~5 s) ----
    async def test_cold_start_waits_for_warmup_and_manual_mode_then_warm_bursts_skip_it(self):
        move = self.dispatch("move", speed=0.1, ms=500)
        await self.timer(robot.RC_WARMUP_S)
        await asyncio.sleep(0)
        # Nothing moves and nothing is read before the warm-up floor elapses.
        self.assertWire("app_rc_start")
        self.advance(robot.RC_WARMUP_S)
        await self.timer(0.7, advance=True)
        await asyncio.wait_for(move, 1)
        self.assertWire("app_rc_start", C.GET_STATUS, "app_rc_move")

        # Back-to-back burst while manual mode is active: no warm-up and no status read.
        again = self.dispatch("move", speed=0.1, ms=500)
        await self.timer(0.7, advance=True)
        await asyncio.wait_for(again, 1)
        self.assertWire("app_rc_start", C.GET_STATUS, "app_rc_move", "app_rc_move")
        self.assertEqual(self.now, robot.RC_WARMUP_S + 1.4)

    async def test_warmup_polls_until_firmware_reports_manual_mode(self):
        polls = 0

        def on_write(op, params):
            if op == "app_rc_start":
                self.r.v1.status.state_name = "idle"  # status lags behind the accepted start

        def on_status():
            nonlocal polls
            polls += 1
            if polls >= 3:
                self.r.v1.status.state_name = "manual_mode"

        self.on_write, self.on_status = on_write, on_status
        move = self.dispatch("move", speed=0.1, ms=500)
        await self.timer(robot.RC_WARMUP_S, advance=True)
        await self.timer(robot.RC_READY_POLL_S, advance=True)
        await self.timer(robot.RC_READY_POLL_S, advance=True)
        await self.timer(0.7, advance=True)
        await asyncio.wait_for(move, 1)
        self.assertWire("app_rc_start", C.GET_STATUS, C.GET_STATUS, C.GET_STATUS, "app_rc_move")

    async def test_warmup_is_bounded_when_manual_mode_is_never_reported(self):
        def on_write(op, params):
            if op == "app_rc_start":
                self.r.v1.status.state_name = "idle"  # older firmware never reports manual_mode

        self.on_write = on_write
        move = self.dispatch("move", speed=0.1, ms=500)
        await self.timer(robot.RC_WARMUP_S, advance=True)
        polls = 1 + math.ceil((robot.RC_READY_TIMEOUT_S - robot.RC_WARMUP_S) / robot.RC_READY_POLL_S)
        for _ in range(polls - 1):
            await self.timer(robot.RC_READY_POLL_S, advance=True)
        await self.timer(0.7, advance=True)
        await asyncio.wait_for(move, 1)
        self.assertWire("app_rc_start", *([C.GET_STATUS] * polls), "app_rc_move")
        self.assertAlmostEqual(self.now - 0.7, robot.RC_READY_TIMEOUT_S)

    async def test_stop_during_readiness_poll_interrupts_without_motion(self):
        def on_write(op, params):
            if op == "app_rc_start":
                self.r.v1.status.state_name = "idle"

        self.on_write = on_write
        move = self.dispatch("move", speed=0.1)
        await self.timer(robot.RC_WARMUP_S, advance=True)
        await self.timer(robot.RC_READY_POLL_S)
        self.assertEqual(await asyncio.wait_for(self.dispatch("stop"), 1), {"stopped": "manual driving ended"})
        with self.assertRaises(robot.MoveInterrupted):
            await asyncio.wait_for(move, 1)
        self.assertFalse(self.r._rc_active)
        self.assertWire("app_rc_start", C.GET_STATUS, "app_rc_end")

    # ---- cancel waits for the firmware to settle -------------------------
    async def test_cancel_polls_until_firmware_settles_to_idle(self):
        polls = 0

        def on_status():
            nonlocal polls
            polls += 1
            if polls >= 2:
                self.r.v1.status.state_name = "idle"  # firmware settles ~1-2 s after app_stop

        self.on_status = on_status
        self.r.v1.status.state_name = "going_to_target"
        task = self.dispatch("cancel")
        await self.timer(robot.JOB_TEARDOWN_TIMEOUT_S)
        await self.timer(robot.JOB_TEARDOWN_POLL_S, advance=True)
        res = await asyncio.wait_for(task, 1)
        self.assertEqual(res, {"cancelled": True, "state": "idle", "robot_reply": ["ok"]})
        self.assertWire("app_stop", C.GET_STATUS, C.GET_STATUS)
        self.assertFalse(self.r.job_running())

    async def test_cancel_reports_false_when_still_active_after_timeout_and_never_docks(self):
        self.r.v1.status.state_name = "going_to_target"
        task = self.dispatch("cancel")
        await self.timer(robot.JOB_TEARDOWN_TIMEOUT_S)
        await self.timer(robot.JOB_TEARDOWN_POLL_S)
        self.advance(robot.JOB_TEARDOWN_TIMEOUT_S)
        res = await asyncio.wait_for(task, 1)
        self.assertEqual(res, {"cancelled": False, "state": "going_to_target", "robot_reply": ["ok"]})
        ops = [op for _, op in self.trace]
        self.assertEqual(ops[0], "app_stop")
        self.assertTrue(set(ops[1:]) <= {C.GET_STATUS})
        self.assertNotIn("app_charge", ops)

    async def test_cancel_keeps_polling_through_cloud_busy_and_reports_false(self):
        def on_write(op, params):
            if op == "app_stop":
                self.local = False  # LAN drops; the cloud is cooling down
                self.r.cloud._until = self.now + 60

        self.on_write = on_write
        self.r.v1.status.state_name = "paused"
        task = self.dispatch("cancel")
        await self.timer(robot.JOB_TEARDOWN_TIMEOUT_S)
        await self.timer(robot.JOB_TEARDOWN_POLL_S)
        self.advance(robot.JOB_TEARDOWN_TIMEOUT_S)
        res = await asyncio.wait_for(task, 1)
        # The stale "paused" reading is never mistaken for a confirmed clean state.
        self.assertEqual(res, {"cancelled": False, "state": "paused", "robot_reply": ["ok"]})
        self.assertWire("app_stop")


class CliTests(unittest.TestCase):
    def test_cli_unknown_command_reports_clean_upgrade_error(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        auth = home / "auth.json"
        auth.write_text("{}")
        self.enterContext(patch.object(config, "AUTH_FILE", auth))
        self.enterContext(patch.object(cli, "_helper_alive", return_value=True))
        self.enterContext(
            patch.object(
                cli,
                "_request",
                AsyncMock(return_value={"ok": False, "error": "ValueError: Unknown command: approach"}),
            )
        )
        buf = io.StringIO()
        with redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
            cli.call("approach", x=3000, y=0)
        self.assertEqual(cm.exception.code, 1)
        payload = json.loads(buf.getvalue())
        self.assertIn("does not support 'approach'", payload["error"])
        self.assertIn("roborock-agent quit", payload["error"])

    def test_cli_parses_cancel_approach_and_vantage_points(self):
        calls = []
        self.enterContext(patch.object(cli, "call", side_effect=lambda cmd, **kw: calls.append((cmd, kw))))
        for argv in (
            ["roborock-agent", "cancel"],
            ["roborock-agent", "approach", "--x", "3000", "--y", "0", "--stop-at-mm", "1000"],
            ["roborock-agent", "approach", "--room", "Kitchen", "--step-mm", "800", "--max-hops", "5"],
            ["roborock-agent", "vantage-points", "--room", "Kitchen", "--max-points", "3"],
        ):
            with patch("sys.argv", argv):
                cli._main()
        self.assertEqual(calls, [
            ("cancel", {}),
            ("approach", {"room": None, "x": 3000, "y": 0, "stop_at_mm": 1000, "step_mm": None, "max_hops": 12}),
            ("approach", {"room": "Kitchen", "x": None, "y": None, "stop_at_mm": 1000, "step_mm": 800, "max_hops": 5}),
            ("vantage-points", {"room": "Kitchen", "max_points": 3, "min_spacing_mm": 1800}),
        ])
