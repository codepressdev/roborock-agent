"""Manual commands through the helper, with held timers and fake LAN and MQTT writes."""

import asyncio
import json
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

from roborock.exceptions import RoborockException

from roborock_agent import helper, robot, transport


class Motion(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(robot, "RUN_DIR", home))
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
        lan = NS(send_command=lambda op, **kw: self.write("lan", op, **kw))
        mqtt = NS(send_command=lambda op, **kw: self.write("mqtt", op, **kw))
        rpc = transport.PacedRpc(self.r.cloud, mqtt, lambda: lan if self.local else None)
        self.r.v1 = NS(command=NS(send=lambda op, params: rpc.send_command(op, params=params)),
                       status=NS(state_name="idle"))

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
        await self.timer(1)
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
        await self.timer(1, advance=True)
        await self.timer(3.2)
        queued = self.dispatch("move", speed=0.2)
        await asyncio.sleep(0)
        self.assertFalse(queued.done())
        self.assertEqual(await asyncio.wait_for(self.dispatch("stop"), 1), {"stopped": "manual driving ended"})
        for task in (move, queued):
            with self.assertRaises(robot.MoveInterrupted):
                await task
        self.assertEqual(self.now, 1)
        self.advance(4)
        await asyncio.sleep(0)
        self.assertWire("app_rc_start", "app_rc_move", "app_rc_end")
        self.assertEqual(self.params[1], [{"velocity": 0.3, "omega": -1.571, "duration": 3000, "seqnum": 1}])

        fresh = self.dispatch("move", speed=-1, turn=180, ms=0)
        await self.timer(1, advance=True)
        await self.timer(0.3, advance=True)
        self.assertEqual(await fresh, {"speed_m_s": -0.3, "turn_deg_s": 90, "ms": 100, "robot_reply": ["ok"]})
        self.assertEqual(self.params[-1], [{"velocity": -0.3, "omega": 1.571, "duration": 100, "seqnum": 2}])
        self.assertWire("app_rc_start", "app_rc_move", "app_rc_end", "app_rc_start", "app_rc_move")

    async def test_stop_during_move_write_waits_for_one_reply(self):
        self.block = "app_rc_move"
        move = self.dispatch("move", speed=0.1)
        await self.timer(1, advance=True)
        await asyncio.wait_for(self.entered.wait(), 1)
        stop = self.dispatch("stop")
        await asyncio.sleep(0)
        self.assertFalse(stop.done())
        self.assertWire("app_rc_start", "app_rc_move")
        self.release.set()
        with self.assertRaises(robot.MoveInterrupted):
            await asyncio.wait_for(move, 1)
        await asyncio.wait_for(stop, 1)
        self.assertTrue(self.timers.empty())
        self.assertWire("app_rc_start", "app_rc_move", "app_rc_end")

    async def test_failed_move_during_stop_is_reported_without_replay(self):
        self.block = self.fail = "app_rc_move"
        move = self.dispatch("move", speed=0.1)
        await self.timer(1, advance=True)
        await asyncio.wait_for(self.entered.wait(), 1)
        stop = self.dispatch("stop")
        await asyncio.sleep(0)
        self.release.set()
        with self.assertRaisesRegex(RuntimeError, "unconfirmed.*Lost reply"):
            await move
        await stop
        self.assertWire("app_rc_start", "app_rc_move", "app_rc_end")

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
        await self.timer(1)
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
        await self.timer(1)
        await asyncio.wait_for(self.r.close(), 1)
        with self.assertRaises(robot.MoveInterrupted):
            await move
        with self.assertRaises(robot.MoveInterrupted):
            await self.r.move(0.2)
        self.assertWire("app_rc_start", "app_rc_end")

    async def test_dock_waits_for_burst_and_exits_manual_first(self):
        move = self.dispatch("move", speed=0.1234)
        await self.timer(1, advance=True)
        await self.timer(1.2)
        dock = self.dispatch("dock")
        await asyncio.sleep(0)
        self.assertTrue(self.r.job_running())
        self.assertWire("app_rc_start", "app_rc_move")
        self.advance(1.2)
        await asyncio.wait_for(asyncio.gather(move, dock), 1)
        self.assertFalse(self.r._rc_active)
        self.assertTrue(self.r.job_running())
        self.assertWire("app_rc_start", "app_rc_move", "app_rc_end", "app_charge")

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
        await self.timer(1)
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
