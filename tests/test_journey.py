"""Offline tool-use rehearsal. Run with python -m unittest discover -s tests -p test_journey.py -v."""

import asyncio
import json
import os
import random
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

from av import VideoFrame
from PIL import Image, ImageDraw

from roborock_agent import cloud, config, helper, robot

# Fail closed even if the test server disappears. Never fork a helper.
CLI = """
from roborock_agent import cli
def forbidden():
    raise AssertionError("no helper launch in rehearsal")
cli._start_helper = forbidden
cli.main()
"""


class Scene:
    """Simulate a doorway, a passing gold sign and a red chair on a varying side."""

    def __init__(self):
        self.wire = []
        self.side = random.choice([1, -1])
        self.offset = random.randint(120, 180)
        self.wall = random.randint(150, 220)
        self.travel = None
        self.mode = "normal"
        self.phase = 0
        self.status = NS(state_name="idle", error_code_name="none", battery=90, fan_power=None,
                         water_box_mode=None, mop_mode=None, refresh=AsyncMock())

    async def send(self, cmd, params):
        self.wire.append(cmd)
        if cmd == "app_goto_target":
            self.travel = time.monotonic()
            self.status.state_name = "going_to_target"
        elif cmd == "app_pause":
            self.status.state_name = "idle"
            self.travel = None
        elif cmd == "app_rc_start":
            self.status.state_name = "manual_mode"
        elif cmd == "app_rc_move":
            p = params[0]
            self.wire[-1] += f"({p['velocity']},{p['omega']},{p['duration']})"
            if self.mode == "normal":
                if p["omega"] * self.side > 0:
                    self.phase = 1
                elif p["velocity"] > 0 and self.phase == 1:
                    self.phase = 2
        elif cmd == "app_rc_end":
            self.status.state_name = "idle"
        return ["ok"]

    async def recv(self):
        await asyncio.sleep(1 / 12)
        im = Image.new("RGB", (480, 270), (125, self.wall, 220))
        if self.mode != "blank":
            draw = ImageDraw.Draw(im)
            draw.rectangle((0, 170, 479, 269), fill=(108, 93, 78))
            x = 230 if not self.phase else 40
            draw.rectangle((x, 25, x + 100, 170), fill=(48, 60, 65))
            draw.rectangle((x+8, 33, x+92, 168), fill=(103, 131, 149))
            if self.travel and .15 < time.monotonic() - self.travel < 1.4:
                draw.polygon(((190, 30), (227, 68), (190, 106), (153, 68)), "gold")
            cx = 240 if self.phase else 240 - self.side * self.offset
            size = 34 if self.phase < 2 else 75
            top = 150 - size
            draw.rounded_rectangle((cx-size, top-size, cx+size, 150), 10, fill="firebrick")
            draw.rectangle((cx-size-6, 150, cx+size+6, 165), fill="red")
            for leg in (cx-size, cx+size):
                draw.rectangle((leg-3, 165, leg+3, 195), fill="#31201a")
            draw.rectangle((0, 240, int(time.monotonic()*10) % 40, 245), "white")
        return VideoFrame.from_image(im)


def read_image(path):
    """One file read. Only pixels enter the decision, never scene state or JSON hints."""
    with Image.open(path) as im:
        im.load()
        assert im.format == "JPEG"
        cells = []
        for y in range(0, im.height, 308):
            for x in range(0, im.width, 480):
                tile = im.crop((x, y, x+480, y+270)).resize((96, 54))
                red = []
                gold = 0
                for row in range(54):
                    for col in range(96):
                        r, g, b = tile.getpixel((col, row))
                        if r > 140 and r > g*2 and r > b*2:
                            red.append(col)
                        if r > 210 and g > 165 and b < 60:
                            gold += 1
                if red or im.width == 480:
                    cells.append((sum(red)/len(red) if red else None, len(red), gold > 15))
        return cells


class Journey(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="")))
        # The CLI child resolves its home, so serve on the socket path it will compute.
        socket = config.socket_path(config.resolve_home(self.home))
        for attr, value in (("OUT_DIR", self.home / "out"), ("SOCKET", socket)):
            self.enterContext(patch.object(config, attr, value))
        self.enterContext(patch.object(robot, "RUN_DIR", self.home / "run"))
        self.enterContext(patch.object(robot, "NAMES_FILE", self.home / "names"))
        self.enterContext(patch.object(cloud, "settings", return_value=None))
        # Compress only the job grace for the journey. Full grace is tested separately.
        self.enterContext(patch.object(robot, "JOB_GRACE_S", 1))
        # Likewise the cold manual-mode warm-up (the full 5 s is tested in test_motion).
        self.enterContext(patch.object(robot, "RC_WARMUP_S", 1.0))
        (self.home / "run").mkdir()
        config.ensure_socket_dir(config.SOCKET.parent)
        config.SOCKET.unlink(missing_ok=True)
        self.addCleanup(config.SOCKET.unlink, missing_ok=True)
        config.OUT_DIR.mkdir()
        (self.home / "auth.json").write_text("{}")
        self.helper = helper.Helper()
        self.r = self.helper.robot
        self.scene = Scene()
        self.cam = self.r.camera = robot.Camera(NS(stop_preview=AsyncMock()))
        self.cam.open = AsyncMock(side_effect=self.preview)
        self.r.v1 = NS(status=self.scene.status, command=NS(send=self.scene.send),
                       map_content=NS(refresh=AsyncMock(), map_data=NS(rooms={1: None}, vacuum_position=None)),
                       rooms=NS(refresh=AsyncMock(), room_map={1: NS(name="Hall")}))
        self.r._room_target = lambda *_: (1, 1)  # private simulated navigation target
        self.server = await asyncio.start_unix_server(self.helper.handle, path=str(config.SOCKET))
        self.calls = self.reads = 0

    async def preview(self):
        self.cam._pc = NS(close=AsyncMock())
        self.cam._started = True
        self.cam._reader = asyncio.create_task(self.cam._read(self.scene))
        await asyncio.wait_for(self.cam._got_frame.wait(), 2)

    async def asyncTearDown(self):
        self.server.close()
        await self.server.wait_closed()
        await self.cam.close_local()

    async def cli(self, *args, fail=False):
        start = time.monotonic()
        env = dict(HOME=str(self.home), ROBOROCK_AGENT_HOME=str(self.home),
                   PYTHONPATH=os.pathsep.join((str(Path("src").resolve()), os.environ.get("PYTHONPATH", ""))),
                   PYTHONDONTWRITEBYTECODE="1")
        child = await asyncio.create_subprocess_exec(
            sys.executable, "-c", CLI, *map(str, args), env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await asyncio.wait_for(child.communicate(), 12)
        self.assertEqual(child.returncode, int(fail), err.decode())
        data = json.loads(out)
        elapsed = time.monotonic() - start
        self.calls += 1
        safe = list(args)
        if "--from" in safe or "--before" in safe:
            safe[-1] = "ID"
        print(" ".join(map(str, safe)), f"{elapsed:.3f}s", data.get("motion", ""),
              data.get("view_change", ""), data.get("offsets_s", ""), data.get("settled_s", ""))
        if "image" in data:
            self.reads += 1
            data["pixels"] = read_image(data["image"])
            if target := os.environ.get("SYNTHETIC_SHEETS"):
                shutil.copyfile(data["image"], Path(target) / f"{self.id().split('.')[-1]}-{self.reads}.jpg")
        return data

    async def step(self, prior, speed, turn, ms):
        data = await self.cli("steer", speed, turn, ms, "--from", prior["from"])
        self.assertEqual(data["motion"], "sent")
        offsets = data["offsets_s"]
        self.assertLess(offsets[0], 0)
        self.assertTrue(any(0 < t < ms / 1000 for t in offsets))
        self.assertGreaterEqual(round(data["settled_s"] * 1000), ms + 200)
        # The helper waits for a frame strictly after settling; both values are rounded to
        # whole milliseconds, so a frame within 0.5 ms of settling can round to equal.
        self.assertGreaterEqual(offsets[-1], data["settled_s"])
        return data

    async def test_landmark(self):
        turns = []
        for _ in range(2):
            first = await self.cli("observe")
            self.assertTrue(first["pixels"][-1][1])
            await self.cli("go-to", "Hall")
            trip = await self.cli("observe", "--wait", "2")
            self.assertEqual(self.scene.status.state_name, "going_to_target")
            self.assertNotIn("from", trip)
            self.assertTrue(any(gold for _, _, gold in trip["pixels"]))
            self.assertFalse(trip["pixels"][-1][-1])
            print("Gold diamond seen mid-trip and gone from latest tile.")
            await self.cli("stop")
            self.assertEqual((await self.cli("status"))["state"], "idle")
            ready = await self.cli("observe")
            x, _, _ = ready["pixels"][-1]
            self.assertGreater(abs(x-48), 15)
            turn = 45 if x < 48 else -45
            turns.append(turn)
            rotated = await self.step(ready, 0, turn, 500)
            x, area, _ = rotated["pixels"][-1]
            self.assertLess(abs(x-48), 4)
            closer = await self.step(rotated, .1, 0, 400)
            self.assertGreater(closer["pixels"][-1][1], area*2)
            print("Red chair", "left" if turn > 0 else "right", "then centered then larger.")
            await self.cli("stop")
            await self.cli("observe", "--end")
            self.scene.side *= -1
            self.scene.phase = 0
        self.assertEqual(turns[0], -turns[1])
        self.assertEqual((self.calls, self.reads), (20, 10))
        self.cam.open.assert_awaited_once()
        print(self.calls, "CLI calls,", self.reads, "image reads.", *self.scene.wire)

    async def test_unchanged_and_inconclusive(self):
        for mode, expected in [("static", "little_change"), ("blank", "inconclusive")]:
            self.scene.mode = mode
            first = await self.cli("observe", "--wait", .7)
            result = await self.step(first, 0, 30, 400)
            self.assertEqual(result["view_change"], expected)
            self.assertNotIn("from", result)
            await self.cli("stop")
            await self.cli("observe", "--end")
        print(self.calls, "CLI calls,", self.reads, "image reads.", *self.scene.wire)

    async def test_old_helper(self):
        requests = []

        async def legacy(reader, writer):
            request = json.loads(await reader.readline())
            cmd = request["cmd"]
            requests.append((cmd, request["args"]))
            writer.write(json.dumps({"ok": cmd == "ping", "error": "Unknown command"}).encode() + b"\n")
            await writer.drain()
            writer.close()

        self.server.close()
        await self.server.wait_closed()
        config.SOCKET.unlink(missing_ok=True)
        self.server = await asyncio.start_unix_server(legacy, path=str(config.SOCKET))
        await self.cli("steer", 0, 45, 200, "--from", "private", fail=True)
        await self.cli("observe", "--before", "private", fail=True)
        self.assertEqual([cmd for cmd, _ in requests], ["ping", "steer", "ping", "observe"])
        self.assertNotIn("private", str(requests))
        self.assertFalse(self.scene.wire)
