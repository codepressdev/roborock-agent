"""`floorplan`: raw grid decode, room measurements, true-scale PNG and private export.

Every map here is synthetic, built by build_blob(). No real map, output or private path is used.
"""

from __future__ import annotations

import base64
import gzip
import io
import json
import math
import os
import stat
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image

from roborock_agent import config, floorplan, helper, robot, transport

SRC = Path(__file__).resolve().parents[1] / "src"
WALL = 0x01
FLOOR = 0x08  # low bits 0: unsegmented floor


def room_byte(seg: int) -> int:
    return (seg << 3) | 0x07


def build_blob(cells: bytes, width: int, height: int, *, left: int = 100, top: int = 120,
               carpet: bytes | None = None, charger: tuple[int, int] | None = None,
               robot_pos: tuple[int, int, int] | None = None, image: bool = True, gz: bool = True) -> bytes:
    """A minimal valid Roborock map: header, IMAGE block and optional CARPET_MAP / CHARGER / ROBOT_POSITION."""
    head = bytearray(20)
    head[0:2] = b"rr"
    struct.pack_into("<H", head, 0x02, len(head))
    struct.pack_into("<HH", head, 0x08, 1, 0)

    def block(btype: int, extra: bytes, data: bytes) -> bytes:
        return struct.pack("<HHI", btype, 8 + len(extra), len(data)) + extra + data

    out = bytes(head)
    if charger:
        out += block(1, b"", struct.pack("<ii", *charger))
    if image:
        out += block(2, struct.pack("<iiii", top, left, height, width), bytes(cells))
    if carpet is not None:
        out += block(17, b"", bytes(carpet))
    if robot_pos:
        out += block(8, b"", struct.pack("<iii", *robot_pos))
    out += block(1024, b"", b"\x00" * 8)
    return gzip.compress(out, mtime=0) if gz else out


def paint(width: int, height: int, rooms: list[tuple[int, float, float, float, float]], *, angle: float = 0.0,
          centre: tuple[float, float] = (0.0, 0.0), wall: int = 2, segmented: bool = True,
          strays: list[tuple[int, int, int]] = ()) -> bytearray:
    """Rooms as rectangles [x0, x1) x [y0, y1) in the house's own cell coordinates, turned by `angle` degrees.

    A cell belongs to a room when its centre falls inside; cells within `wall` cells of a room are wall.
    """
    cells = bytearray(width * height)
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    cx, cy = centre
    for gy in range(height):
        for gx in range(width):
            dx, dy = gx - cx, gy - cy
            lx, ly = dx * c + dy * s, -dx * s + dy * c
            value = 0
            for seg, x0, y0, x1, y1 in rooms:
                if x0 <= lx < x1 and y0 <= ly < y1:
                    value = room_byte(seg) if segmented else FLOOR
                    break
                if x0 - wall <= lx < x1 + wall and y0 - wall <= ly < y1 + wall:
                    value = WALL
            cells[gx + width * gy] = value
    for gx, gy, v in strays:
        cells[gx + width * gy] = v
    return cells


THREE_ROOMS = [(1, 4, 4, 84, 64), (2, 86, 4, 146, 64), (3, 4, 66, 146, 106)]  # 4.0x3.0, 3.0x3.0, 7.1x2.0 m


def three_room_blob(**kw) -> bytes:
    w, h = 152, 112
    cells = paint(w, h, THREE_ROOMS)
    carpet = bytearray(w * h)
    for gy in range(10, 40):
        for gx in range(95, 130):
            carpet[gx + w * gy] = 1
    return build_blob(cells, w, h, carpet=carpet, charger=((100 + 50) * 50, (120 + 70) * 50), **kw)


def mode(path: Path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


class Decode(unittest.TestCase):
    def test_cells_kinds_and_coordinates_match_the_library(self):
        blob = three_room_blob()
        grid = floorplan.decode(blob)
        self.assertEqual((grid.width, grid.height, grid.left, grid.top), (152, 112, 100, 120))
        i = 10 + grid.width * 10
        self.assertEqual((grid.kind[i], grid.room[i]), (floorplan.ROOM, 1))
        self.assertEqual(grid.kind[2 + grid.width * 10], floorplan.WALL)
        self.assertEqual(grid.kind[0], floorplan.OUTSIDE)
        self.assertEqual(grid.carpet[100 + grid.width * 20], 1)
        self.assertEqual(grid.charger, (7500.0, 9500.0))
        # Same origin and y-up convention as mapviz.to_mm and the parser's room boxes.
        self.assertEqual(grid.cell_mm(4, 4), ((4 + 100) * 50, (4 + 120) * 50))
        self.assertEqual(grid.mm_cell(*grid.cell_mm(17, 33)), (17, 33))
        from roborock.map.map_parser import MapParser, MapParserConfig
        md = MapParser(MapParserConfig(drawables=[], map_scale=1)).parse(gzip.decompress(blob)).map_data
        result = floorplan.measure(grid, {})
        for seg, r in md.rooms.items():
            self.assertEqual(result["rooms"][str(seg)]["bbox_mm"], [r.x0, r.y0, r.x1, r.y1])

    def test_plain_and_gzip_blobs_decode_the_same(self):
        a = floorplan.decode(three_room_blob(gz=True))
        b = floorplan.decode(three_room_blob(gz=False))
        self.assertEqual((a.kind, a.room, a.carpet), (b.kind, b.room, b.carpet))

    def test_special_cell_values(self):
        cells = bytes([0x00, 0x01, 0xFF, 0x07, 0x08, room_byte(5), 0x09, room_byte(30)])
        grid = floorplan.decode(build_blob(cells, 8, 1))
        O, W, F, R = floorplan.OUTSIDE, floorplan.WALL, floorplan.FLOOR, floorplan.ROOM
        self.assertEqual(list(grid.kind), [O, W, F, F, F, R, W, R])
        self.assertEqual(list(grid.room), [0, 0, 0, 0, 0, 5, 0, 30])


class Measure(unittest.TestCase):
    def test_four_by_three_metre_room(self):
        w, h = 100, 80
        grid = floorplan.decode(build_blob(paint(w, h, [(1, 10, 10, 90, 70)]), w, h))
        r = floorplan.measure(grid, {1: {"app_name": "Study", "aliases": ["office"]}})["rooms"]["1"]
        self.assertEqual((r["name"], r["aliases"]), ("Study", ["office"]))
        self.assertLessEqual(abs(r["width_mm"] - 4000), 50, r)
        self.assertLessEqual(abs(r["depth_mm"] - 3000), 50, r)
        self.assertLessEqual(abs(r["area_m2"] - 12.0) / 12.0, 0.02, r)
        self.assertAlmostEqual(r["area_ft2"], 12.0 * floorplan.M2_TO_FT2, delta=0.2)
        self.assertLessEqual(abs(r["perimeter_mm"] - 14000), 100, r)
        self.assertEqual(r["width_ft_in"], "13' 1\"")

    def test_house_rotated_17_degrees(self):
        w, h = 240, 200
        rooms = [(1, -80, -60, 0, 0), (2, 2, -60, 62, 0), (3, -80, 2, 62, 50)]
        grid = floorplan.decode(build_blob(paint(w, h, rooms, angle=17, centre=(120, 95)), w, h))
        result = floorplan.measure(grid, {})
        self.assertLessEqual(abs(result["house"]["dominant_angle_deg"] - 17), 2, result["house"])
        expected = {"1": (4000, 3000), "2": (3000, 3000), "3": (7100, 2400)}
        for seg, (ew, ed) in expected.items():
            r = result["rooms"][seg]
            self.assertLessEqual(abs(r["width_mm"] - ew), 50, (seg, r))
            self.assertLessEqual(abs(r["depth_mm"] - ed), 50, (seg, r))
            self.assertLessEqual(abs(r["area_m2"] - ew * ed / 1e6) / (ew * ed / 1e6), 0.02, (seg, r))

    def test_negative_rotation_is_reported_as_negative(self):
        w, h = 160, 140
        grid = floorplan.decode(build_blob(paint(w, h, [(1, -40, -30, 40, 30)], angle=-8, centre=(80, 70)), w, h))
        self.assertLessEqual(abs(floorplan.measure(grid)["house"]["dominant_angle_deg"] + 8), 2)

    def test_stray_outlier_cells_barely_move_trimmed_extents(self):
        w, h = 120, 100
        rooms = [(1, 20, 20, 100, 80)]
        clean = floorplan.measure(floorplan.decode(build_blob(paint(w, h, rooms), w, h)))["rooms"]["1"]
        strays = [(110, 50, room_byte(1)), (112, 30, room_byte(1)), (5, 60, room_byte(1)),
                  (60, 95, room_byte(1)), (61, 3, room_byte(1)), (101, 79, room_byte(1))]
        noisy = floorplan.measure(floorplan.decode(build_blob(paint(w, h, rooms, strays=strays), w, h)))["rooms"]["1"]
        self.assertLessEqual(noisy["width_mm"] - clean["width_mm"], 50, (clean, noisy))
        self.assertLessEqual(noisy["depth_mm"] - clean["depth_mm"], 50, (clean, noisy))
        self.assertLessEqual(abs(noisy["width_mm"] - 4000), 50)
        # The bounding box is the raw extent and does grow; the trimmed size does not.
        self.assertGreater(noisy["bbox_mm"][2] - noisy["bbox_mm"][0], clean["bbox_mm"][2] - clean["bbox_mm"][0])

    def test_neighbours_house_totals_and_carpet(self):
        result = floorplan.measure(floorplan.decode(three_room_blob()), {"2": "Kitchen"})
        rooms = result["rooms"]
        self.assertEqual(rooms["1"]["neighbours"], [2, 3])
        self.assertEqual(rooms["2"]["neighbours"], [1, 3])
        self.assertEqual(rooms["3"]["neighbours"], [1, 2])
        self.assertEqual(rooms["2"]["name"], "Kitchen")
        self.assertEqual(rooms["1"]["name"], "Room 1")
        self.assertGreater(rooms["2"]["carpet_m2"], 0)
        self.assertEqual(rooms["1"]["carpet_m2"], 0)
        house = result["house"]
        self.assertEqual(result["resolution_mm"], 50)
        self.assertEqual(house["rooms"], 3)
        self.assertAlmostEqual(house["room_area_m2"], 12.0 + 9.0 + 7.1 * 2.0, delta=0.05)
        self.assertLessEqual(abs(house["width_mm"] - 7100), 50)
        self.assertLessEqual(abs(house["depth_mm"] - 5100), 50)
        self.assertEqual(result["dock_mm"], [7500.0, 9500.0])


class Picture(unittest.TestCase):
    def test_four_metre_room_spans_640_px_at_8_px_per_cell(self):
        w, h = 100, 80
        grid = floorplan.decode(build_blob(paint(w, h, [(1, 10, 10, 90, 70)]), w, h))
        result = floorplan.measure(grid)
        img = Image.open(io.BytesIO(floorplan.render_png(grid, result, 8))).convert("RGB")
        tint = floorplan.ROOM_TINTS[0]
        # A row well below the label: the room's third cell row from the bottom.
        x0, y0, x1, y1 = floorplan._content_box(grid)
        row = floorplan.MARGIN_PX + int((y1 - 12 + 0.5) * 8)
        span = sum(1 for x in range(img.width) if img.getpixel((x, row)) == tint)
        self.assertLessEqual(abs(span - 640), 8, span)
        col = floorplan.MARGIN_PX + int((15 - x0 + 0.5) * 8)
        vspan = sum(1 for y in range(img.height) if img.getpixel((col, y)) == tint)
        self.assertLessEqual(abs(vspan - 480), 8, vspan)

    def test_carpet_is_hatched_and_dock_is_drawn(self):
        grid = floorplan.decode(three_room_blob())
        ppc = 4
        img = Image.open(io.BytesIO(floorplan.render_png(grid, floorplan.measure(grid), ppc))).convert("RGB")
        x0, _, _, y1 = floorplan._content_box(grid)

        def colours(gx0, gx1, gy0, gy1):
            return {img.getpixel((floorplan.MARGIN_PX + int((gx - x0 + 0.5) * ppc),
                                  floorplan.MARGIN_PX + int((y1 - gy) * ppc) + dy))
                    for gx in range(gx0, gx1) for gy in range(gy0, gy1) for dy in range(ppc)}

        tint = floorplan.ROOM_TINTS[1]
        self.assertEqual(colours(132, 145, 12, 18), {tint})  # room 2 without carpet: flat tint
        carpeted = colours(96, 128, 12, 18)
        self.assertIn(tint, carpeted)
        self.assertTrue(carpeted - {tint})  # light hatch lines over the tint
        self.assertTrue(all(sum(c) > 400 for c in carpeted))  # lightly
        self.assertIn(floorplan.DOCK_RGB, {img.getpixel((x, y)) for x in range(img.width) for y in range(img.height)})


class Export(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.home = self.tmp / "home"

    def run_cli(self, *args: str) -> subprocess.CompletedProcess:
        env = {**os.environ, "ROBOROCK_AGENT_HOME": str(self.home), "PYTHONPATH": str(SRC)}
        return subprocess.run([sys.executable, "-m", "roborock_agent.cli", "floorplan", *args],
                              capture_output=True, text=True, env=env, timeout=120)

    def test_from_raw_writes_private_folder(self):
        raw = self.tmp / "three.raw.gz"
        raw.write_bytes(three_room_blob())
        out = self.tmp / "plans" / "one"
        proc = self.run_cli("--from-raw", str(raw), "--out", str(out), "--px-per-cell", "4")
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        summary = json.loads(proc.stdout)
        self.assertEqual(summary["out_dir"], str(out))
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["floorplan.png", "map.raw.gz", "rooms.json"])
        self.assertEqual(mode(out), 0o700)
        for name in ("floorplan.png", "map.raw.gz", "rooms.json"):
            self.assertEqual(mode(out / name), 0o600, name)
            self.assertEqual(summary["files"][name], str(out / name))
        self.assertEqual(sorted(summary["rooms"]), ["1", "2", "3"])
        self.assertEqual(summary["house"]["rooms"], 3)
        self.assertEqual(gzip.decompress((out / "map.raw.gz").read_bytes()), gzip.decompress(raw.read_bytes()))
        rooms = json.loads((out / "rooms.json").read_text())
        self.assertEqual(rooms["resolution_mm"], 50)
        self.assertEqual(rooms["png_px_per_cell"], 4)
        Image.open(out / "floorplan.png").verify()
        self.assertFalse((self.home / "auth.json").exists())  # no sign-in needed
        self.assertEqual([p.name for p in out.parent.iterdir()], ["one"])  # no temp folder left

        # Rebuilding from the saved blob keeps the names saved next to it.
        rooms["rooms"]["1"]["name"] = "Study"
        (out / "rooms.json").write_text(json.dumps(rooms))
        proc = self.run_cli("--from-raw", str(out / "map.raw.gz"))
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        again = json.loads(proc.stdout)
        self.assertEqual(again["rooms"]["1"]["name"], "Study")
        default = Path(again["out_dir"])
        self.assertEqual(default.parent, config.resolve_home(self.home) / "floorplans")
        self.assertRegex(default.name, r"^\d{8}-\d{6}$")
        self.assertEqual(mode(default.parent), 0o700)
        self.assertEqual(mode(default), 0o700)

    def test_no_rooms_no_carpet_no_charger_still_writes_with_warnings(self):
        w, h = 100, 80
        blob = build_blob(paint(w, h, [(1, 10, 10, 90, 70)], segmented=False), w, h)
        out = self.tmp / "bare"
        summary = floorplan.export(blob, out)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["floorplan.png", "map.raw.gz", "rooms.json"])
        self.assertEqual(summary["rooms"], {})
        text = " ".join(summary["warnings"])
        for needle in ("No segmented rooms", "No carpet layer", "No dock position"):
            self.assertIn(needle, text)
        self.assertAlmostEqual(summary["house"]["floor_area_m2"], 12.0, delta=0.1)
        self.assertLessEqual(abs(summary["house"]["width_mm"] - 4000), 50)

    def assert_nothing_left(self, parent: Path) -> None:
        self.assertEqual(list(parent.iterdir()) if parent.exists() else [], [])

    def test_bad_blobs_raise_and_leave_nothing(self):
        good = three_room_blob(gz=False)
        cases = {
            "truncated": gzip.compress(good[: len(good) // 2]),
            "truncated plain": good[:30],
            "no image": build_blob(b"", 0, 0, image=False, charger=(1, 2)),
            "bad gzip": b"\x1f\x8b" + b"\x00" * 20,
            "empty": b"",
        }
        parent = self.tmp / "plans"
        parent.mkdir()
        for label, blob in cases.items():
            with self.subTest(label):
                with self.assertRaises(ValueError) as caught:
                    floorplan.export(blob, parent / "out")
                self.assertTrue(str(caught.exception))
                self.assert_nothing_left(parent)
        with self.assertRaisesRegex(ValueError, "no IMAGE block"):
            floorplan.decode(cases["no image"])
        with self.assertRaisesRegex(ValueError, "truncated"):
            floorplan.decode(cases["truncated"])

    def test_cli_reports_bad_blob_as_json_error(self):
        raw = self.tmp / "cut.raw"
        raw.write_bytes(three_room_blob(gz=False)[:200])
        proc = self.run_cli("--from-raw", str(raw), "--out", str(self.tmp / "x"))
        self.assertEqual(proc.returncode, 1)
        self.assertIn("truncated", json.loads(proc.stdout)["error"])
        self.assertFalse((self.tmp / "x").exists())
        self.assertFalse((self.home / "floorplans").exists())

    def test_failure_while_writing_leaves_no_temp_folder(self):
        parent = self.tmp / "plans"
        parent.mkdir()
        real = floorplan._write_private
        calls = []

        def flaky(path, data):
            calls.append(path.name)
            if len(calls) == 3:
                raise OSError("disk full")
            real(path, data)

        with patch.object(floorplan, "_write_private", flaky), self.assertRaises(OSError):
            floorplan.export(three_room_blob(), parent / "out")
        self.assert_nothing_left(parent)

    def test_existing_target_is_refused(self):
        out = self.tmp / "taken"
        out.mkdir()
        with self.assertRaisesRegex(ValueError, "already exists"):
            floorplan.export(three_room_blob(), out)
        self.assertEqual(list(out.iterdir()), [])

    def test_large_grid_exports_in_time(self):
        n = 1024
        rooms = []
        seg = 1
        for ry in range(6):  # 30 rooms, the most a map can hold
            for rx in range(5):
                x0, y0 = 4 + rx * 204, 4 + ry * 170
                rooms.append((seg, x0, y0, x0 + 200, y0 + 166))
                seg += 1
        cells = bytearray(n * n)
        for gy in range(n):
            row = gy * n
            for s_, x0, y0, x1, y1 in rooms:
                if y0 - 2 <= gy < y1 + 2:
                    inside = y0 <= gy < y1
                    cells[row + x0 - 2:row + x1 + 2] = bytes([WALL]) * (x1 - x0 + 4)
                    if inside:
                        cells[row + x0:row + x1] = bytes([room_byte(s_)]) * (x1 - x0)
        carpet = bytearray(n * n)
        carpet[n * 10:n * 60] = b"\x01" * (n * 50)
        blob = build_blob(cells, n, n, carpet=carpet, charger=(5000, 6000))
        start = time.monotonic()
        summary = floorplan.export(blob, self.tmp / "big")
        elapsed = time.monotonic() - start
        self.assertLess(elapsed, 30, elapsed)
        self.assertEqual(len(summary["rooms"]), 30)
        self.assertLessEqual(abs(summary["rooms"]["1"]["width_mm"] - 10000), 50)
        self.assertLessEqual(abs(summary["rooms"]["1"]["depth_mm"] - 8300), 50)
        self.assertTrue(any("Picture scale lowered" in w for w in summary["warnings"]))


class LivePathIsReadOnly(unittest.IsolatedAsyncioTestCase):
    async def test_floorplan_reads_the_map_only(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(robot, "RUN_DIR", home))
        self.enterContext(patch.object(robot, "NAMES_FILE", home / "names"))
        self.enterContext(patch.object(helper.cloud, "settings", return_value=None))
        h = helper.Helper()
        r = h.robot
        r.cloud = transport.Scheduler(home / "retry", r._eligible, clock=lambda: 0.0)
        blob = three_room_blob(gz=False)
        grid_md = NS(rooms={1: NS(), 2: NS(), 3: NS()}, vacuum_position=None)
        sent = AsyncMock(side_effect=AssertionError("no control command"))
        refresh = AsyncMock()
        r.v1 = NS(
            command=NS(send=sent),
            status=NS(state_name="cleaning", refresh=AsyncMock()),
            map_content=NS(refresh=refresh, map_data=grid_md, raw_api_response=blob),
            rooms=NS(refresh=AsyncMock(), room_map={2: NS(name="Kitchen")}),
        )
        camera = Mock(side_effect=AssertionError("camera touched"))
        r.camera = camera
        for name in ("ensure_camera", "close_camera", "_send", "stop", "move", "steer"):
            self.enterContext(patch.object(r, name, AsyncMock(side_effect=AssertionError(name))))

        result = await h.dispatch("floorplan", {})

        refresh.assert_awaited_once()
        sent.assert_not_awaited()
        self.assertEqual(camera.mock_calls, [])
        self.assertEqual(result["rooms"]["2"]["app_name"], "Kitchen")
        raw = base64.b64decode(result["raw_b64"])
        self.assertEqual(gzip.decompress(raw), blob)
        out = home / "plan"
        summary = floorplan.export(raw, out, result["rooms"])
        self.assertEqual(summary["rooms"]["2"]["name"], "Kitchen")
        self.assertTrue((out / "rooms.json").exists())

    async def test_missing_raw_map_is_an_error(self):
        r = robot.Robot.__new__(robot.Robot)
        r._fresh_map = AsyncMock(return_value=NS(rooms={}))
        r.v1 = NS(map_content=NS(raw_api_response=None))
        with self.assertRaisesRegex(RuntimeError, "no raw map"):
            await r.floorplan_source()


if __name__ == "__main__":
    unittest.main()
