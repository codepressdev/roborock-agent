"""`floorplan`: raw grid decode, room measurements, true-scale PNG, straightened SVG/DXF plan and private export.

Every map here is synthetic, built by build_blob(). No real map, output or private path is used.
"""

from __future__ import annotations

import base64
import gzip
import io
import json
import math
import os
import random
import stat
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import xml.etree.ElementTree as ET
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


ALL_FILES = ["floorplan.dxf", "floorplan.png", "floorplan.svg", "map.raw.gz", "rooms.json"]
DXF_LAYERS = {"WALLS", "ROOMS", "DOORS", "TEXT"}
SVG_NS = "{http://www.w3.org/2000/svg}"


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
        self.assertEqual(sorted(p.name for p in out.iterdir()), ALL_FILES)
        self.assertEqual(mode(out), 0o700)
        for name in ALL_FILES:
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
        self.assertEqual(sorted(p.name for p in out.iterdir()), ALL_FILES)
        self.assertEqual(summary["rooms"], {})
        ET.fromstring((out / "floorplan.svg").read_bytes())
        self.assertEqual(read_dxf((out / "floorplan.dxf").read_text())["layers"], DXF_LAYERS)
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

# ---- vector plan --------------------------------------------------------------------
def read_dxf(text: str) -> dict:
    """A minimal ASCII DXF reader: header variables, layer names and entities (POLYLINE vertices gathered)."""
    lines = text.splitlines()
    pairs = [(int(lines[k].strip()), lines[k + 1]) for k in range(0, len(lines) - 1, 2)]
    out = {"header": {}, "layers": set(), "entities": []}
    section = var = None
    current = None
    for code, value in pairs:
        if code == 0 and value == "SECTION":
            section = None
            continue
        if code == 0 and value in ("ENDSEC", "EOF"):
            section = var = None
            continue
        if code == 2 and section is None:
            section = value
            continue
        if section == "HEADER":
            if code == 9:
                var = value
            elif var:
                out["header"].setdefault(var, []).append(value.strip())
        elif section == "TABLES":
            if code == 0:
                current = value
            elif code == 2 and current == "LAYER":
                out["layers"].add(value)
        elif section == "ENTITIES":
            if code == 0:
                if value in ("VERTEX", "SEQEND"):
                    current = {"type": value, "parent": out["entities"][-1]}
                    if value == "VERTEX":
                        current["parent"].setdefault("vertices", []).append(current)
                    continue
                current = {"type": value, "codes": []}
                out["entities"].append(current)
                continue
            current.setdefault("codes", []).append((code, value))
            if code == 8:
                current["layer"] = value
            elif code == 1:
                current["text"] = value
            elif code == 70:
                current["flags"] = int(value)
    for e in out["entities"]:
        for v in e.get("vertices", []):
            v["xy"] = (float(dict(v["codes"])[10]), float(dict(v["codes"])[20]))
    return out


def dxf_numbers(dxf: dict) -> list[float]:
    """Every coordinate and text height in entity order."""
    nums = []
    for e in dxf["entities"]:
        for item in [e] + e.get("vertices", []):
            nums += [float(v) for c, v in item["codes"] if c in (10, 20, 11, 21, 40)]
    return nums


def svg_polygons(root: ET.Element, cls: str = "room") -> dict[str, list[tuple[float, float]]]:
    out = {}
    for el in root.iter(f"{SVG_NS}polygon"):
        if el.get("class") == cls:
            pts = [tuple(float(v) for v in pair.split(",")) for pair in el.get("points").split()]
            out[el.get("data-room")] = [(x, -y) for x, y in pts]
    return out


def svg_wall_segments(root: ET.Element) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    segs = []
    for el in root.iter(f"{SVG_NS}path"):
        if el.get("class") != "wall":
            continue
        for part in el.get("d").split("M")[1:]:
            pts = [tuple(float(v) for v in p.split(",")) for p in part.replace("L", " ").split()]
            segs += [((a[0], -a[1]), (b[0], -b[1])) for a, b in zip(pts, pts[1:])]
    return segs


def edge_lengths_and_angles(poly):
    out = []
    for k in range(len(poly)):
        (x0, y0), (x1, y1) = poly[k - 1], poly[k]
        out.append((math.hypot(x1 - x0, y1 - y0), math.degrees(math.atan2(y1 - y0, x1 - x0)) % 180.0))
    return out


HALL = -1  # walled(): unsegmented floor


def svg_text_boxes(root: ET.Element) -> list[tuple[str, tuple[float, float, float, float]]]:
    """(text, box) for every <text>, in SVG coordinates, estimating width as font-size x characters x 0.6."""
    out = []
    for el in root.iter(f"{SVG_NS}text"):
        text = "".join(el.itertext())
        fs = float(el.get("font-size"))
        x, y = float(el.get("x")), float(el.get("y"))
        w, h = len(text) * 0.6 * fs, fs
        anchor = el.get("text-anchor", "start")
        x0 = {"start": 0.0, "middle": -w / 2, "end": -w}[anchor]
        y0 = -h / 2 if el.get("dominant-baseline") == "central" else -0.8 * h
        corners = [(x0, y0), (x0 + w, y0), (x0, y0 + h), (x0 + w, y0 + h)]
        rot = el.get("transform")
        if rot:
            ang = math.radians(float(rot.split("(")[1].split()[0]))
            c, s = math.cos(ang), math.sin(ang)
            corners = [(cx * c - cy * s, cx * s + cy * c) for cx, cy in corners]
        xs, ys = [x + cx for cx, _ in corners], [y + cy for _, cy in corners]
        out.append((text, (min(xs), min(ys), max(xs), max(ys))))
    return out


def boxes_overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def segment_hits_box(p, q, box) -> bool:
    """Liang-Barsky: does segment p-q pass through the box?"""
    t0, t1 = 0.0, 1.0
    dx, dy = q[0] - p[0], q[1] - p[1]
    for d, lo, hi, v in ((dx, box[0], box[2], p[0]), (dy, box[1], box[3], p[1])):
        if abs(d) < 1e-12:
            if not lo < v < hi:
                return False
            continue
        a, b = (lo - v) / d, (hi - v) / d
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
        if t0 >= t1:
            return False
    return True


def assert_no_text_clashes(case: unittest.TestCase, svg: bytes) -> ET.Element:
    """No two texts overlap, and no dimension line passes through a room label."""
    root = ET.fromstring(svg)
    texts = svg_text_boxes(root)
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            case.assertFalse(boxes_overlap(texts[i][1], texts[j][1]), (texts[i], texts[j]))
    label_boxes = []
    for g in root.iter(f"{SVG_NS}g"):
        if g.get("class") == "label":
            bs = [b for _, b in svg_text_boxes(g)]
            label_boxes.append((g.get("data-room"), (min(b[0] for b in bs), min(b[1] for b in bs),
                                                     max(b[2] for b in bs), max(b[3] for b in bs))))
    # Room labels and dimension texts stay off every wall stroke, the outlines of holes included.
    walls_g = next(g for g in root.iter(f"{SVG_NS}g") if g.get("id") == "walls")
    half = float(walls_g.get("stroke-width")) / 2
    strokes = []
    for el in walls_g:
        if el.tag == f"{SVG_NS}path":
            for part in el.get("d").split("M")[1:]:
                pts = [tuple(float(v) for v in p_.split(",")) for p_ in part.replace("L", " ").split()]
                strokes += list(zip(pts, pts[1:]))
        else:
            pts = [tuple(float(v) for v in pair.split(",")) for pair in el.get("points").split()]
            strokes += list(zip(pts, pts[1:] + pts[:1]))
    room_texts = [b for g in root.iter(f"{SVG_NS}g") if g.get("class") == "label" for _, b in svg_text_boxes(g)]
    dims_only = ET.Element("g")
    dims_only.extend(e for e in root.iter(f"{SVG_NS}text") if (e.get("class") or "").startswith("dim-"))
    room_texts += [b for _, b in svg_text_boxes(dims_only)]
    for box in room_texts:
        grown = (box[0] - half, box[1] - half, box[2] + half, box[3] + half)
        for a, b in strokes:
            case.assertFalse(segment_hits_box(a, b, grown), ("text on a wall", box, a, b))
    for el in root.iter(f"{SVG_NS}path"):
        if el.get("class") != "dimension":
            continue
        for part in el.get("d").split("M")[1:]:
            pts = [tuple(float(v) for v in p_.split(",")) for p_ in part.replace("L", " ").split()]
            for a, b in zip(pts, pts[1:]):
                for room, box in label_boxes:
                    case.assertFalse(segment_hits_box(a, b, box), (el.get("data-room"), a, b, room, box))
    return root


def walled(width: int, height: int, inside, wall: int = 2) -> bytearray:
    """Cells from inside(gx, gy) -> room id (0 = none, HALL = unsegmented floor); every other cell within `wall`
    cells of a room or of unsegmented floor is wall."""
    cells = bytearray(width * height)
    for gy in range(height):
        for gx in range(width):
            seg = inside(gx, gy)
            if seg:
                cells[gx + width * gy] = FLOOR if seg == HALL else room_byte(seg)
    for gy in range(height):
        for gx in range(width):
            if cells[gx + width * gy]:
                continue
            for dy in range(-wall, wall + 1):
                y = gy + dy
                if 0 <= y < height and any(cells[x + width * y] not in (0, WALL)
                                           for x in range(max(0, gx - wall), min(width, gx + wall + 1))):
                    cells[gx + width * gy] = WALL
                    break
    return cells


def plan_of(cells: bytes, width: int, height: int):
    grid = floorplan.decode(build_blob(cells, width, height))
    result = floorplan.measure(grid)
    return floorplan.vectorize(grid, result), result


def jitter(n: int, rng: random.Random) -> list[int]:
    """Edge offsets of -1, 0 or +1 cell, changing every 2 to 5 cells (LiDAR noise along a straight wall)."""
    out, value = [], 0
    while len(out) < n:
        value = rng.choice([v for v in (-1, 0, 1) if v != value])
        out += [value] * rng.randint(2, 5)
    return out[:n]


class VectorPlan(unittest.TestCase):
    def test_jagged_room_straightens_to_four_by_three_rectangle(self):
        w, h = 110, 90
        x0, y0, x1, y1 = 15, 15, 95, 75  # 80 x 60 cells: 4.00 x 3.00 m
        for seed in range(8):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                left, right = jitter(h, rng), jitter(h, rng)
                bottom, top = jitter(w, rng), jitter(w, rng)
                cells = walled(w, h, lambda gx, gy: 1 if (x0 + left[gy] <= gx < x1 + right[gy]
                                                         and y0 + bottom[gx] <= gy < y1 + top[gx]) else 0)
                plan, _ = plan_of(cells, w, h)
                poly = plan.rooms["1"]["polygon"]
                self.assertEqual(len(poly), 4, poly)
                sides = sorted(length for length, _ in edge_lengths_and_angles(poly))
                for got, want in zip(sides, (3000, 3000, 4000, 4000)):
                    self.assertLessEqual(abs(got - want), 50, sides)
                for _, ang in edge_lengths_and_angles(poly):
                    self.assertIn(round(ang, 6) % 90, (0.0,), poly)

    def test_forty_five_degree_wall_stays_diagonal(self):
        w, h = 130, 110
        cells = walled(w, h, lambda gx, gy: 1 if 10 <= gx < 110 and 10 <= gy < 90 and (gx - 10) + (gy - 10) < 140
                       else 0)
        plan, result = plan_of(cells, w, h)
        self.assertEqual(result["house"]["dominant_angle_deg"], 0.0)
        poly = plan.rooms["1"]["polygon"]
        self.assertEqual(len(poly), 5, poly)
        edges = edge_lengths_and_angles(poly)
        diagonal = [(length, ang) for length, ang in edges if 5 < ang % 90 < 85]
        self.assertEqual(len(diagonal), 1, edges)
        length, ang = diagonal[0]
        self.assertLessEqual(abs(ang - 135), 3, edges)
        self.assertLessEqual(abs(length - 40 * math.sqrt(2) * 50), 150, edges)  # (70, 90) to (110, 50)

    def test_diagonal_corner_in_a_rotated_house_stays_one_diagonal(self):
        w, h = 160, 140
        c, s = math.cos(math.radians(12)), math.sin(math.radians(12))

        def inside(gx, gy):  # 5 x 4 m room turned 12°, its top-left corner cut by a 1.4 m wall at 45°
            lx, ly = (gx - 80) * c + (gy - 70) * s, -(gx - 80) * s + (gy - 70) * c
            return 1 if -50 <= lx < 50 and -40 <= ly < 40 and (lx + 50) + (40 - ly) > 20 else 0

        plan, result = plan_of(walled(w, h, inside), w, h)
        self.assertLessEqual(abs(result["house"]["dominant_angle_deg"] - 12), 1)
        edges = edge_lengths_and_angles(plan.rooms["1"]["polygon"])
        self.assertEqual(len(edges), 5, edges)
        diagonal = [(length, ang) for length, ang in edges if 5 < ang % 90 < 85]
        self.assertEqual(len(diagonal), 1, edges)
        self.assertLessEqual(abs(diagonal[0][1] - 45), 4, edges)
        self.assertLessEqual(abs(diagonal[0][0] - 20 * math.sqrt(2) * 50), 150, edges)

    def test_house_rotated_17_degrees_is_drawn_square(self):
        w, h = 240, 200
        rooms = [(1, -80, -60, 0, 0), (2, 2, -60, 62, 0), (3, -80, 2, 62, 50)]
        blob = build_blob(paint(w, h, rooms, angle=17, centre=(120, 95)), w, h)
        out = Path(self.enterContext(tempfile.TemporaryDirectory())) / "plan"
        floorplan.export(blob, out)
        saved = json.loads((out / "rooms.json").read_text())
        self.assertLessEqual(abs(saved["plan"]["rotation_deg"] + 17), 2, saved["plan"])
        root = assert_no_text_clashes(self, (out / "floorplan.svg").read_bytes())
        polys = svg_polygons(root)
        self.assertEqual(sorted(polys), ["1", "2", "3"])
        for seg, poly in polys.items():
            self.assertEqual(len(poly), 4, (seg, poly))
            for length, ang in edge_lengths_and_angles(poly):
                off = min(ang % 90, 90 - ang % 90)
                self.assertLessEqual(off, 2, (seg, poly))
        for seg, (ew, ed) in {"1": (4000, 3000), "2": (3000, 3000), "3": (7100, 2400)}.items():
            xs = [p[0] for p in polys[seg]]
            ys = [p[1] for p in polys[seg]]
            self.assertLessEqual(abs(max(xs) - min(xs) - ew), 75, (seg, polys[seg]))
            self.assertLessEqual(abs(max(ys) - min(ys) - ed), 75, (seg, polys[seg]))

    def test_l_shaped_room_keeps_its_six_corners(self):
        w, h = 100, 100
        cells = walled(w, h, lambda gx, gy: 1 if (10 <= gx < 90 and 10 <= gy < 50) or (10 <= gx < 50 and 50 <= gy < 90)
                       else 0)
        poly = plan_of(cells, w, h)[0].rooms["1"]["polygon"]
        self.assertEqual(len(poly), 6, poly)
        sides = sorted(length for length, _ in edge_lengths_and_angles(poly))
        for got, want in zip(sides, (2000, 2000, 2000, 2000, 4000, 4000)):
            self.assertLessEqual(abs(got - want), 50, sides)

    def test_two_cell_notch_is_kept(self):
        w, h = 120, 80
        # 5.0 x 3.0 m room with a 1.0 m wide, 100 mm (2 cell) deep notch in the top wall.
        cells = walled(w, h, lambda gx, gy: 1 if 10 <= gx < 110 and 10 <= gy < 70 and not (50 <= gx < 70 and gy >= 68)
                       else 0)
        poly = plan_of(cells, w, h)[0].rooms["1"]["polygon"]
        self.assertEqual(len(poly), 8, poly)
        ys = sorted({round(p[1]) for p in poly})
        self.assertEqual(len(ys), 3, poly)
        self.assertLessEqual(abs(ys[2] - ys[1] - 100), 25, ys)
        notch = sorted(p[0] for p in poly if round(p[1]) == ys[1])
        self.assertLessEqual(abs(notch[-1] - notch[0] - 1000), 50, poly)

    def test_furniture_islands_leave_the_outline_whole(self):
        w, h = 140, 120
        rng = random.Random(7)
        legs = set()
        while len(legs) < 30:  # chair and table legs: 1 or 2 cells each
            x, y = rng.randrange(20, 120), rng.randrange(20, 100)
            legs.update({(x, y), (x + rng.randint(0, 1), y)})
        block = lambda gx, gy: 85 <= gx < 105 and 25 <= gy < 95  # a 1.0 x 3.5 m wardrobe or bed block

        def inside(gx, gy):
            return 1 if 10 <= gx < 130 and 10 <= gy < 110 and (gx, gy) not in legs and not block(gx, gy) else 0

        cells = walled(w, h, inside)
        for gx, gy in legs:
            cells[gx + w * gy] = WALL
        for gy in range(h):
            for gx in range(w):
                if block(gx, gy):
                    cells[gx + w * gy] = WALL
        plan, _ = plan_of(cells, w, h)
        room = plan.rooms["1"]
        self.assertEqual(len(room["polygon"]), 4, room["polygon"])
        sides = sorted(length for length, _ in edge_lengths_and_angles(room["polygon"]))
        for got, want in zip(sides, (5000, 5000, 6000, 6000)):
            self.assertLessEqual(abs(got - want), 50, sides)
        self.assertEqual(len(room["holes"]), 1, room["holes"])  # the block; legs are under 0.25 m²
        hole = room["holes"][0]
        self.assertLessEqual(abs(max(p[0] for p in hole) - min(p[0] for p in hole) - 1000), 100)
        self.assertLessEqual(abs(max(p[1] for p in hole) - min(p[1] for p in hole) - 3500), 100)

    def test_island_bigger_than_quarter_square_metre_is_a_hole(self):
        w, h = 120, 100
        big = lambda gx, gy: 0 if 40 <= gx < 52 and 40 <= gy < 52 else 1  # 0.6 x 0.6 m pillar
        small = lambda gx, gy: 0 if 40 <= gx < 44 and 40 <= gy < 44 else 1  # 0.2 x 0.2 m
        for inside, holes in ((big, 1), (small, 0)):
            cells = walled(w, h, lambda gx, gy: inside(gx, gy) if 10 <= gx < 110 and 10 <= gy < 90 else 0, wall=1)
            plan, _ = plan_of(cells, w, h)
            self.assertEqual(len(plan.rooms["1"]["holes"]), holes)
            self.assertEqual(len(plan.rooms["1"]["polygon"]), 4)


def two_rooms(opening: int, fill: str = "rooms") -> tuple[bytearray, int, int]:
    """Rooms 1 (x 10..69) and 2 (x 72..131) with a 2-cell wall between them, and `opening` cells knocked out of
    that wall (y from 30), filled with the two rooms or with unsegmented floor."""
    w, h = 142, 80
    cells = walled(w, h, lambda gx, gy: 1 if 10 <= gx < 70 and 10 <= gy < 70 else 2 if 72 <= gx < 132
                   and 10 <= gy < 70 else 0)
    for gy in range(30, 30 + opening):
        if fill == "rooms":
            cells[70 + w * gy], cells[71 + w * gy] = room_byte(1), room_byte(2)
        else:
            cells[70 + w * gy] = cells[71 + w * gy] = FLOOR
    return cells, w, h


class Doorways(unittest.TestCase):
    def export(self, cells, w, h, **kw) -> Path:
        out = Path(self.enterContext(tempfile.TemporaryDirectory())) / "plan"
        floorplan.export(build_blob(cells, w, h), out, **kw)
        return out

    def test_900_mm_opening_is_one_doorway_with_a_gap_in_the_walls(self):
        out = self.export(*two_rooms(18))
        doors = json.loads((out / "rooms.json").read_text())["doorways"]
        self.assertEqual(len(doors), 1, doors)
        door = doors[0]
        self.assertEqual(door["rooms"], [1, 2])
        self.assertLessEqual(abs(door["width_mm"] - 900), 100, door)
        self.assertEqual(door["centre_mm"], [(100 + 70.5) * 50, (120 + 38.5) * 50])
        cx, cy = door["plan_centre_mm"]
        root = ET.fromstring((out / "floorplan.svg").read_bytes())
        walls = svg_wall_segments(root)

        def wall_near(x: float, y: float) -> bool:
            return any(floorplan._seg_dist((x, y), a, b) <= 60 for a, b in walls)

        for t in range(-350, 351, 50):
            self.assertFalse(wall_near(cx, cy + t), t)  # the opening is open
        for t in (-650, -550, 550, 650):
            self.assertTrue(wall_near(cx, cy + t), t)  # the wall carries on either side
        self.assertEqual(len([e for e in root.iter(f"{SVG_NS}path") if e.get("class") == "door"]), 1)
        dxf = read_dxf((out / "floorplan.dxf").read_text())
        self.assertEqual(len([e for e in dxf["entities"] if e.get("layer") == "DOORS"]), 1)

    def test_opening_across_unsegmented_floor_is_a_doorway(self):
        out = self.export(*two_rooms(18, fill="floor"))
        doors = json.loads((out / "rooms.json").read_text())["doorways"]
        self.assertEqual([d["rooms"] for d in doors], [[1, 2]])
        self.assertLessEqual(abs(doors[0]["width_mm"] - 900), 100)

    def test_rooms_open_onto_an_unsegmented_hallway(self):
        # A 1.2 m hallway the robot left out of every room, with three rooms off it, each through a 900 mm door.
        w, h = 170, 100

        def inside(gx, gy):
            if 10 <= gx < 160 and 10 <= gy < 34:
                return HALL
            if 36 <= gy < 90:
                return 1 if 10 <= gx < 58 else 2 if 60 <= gx < 108 else 3 if 110 <= gx < 160 else 0
            return 0

        cells = walled(w, h, inside)
        for x0 in (25, 75, 125):
            for gy in (34, 35):
                for gx in range(x0, x0 + 18):
                    cells[gx + w * gy] = FLOOR
        out = self.export(cells, w, h)
        saved = json.loads((out / "rooms.json").read_text())
        self.assertEqual([f["id"] for f in saved["unassigned_floor"]], ["floor-1"])
        self.assertAlmostEqual(saved["unassigned_floor"][0]["area_m2"], 150 * 24 * 0.0025 + 3 * 36 * 0.0025,
                               delta=0.05)
        doors = saved["doorways"]
        self.assertEqual(sorted(d["rooms"][0] for d in doors), [1, 2, 3], doors)
        self.assertTrue(all(d["rooms"][1] == "floor-1" for d in doors), doors)
        for d in doors:
            self.assertLessEqual(abs(d["width_mm"] - 900), 100, d)
        root = assert_no_text_clashes(self, (out / "floorplan.svg").read_bytes())
        self.assertEqual(len([e for e in root.iter(f"{SVG_NS}polygon") if e.get("class") == "floor"]), 1)
        self.assertEqual(len(svg_polygons(root)), 3)
        walls = svg_wall_segments(root)
        for d in doors:
            cx, cy = d["plan_centre_mm"]
            self.assertFalse(any(floorplan._seg_dist((cx, cy), a, b) <= 60 for a, b in walls), d)
        labels = [t.text for g in root.iter(f"{SVG_NS}g") if g.get("class") == "floor-label"
                  for t in g.iter(f"{SVG_NS}text")]
        self.assertIn("unassigned floor", labels)

    def test_continuous_wall_means_no_doorway(self):
        for cells, w, h in (two_rooms(0), (paint(152, 112, THREE_ROOMS), 152, 112)):
            out = self.export(cells, w, h)
            self.assertEqual(json.loads((out / "rooms.json").read_text())["doorways"], [])
            root = ET.fromstring((out / "floorplan.svg").read_bytes())
            self.assertEqual([e for e in root.iter(f"{SVG_NS}path") if e.get("class") == "door"], [])


class VectorFiles(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_three_room_svg_and_dxf(self):
        out = self.tmp / "plan"
        summary = floorplan.export(three_room_blob(), out, {"2": "Kitchen & Diner"})
        self.assertEqual(sorted(summary["files"]), ALL_FILES)
        root = assert_no_text_clashes(self, (out / "floorplan.svg").read_bytes())  # well-formed, names escaped
        self.assertEqual(root.tag, f"{SVG_NS}svg")
        vb = [float(v) for v in root.get("viewBox").split()]
        self.assertGreater(vb[2], 7100)  # millimetres: the house is 7.1 m wide
        self.assertLess(vb[2], 7100 + 2000)
        polys = svg_polygons(root)
        self.assertEqual(sorted(polys), ["1", "2", "3"])
        for seg, (ew, ed) in {"1": (4000, 3000), "2": (3000, 3000), "3": (7100, 2000)}.items():
            xs, ys = [p[0] for p in polys[seg]], [p[1] for p in polys[seg]]
            self.assertEqual(len(polys[seg]), 4)
            self.assertLessEqual(abs(max(xs) - min(xs) - ew), 50)
            self.assertLessEqual(abs(max(ys) - min(ys) - ed), 50)
        labels = {g.get("data-room"): " | ".join("".join(t.itertext()) for t in g.iter(f"{SVG_NS}text"))
                  for g in root.iter(f"{SVG_NS}g") if g.get("class") == "label"}
        self.assertIn("Room 1 | 4.00 × 3.00 m · 12.0 m² | 13' 1\" × 9' 10\" · 129 ft²", labels["1"])
        self.assertTrue(labels["2"].startswith("Kitchen & Diner | 3.00 × 3.00 m · 9.0 m²"), labels["2"])
        dims = [t.text for t in root.iter(f"{SVG_NS}text") if t.get("class") in ("dim-width", "dim-depth")]
        self.assertIn("4.00 m (13' 1\")", dims)
        self.assertIn("3.00 m (9' 10\")", dims)
        self.assertEqual(len(dims), 6)  # a width and a depth per room
        bar = next(g for g in root.iter(f"{SVG_NS}g") if g.get("id") == "scale-bar")
        self.assertEqual(float(bar.find(f"{SVG_NS}rect").get("width")), 1000)
        self.assertEqual(bar.find(f"{SVG_NS}text").text, "1 m")
        ids = {g.get("id") for g in root.iter(f"{SVG_NS}g")}
        self.assertTrue({"rooms", "walls", "doors", "dimensions", "labels", "dock", "scale-bar", "carpet"} <= ids)
        self.assertTrue(svg_wall_segments(root))

        text = (out / "floorplan.dxf").read_text()
        self.assertTrue(text.isascii())
        dxf = read_dxf(text)
        self.assertEqual(dxf["layers"], DXF_LAYERS)
        self.assertEqual(dxf["header"]["$ACADVER"], ["AC1009"])
        self.assertEqual(dxf["header"]["$INSUNITS"], ["4"])
        rooms = [e for e in dxf["entities"] if e["type"] == "POLYLINE" and e["layer"] == "ROOMS"]
        self.assertEqual(len(rooms), 3)
        self.assertTrue(all(e["flags"] & 1 and len(e["vertices"]) == 4 for e in rooms))
        dxf_boxes = sorted((round(max(v["xy"][0] for v in e["vertices"]) - min(v["xy"][0] for v in e["vertices"])),
                            round(max(v["xy"][1] for v in e["vertices"]) - min(v["xy"][1] for v in e["vertices"])))
                           for e in rooms)
        svg_boxes = sorted((round(max(p[0] for p in poly) - min(p[0] for p in poly)),
                            round(max(p[1] for p in poly) - min(p[1] for p in poly))) for poly in polys.values())
        self.assertEqual(dxf_boxes, svg_boxes)
        self.assertTrue([e for e in dxf["entities"] if e["type"] == "LINE" and e["layer"] == "WALLS"])
        texts = [e["text"] for e in dxf["entities"] if e["type"] == "TEXT"]
        self.assertTrue(all(e["layer"] == "TEXT" for e in dxf["entities"] if e["type"] == "TEXT"))
        self.assertIn("Room 1", texts)
        self.assertIn("4.00 x 3.00 m - 12.0 m2", texts)
        self.assertEqual(dxf["entities"][-1]["type"], "TEXT")  # dock label last; file ends cleanly
        self.assertTrue(text.endswith("  0\nEOF\n"))

        saved = json.loads((out / "rooms.json").read_text())
        self.assertEqual(saved["scale_factor"], 1.0)
        self.assertEqual(saved["plan"]["rotation_deg"], 0.0)
        self.assertEqual(len(saved["rooms"]["1"]["plan_polygon_mm"]), 4)

    def test_no_text_overlaps_and_no_dimension_line_through_a_label(self):
        # A 16 m long house: two 8 x 4 m rooms and a 1.5 x 1.2 m cupboard, plus the dock. Before the fix, the
        # cupboard's width and depth texts were drawn on top of each other.
        w, h = 330, 120
        rooms = [(1, 4, 4, 164, 84), (2, 166, 4, 326, 84), (3, 4, 86, 34, 110)]
        out = self.tmp / "small"
        floorplan.export(build_blob(paint(w, h, rooms), w, h, charger=((100 + 20) * 50, (120 + 20) * 50)), out,
                         {"1": "Living room", "2": "Kitchen", "3": "Linen cupboard"})
        root = assert_no_text_clashes(self, (out / "floorplan.svg").read_bytes())
        dimmed = {el.get("data-room") for el in root.iter(f"{SVG_NS}path") if el.get("class") == "dimension"}
        self.assertEqual(dimmed, {"1", "2"})  # the small room relies on its label for W x D
        small = next(g for g in root.iter(f"{SVG_NS}g") if g.get("class") == "label" and g.get("data-room") == "3")
        self.assertIn("1.50 × 1.20 m", " ".join("".join(t.itertext()) for t in small.iter(f"{SVG_NS}text")))
        walls = next(g for g in root.iter(f"{SVG_NS}g") if g.get("id") == "walls")
        self.assertLessEqual(float(walls.get("stroke-width")), 100)  # about an interior wall
        self.assertGreaterEqual(float(walls.get("stroke-width")), 80)


    def test_label_clears_a_large_hole_at_the_room_centre(self):
        # A 6 x 5 m room with a 1.4 x 1.0 m island (a table block) right where the centre label would go.
        w, h = 140, 120
        hole = lambda gx, gy: 56 <= gx < 84 and 50 <= gy < 70

        def inside(gx, gy):
            return 1 if 10 <= gx < 130 and 10 <= gy < 110 and not hole(gx, gy) else 0

        cells = walled(w, h, inside)
        for gy in range(h):
            for gx in range(w):
                if hole(gx, gy):
                    cells[gx + w * gy] = WALL
        out = self.tmp / "hole"
        floorplan.export(build_blob(cells, w, h), out, {"1": "Dining room"})
        root = assert_no_text_clashes(self, (out / "floorplan.svg").read_bytes())
        holes = [el for el in root.iter(f"{SVG_NS}polygon") if el.get("class") == "hole"]
        self.assertEqual(len(holes), 1)
        hpts = [tuple(float(v) for v in pair.split(",")) for pair in holes[0].get("points").split()]
        hbox = (min(p[0] for p in hpts), min(p[1] for p in hpts), max(p[0] for p in hpts), max(p[1] for p in hpts))
        label = next(g for g in root.iter(f"{SVG_NS}g") if g.get("class") == "label")
        boxes = [b for _, b in svg_text_boxes(label)]
        self.assertIn("Dining room", ["".join(t.itertext()) for t in label.iter(f"{SVG_NS}text")])
        for b in boxes:
            self.assertFalse(boxes_overlap(b, hbox), (b, hbox))
        dxf = read_dxf((out / "floorplan.dxf").read_text())
        name = next(e for e in dxf["entities"] if e["type"] == "TEXT" and e.get("text") == "Dining room")
        x, y = float(dict(name["codes"])[10]), float(dict(name["codes"])[20])
        svg_name = next(t for t in label.iter(f"{SVG_NS}text") if "".join(t.itertext()) == "Dining room")
        self.assertAlmostEqual(x, float(svg_name.get("x")), delta=0.2)  # the DXF label sits where the SVG one does
        self.assertAlmostEqual(y, -float(svg_name.get("y")), delta=0.2)


    def test_labels_scale_with_the_room_and_stay_readable_at_house_scale(self):
        # A 16 x 8 m house: one big room, a medium one and a 1.5 x 2.0 m bathroom.
        w, h = 340, 180
        cells = walled(w, h, lambda gx, gy: 1 if 10 <= gx < 230 and 10 <= gy < 170 else
                       2 if 232 <= gx < 330 and 52 <= gy < 170 else 3 if 232 <= gx < 262 and 10 <= gy < 50 else 0)
        out = self.tmp / "big"
        floorplan.export(build_blob(cells, w, h), out)
        root = assert_no_text_clashes(self, (out / "floorplan.svg").read_bytes())
        sizes = {}
        for g in root.iter(f"{SVG_NS}g"):
            if g.get("class") == "label":
                sizes[g.get("data-room")] = [float(t.get("font-size")) for t in g.iter(f"{SVG_NS}text")]
        house_long = 16000
        for seg, fs in sizes.items():
            self.assertGreaterEqual(min(fs), 0.0085 * house_long * 0.72 - 1, (seg, fs))  # readable zoomed out
        self.assertGreaterEqual(sizes["1"][0], sizes["2"][0])
        self.assertGreater(sizes["2"][0], sizes["3"][0])
        self.assertGreaterEqual(sizes["3"][0], 0.0085 * house_long - 1)
        self.assertGreaterEqual(sizes["1"][0], 200)


    def test_calibration_scales_every_length_area_and_dxf_coordinate(self):
        blob = three_room_blob()
        floorplan.export(blob, self.tmp / "plain")
        summary = floorplan.export(blob, self.tmp / "cal", calibrate="1000,2000 4600,2000=3650")
        f = 3650 / 3600
        self.assertAlmostEqual(f, 1.0139, places=4)
        self.assertAlmostEqual(summary["scale_factor"], f, places=6)
        a = json.loads((self.tmp / "plain" / "rooms.json").read_text())
        b = json.loads((self.tmp / "cal" / "rooms.json").read_text())
        self.assertEqual(b["scale_source"]["method"], "tape")
        self.assertEqual(b["scale_source"]["tape_mm"], 3650)
        self.assertEqual(b["scale_source"]["map_distance_mm"], 3600)
        for key in a["rooms"]:
            ra, rb = a["rooms"][key], b["rooms"][key]
            for k in ("width_mm", "depth_mm", "perimeter_mm"):
                self.assertLessEqual(abs(rb[k] - ra[k] * f), 1.5, (key, k))
            for k in ("area_m2", "carpet_m2"):
                self.assertLessEqual(abs(rb[k] - ra[k] * f * f), 0.011, (key, k))
            self.assertLessEqual(abs(rb["area_ft2"] - ra["area_ft2"] * f * f), 0.11)
            for pa, pb in zip(ra["plan_polygon_mm"], rb["plan_polygon_mm"]):
                self.assertLessEqual(abs(pb[0] - pa[0] * f) + abs(pb[1] - pa[1] * f), 0.2)
            self.assertEqual(ra["bbox_mm"], rb["bbox_mm"])  # robot map coordinates are not scaled
        for k in ("width_mm", "depth_mm"):
            self.assertLessEqual(abs(b["house"][k] - a["house"][k] * f), 1.5)
        for k in ("floor_area_m2", "room_area_m2"):
            self.assertLessEqual(abs(b["house"][k] - a["house"][k] * f * f), 0.011)
        da = dxf_numbers(read_dxf((self.tmp / "plain" / "floorplan.dxf").read_text()))
        db = dxf_numbers(read_dxf((self.tmp / "cal" / "floorplan.dxf").read_text()))
        self.assertEqual(len(da), len(db))
        self.assertGreater(len(da), 50)
        for x, y in zip(da, db):
            self.assertLessEqual(abs(y - x * f), 0.15, (x, y))
        ha = read_dxf((self.tmp / "plain" / "floorplan.dxf").read_text())["header"]
        hb = read_dxf((self.tmp / "cal" / "floorplan.dxf").read_text())["header"]
        for x, y in zip(ha["$EXTMAX"], hb["$EXTMAX"]):
            self.assertLessEqual(abs(float(y) - float(x) * f), 0.15)

    def test_calibration_with_doorways_scales_their_width(self):
        cells, w, h = two_rooms(18)
        blob = build_blob(cells, w, h)
        floorplan.export(blob, self.tmp / "plain")
        floorplan.export(blob, self.tmp / "cal", calibrate="0,0 0,3600=3650")
        a = json.loads((self.tmp / "plain" / "rooms.json").read_text())["doorways"][0]
        b = json.loads((self.tmp / "cal" / "rooms.json").read_text())["doorways"][0]
        self.assertLessEqual(abs(b["width_mm"] - a["width_mm"] * 3650 / 3600), 1)
        self.assertEqual(a["centre_mm"], b["centre_mm"])

    def test_out_of_range_or_malformed_calibration_is_refused_and_nothing_written(self):
        parent = self.tmp / "plans"
        parent.mkdir()
        for value, needle in (("0,0 3000,0=3600", "1.200"), ("0,0 3000,0=2500", "0.833"), ("0,0 3000,0", "wants"),
                              ("1,1 1,1=100", "different points")):
            with self.subTest(value):
                with self.assertRaisesRegex(ValueError, needle):
                    floorplan.export(three_room_blob(), parent / "out", calibrate=value)
                self.assertEqual(list(parent.iterdir()), [])
        self.assertAlmostEqual(floorplan.parse_calibration("-1.5,2 -1.5,3602=3650mm")["factor"], 3650 / 3600)


class VectorCli(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.raw = self.tmp / "three.raw.gz"
        self.raw.write_bytes(three_room_blob())

    def run_cli(self, *args: str) -> subprocess.CompletedProcess:
        env = {**os.environ, "ROBOROCK_AGENT_HOME": str(self.tmp / "home"), "PYTHONPATH": str(SRC)}
        return subprocess.run([sys.executable, "-m", "roborock_agent.cli", "floorplan", "--from-raw", str(self.raw),
                               *args], capture_output=True, text=True, env=env, timeout=120)

    def test_no_dxf_writes_no_dxf(self):
        out = self.tmp / "nodxf"
        proc = self.run_cli("--out", str(out), "--no-dxf")
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertEqual(sorted(p.name for p in out.iterdir()),
                         ["floorplan.png", "floorplan.svg", "map.raw.gz", "rooms.json"])
        self.assertNotIn("floorplan.dxf", json.loads(proc.stdout)["files"])

    def test_cli_calibrate_scales_and_refuses(self):
        out = self.tmp / "cal"
        proc = self.run_cli("--out", str(out), "--calibrate", "0,0 3600,0=3650")
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertAlmostEqual(json.loads(proc.stdout)["scale_factor"], 3650 / 3600, places=6)
        self.assertAlmostEqual(json.loads((out / "rooms.json").read_text())["scale_factor"], 3650 / 3600, places=6)

        bad = self.tmp / "bad"
        proc = self.run_cli("--out", str(bad), "--calibrate", "0,0 3000,0=3600")
        self.assertEqual(proc.returncode, 1)
        error = json.loads(proc.stdout)["error"]
        self.assertIn("refused", error)
        self.assertIn("1.200", error)
        self.assertFalse(bad.exists())
        self.assertFalse((self.tmp / "home" / "floorplans").exists())

    def test_calibrated_png_scale_bar_is_one_real_metre(self):
        grid = floorplan.decode(three_room_blob())
        result = floorplan.measure(grid)
        result["scale_factor"] = 1.1
        img = Image.open(io.BytesIO(floorplan.render_png(grid, result, 8))).convert("RGB")
        by = img.height - floorplan.FOOTER_PX + 10
        dark = [x for x in range(img.width) if img.getpixel((x, by)) == floorplan.TEXT_RGB]
        self.assertLessEqual(abs(max(dark) - min(dark) - round(1000 / 55 * 8)), 3)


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
