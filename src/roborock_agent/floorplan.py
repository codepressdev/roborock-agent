"""A dimensioned floor plan from the robot's raw 50 mm SLAM grid (not the rendered map picture).

decode() reads the raw map blob, measure() sizes every room along the house's own axes, render_png() draws a
true-scale picture, vectorize() traces and straightens the room outlines and finds doorways, render_svg() and
render_dxf() draw that plan, and export() writes everything into a private folder in one step (temp folder, then
rename). Pure Python plus Pillow: no numpy, and the DXF is written by hand.
"""

from __future__ import annotations

import gzip
import io
import json
import math
import os
import pathlib
import random
import re
import shutil
import tempfile
import time
import zlib
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from PIL import Image, ImageChops, ImageDraw

from . import config, mapviz

RESOLUTION_MM = 50
CELL_M2 = (RESOLUTION_MM / 1000) ** 2  # 0.0025 m² per cell
M2_TO_FT2 = 10.763910416709722
MM_PER_INCH = 25.4

# Raw block types, as in vacuum_map_parser_roborock.map_data_parser.RoborockBlockType.
BLOCK_IMAGE = 2
BLOCK_CARPET_MAP = 17
# Submap bits, as in RoborockSubmapType.
SUBMAP_CARPET = 1
SUBMAP_REMOVED = 8 | 16

# Cell kinds.
OUTSIDE, WALL, FLOOR, ROOM = 0, 1, 2, 3

TRIM_LOW, TRIM_HIGH = 0.02, 0.98  # trimmed extents: 2nd to 98th percentile
TRIM_SLOPE = 0.05  # percentile used to read the cell density at each tail
MAX_SAMPLES = 40_000  # cells per room used for the oriented extents
MAX_ANGLE_POINTS = 8_000
MAX_PNG_SIDE = 6_000
NEIGHBOUR_REACH = 4  # cells: walls are 1-3 cells thick
NEIGHBOUR_MIN_CONTACTS = 3
ACCURACY_NOTE = ("Each edge is accurate to about one map cell (±50 mm). Furniture standing against a wall hides "
                 "that wall from the LiDAR, so a room can measure small. Check important sizes with a tape measure "
                 "or an iPhone RoomPlan scan.")


def _kind_table() -> bytes:
    """Cell byte to kind, following vacuum_map_parser_roborock.image_parser."""
    out = bytearray(256)
    for p in range(256):
        if p == 0x00:
            out[p] = OUTSIDE
        elif p in (0xFF, 0x07):  # the parser's MAP_INSIDE and MAP_SCAN: floor without a room
            out[p] = FLOOR
        elif p & 0x07 == 1:
            out[p] = WALL
        elif p & 0x07 == 7:
            out[p] = ROOM
        else:  # p & 7 == 0 is unsegmented floor; other low bits are unknown and treated as floor
            out[p] = FLOOR
    return bytes(out)


def _room_table() -> bytes:
    out = bytearray(256)
    for p in range(256):
        if p & 0x07 == 7 and p not in (0xFF, 0x07):
            out[p] = (p & 0xFF) >> 3
    return bytes(out)


KIND_TABLE = _kind_table()
ROOM_TABLE = _room_table()


@dataclass
class Grid:
    """The decoded 50 mm grid. Row 0 is the bottom row; cell index = gx + width * gy."""

    width: int
    height: int
    left: int  # map cells from the map origin to column 0
    top: int  # map cells from the map origin to row 0 (the parser's "top"; y grows up)
    kind: bytes  # one of OUTSIDE, WALL, FLOOR, ROOM per cell
    room: bytes  # room id per cell, 0 when the cell is not in a room
    carpet: bytes  # 1 per carpeted cell
    has_carpet_block: bool = False
    charger: tuple[float, float] | None = None
    robot: tuple[float, float, float | None] | None = None
    virtual_walls: list[list[float]] = field(default_factory=list)
    no_go_areas: list[list[float]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def _dims(self) -> SimpleNamespace:
        return SimpleNamespace(scale=1, left=self.left, top=self.top, height=self.height)

    def cell_mm(self, gx: int, gy: int) -> tuple[int, int]:
        """Map millimetres of a cell, with mapviz.to_mm's origin and y-up convention."""
        return mapviz.to_mm(self._dims(), gx, self.height - 1 - gy)

    def mm_cell(self, x: float, y: float) -> tuple[float, float]:
        """Inverse of cell_mm, as fractional cell coordinates."""
        return x / RESOLUTION_MM - self.left, y / RESOLUTION_MM - self.top


# ---- decoding ---------------------------------------------------------------------
def _i16(b: bytes, at: int) -> int:
    return b[at] | (b[at + 1] << 8)


def _i32(b: bytes, at: int) -> int:
    return b[at] | (b[at + 1] << 8) | (b[at + 2] << 16) | (b[at + 3] << 24)


def unpack(raw: bytes) -> bytes:
    """The plain map bytes from a gzip or plain blob."""
    if not isinstance(raw, (bytes, bytearray)) or not raw:
        raise ValueError("Map blob is empty.")
    raw = bytes(raw)
    if raw[:2] == b"\x1f\x8b":
        try:
            return gzip.decompress(raw)
        except (OSError, EOFError, zlib.error) as exc:
            raise ValueError(f"Map blob is not valid gzip: {exc}") from exc
    return raw


def _walk(raw: bytes) -> list[tuple[int, bytes, bytes]]:
    """(type, header, data) for every block, checking every length against the blob."""
    if len(raw) < 4:
        raise ValueError("Map blob is truncated: no map header.")
    header_len = _i16(raw, 0x02)
    if header_len < 4 or header_len > len(raw):
        raise ValueError(f"Map blob is truncated or corrupt: map header length {header_len}, blob {len(raw)} bytes.")
    blocks = []
    pos = header_len
    while pos < len(raw):
        if pos + 8 > len(raw):
            raise ValueError(f"Map blob is truncated: block header at byte {pos} is incomplete.")
        btype = _i16(raw, pos)
        hlen = _i16(raw, pos + 0x02)
        dlen = _i32(raw, pos + 0x04)
        if hlen < 8:
            raise ValueError(f"Map blob is corrupt: block at byte {pos} has header length {hlen}.")
        end = pos + hlen + dlen
        if end > len(raw):
            raise ValueError(f"Map blob is truncated: block type {btype} at byte {pos} needs {end} bytes, "
                             f"blob has {len(raw)}.")
        blocks.append((btype, raw[pos:pos + hlen], raw[pos + hlen:end]))
        pos = end
    return blocks


def _library_objects(plain: bytes) -> dict[str, Any]:
    """Charger, robot, virtual walls and no-go areas from the same parser python-roborock uses."""
    from roborock.map.map_parser import MapParser, MapParserConfig

    md = MapParser(MapParserConfig(drawables=[], map_scale=1)).parse(plain).map_data
    out: dict[str, Any] = {}
    if md.charger is not None:
        out["charger"] = (float(md.charger.x), float(md.charger.y))
    if md.vacuum_position is not None:
        p = md.vacuum_position
        out["robot"] = (float(p.x), float(p.y), None if p.a is None else float(p.a))
    out["virtual_walls"] = [[float(w.x0), float(w.y0), float(w.x1), float(w.y1)] for w in (md.walls or [])]
    out["no_go_areas"] = [[float(v) for v in (a.x0, a.y0, a.x1, a.y1, a.x2, a.y2, a.x3, a.y3)]
                          for a in (md.no_go_areas or [])]
    return out


def decode(raw: bytes) -> Grid:
    """Decode a raw map blob (gzip or plain) into a Grid. Raises ValueError on a truncated or unusable blob."""
    plain = unpack(raw)
    image = None
    submap = None
    for btype, header, data in _walk(plain):
        if btype == BLOCK_IMAGE:
            image = (header, data)
        elif btype == BLOCK_CARPET_MAP:
            submap = data
    if image is None:
        raise ValueError("Map blob has no IMAGE block (the 50 mm grid), so there is nothing to measure.")
    header, data = image
    hlen = len(header)
    if hlen < 24:
        raise ValueError(f"Map IMAGE block header is too short ({hlen} bytes).")
    top, left = _i32(header, hlen - 16), _i32(header, hlen - 12)
    height, width = _i32(header, hlen - 8), _i32(header, hlen - 4)
    if width <= 0 or height <= 0:
        raise ValueError("Map IMAGE block is empty (zero width or height).")
    if width * height > len(data):
        raise ValueError(f"Map IMAGE block is truncated: {width} x {height} cells need {width * height} bytes, "
                         f"block has {len(data)}.")
    cells = data[:width * height]
    kind = bytearray(cells.translate(KIND_TABLE))
    room = bytearray(cells.translate(ROOM_TABLE))
    carpet = bytearray(width * height)
    if submap is not None:
        for i, v in enumerate(submap[:width * height]):
            if v & SUBMAP_REMOVED:  # erased in the app: the parser draws these as outside
                kind[i] = OUTSIDE
                room[i] = 0
            elif v & SUBMAP_CARPET and kind[i] in (FLOOR, ROOM):
                carpet[i] = 1
    grid = Grid(width, height, left, top, bytes(kind), bytes(room), bytes(carpet), has_carpet_block=submap is not None)
    try:
        objects = _library_objects(plain)
    except Exception as exc:  # the grid is still good; only the extras are lost
        grid.warnings.append(f"The map library could not read dock, robot, virtual walls or no-go areas "
                             f"({type(exc).__name__}).")
    else:
        grid.charger = objects.get("charger")
        grid.robot = objects.get("robot")
        grid.virtual_walls = objects["virtual_walls"]
        grid.no_go_areas = objects["no_go_areas"]
    if submap is None:
        grid.warnings.append("No carpet layer in the map.")
    if grid.charger is None:
        grid.warnings.append("No dock position in the map.")
    return grid


# ---- measuring --------------------------------------------------------------------
def box_quantiles(centres: list[float], qs: list[float]) -> list[float]:
    """Quantiles of cell centres when each cell's mass is spread evenly over its own one-cell width.

    The spread makes a grid-aligned room and a rotated one behave alike: for a straight edge, the distribution is
    exactly flat right up to the edge. Exact, in one pass over the sorted centres.
    """
    us = sorted(centres)
    n = len(us)
    targets = sorted((q * n, k) for k, q in enumerate(qs))
    out = [0.0] * len(qs)
    i = j = active = t = 0
    mass, x = 0.0, us[0] - 0.5
    while t < len(targets):
        nxt = min(us[i] - 0.5 if i < n else math.inf, us[j] + 0.5 if j < n else math.inf)
        if nxt == math.inf:
            nxt = x
        gain = active * (nxt - x)
        while t < len(targets) and (targets[t][0] <= mass + gain or nxt == x and i >= n and j >= n):
            want, k = targets[t]
            out[k] = x + (want - mass) / active if active else x
            t += 1
        mass += gain
        x = nxt
        while i < n and us[i] - 0.5 == x:
            active += 1
            i += 1
        while j < n and us[j] + 0.5 == x:
            active -= 1
            j += 1
    return out


def trimmed_extent(values: list[float]) -> tuple[float, float]:
    """Edges (in cells) of a set of cell centres along one axis, ignoring stray outliers.

    Each cell is spread over its own width, the 2nd and 98th percentiles are taken, and each edge is then pushed
    out by the cell density measured just inside it (between the 2nd and 5th, or 95th and 98th, percentiles).
    For a straight-edged room this recovers the true edge, for any rotation, while a few stray cells barely move
    a percentile at all.
    """
    if not values:
        return 0.0, 0.0
    if len(values) < 50:
        return min(values) - 0.5, max(values) + 0.5
    p_lo, p_lo2, p_hi2, p_hi = box_quantiles(values, [TRIM_LOW, TRIM_SLOPE, 1 - TRIM_SLOPE, TRIM_HIGH])
    k = TRIM_LOW / (TRIM_SLOPE - TRIM_LOW)
    return p_lo - (p_lo2 - p_lo) * k, p_hi + (p_hi - p_hi2) * k


def _rotate(points: list[tuple[int, int]], angle_deg: float) -> tuple[list[float], list[float]]:
    """Coordinates along the house's axes: u along the dominant direction, v across it."""
    if angle_deg == 0:
        return [float(x) for x, _ in points], [float(y) for _, y in points]
    c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    return [x * c + y * s for x, y in points], [y * c - x * s for x, y in points]


def _oriented_size(points: list[tuple[int, int]], angle_deg: float, seed: int) -> tuple[float, float]:
    """Width and depth in cells along the house's axes."""
    if len(points) > MAX_SAMPLES:
        points = random.Random(seed).sample(points, MAX_SAMPLES)
    us, vs = _rotate(points, angle_deg)
    u0, u1 = trimmed_extent(us)
    v0, v1 = trimmed_extent(vs)
    return u1 - u0, v1 - v0


def _axis_score(points: list[tuple[int, int]], angle_deg: float) -> float:
    """How strongly the points line up along both axes at this rotation (sum of squared histogram bins)."""
    c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    hu: dict[int, int] = {}
    hv: dict[int, int] = {}
    for x, y in points:
        u = math.floor(x * c + y * s)
        v = math.floor(y * c - x * s)
        hu[u] = hu.get(u, 0) + 1
        hv[v] = hv.get(v, 0) + 1
    return float(sum(n * n for n in hu.values()) + sum(n * n for n in hv.values()))


def dominant_angle(points: list[tuple[int, int]]) -> float:
    """The house's main wall direction in degrees, in (-45, 45]: walls run along this angle and at right angles."""
    if len(points) > MAX_ANGLE_POINTS:
        points = random.Random(0).sample(points, MAX_ANGLE_POINTS)

    def norm(a: float) -> float:
        a = a % 90.0
        return a - 90.0 if a > 45.0 else a

    best = max((_axis_score(points, a), -abs(norm(a)), a) for a in range(0, 90))[2]
    fine = [best + d / 10 for d in range(-10, 11)]
    best = max((_axis_score(points, a), -abs(norm(a)), a) for a in fine)[2]
    return round(norm(best), 1)


def _names_lookup(names: dict | None) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for key, value in (names or {}).items():
        try:
            seg = int(key)
        except (TypeError, ValueError):
            continue
        if isinstance(value, str):
            out[seg] = {"app_name": value, "aliases": []}
        elif isinstance(value, dict):
            out[seg] = {"app_name": value.get("app_name") or value.get("name"),
                        "aliases": list(value.get("aliases") or [])}
    return out


def ft_in(mm: float) -> str:
    """12' 4\" style feet and inches."""
    inches = round(mm / MM_PER_INCH)
    return f"{inches // 12}' {inches % 12}\""


def _mm(cells: float) -> int:
    return int(round(cells * RESOLUTION_MM))


def measure(grid: Grid, names: dict | None = None) -> dict[str, Any]:
    """Per-room area, oriented width x depth, perimeter, bounding box and neighbours, plus house totals."""
    w, h = grid.width, grid.height
    kind, room = grid.kind, grid.room
    warnings = list(grid.warnings)
    lookup = _names_lookup(names)

    room_cells: dict[int, list[tuple[int, int]]] = {}
    floor_cells: list[tuple[int, int]] = []
    wall_cells: list[tuple[int, int]] = []
    edges: dict[int, int] = {}
    contacts: dict[tuple[int, int], int] = {}
    carpet_cells: dict[int, int] = {}
    unsegmented = 0
    ox, oy = grid.left, grid.top
    steps = ((1, 1, 0), (-1, -1, 0), (w, 0, 1), (-w, 0, -1))
    for gy in range(h):
        row0 = gy * w
        krow = kind[row0:row0 + w]
        if not krow.strip(b"\x00"):
            continue
        for gx in range(w):
            k = krow[gx]
            if k == OUTSIDE:
                continue
            pt = (gx + ox, gy + oy)
            if k == WALL:
                wall_cells.append(pt)
                continue
            floor_cells.append(pt)
            i = row0 + gx
            seg = room[i]
            if not seg:
                unsegmented += 1
                continue
            room_cells.setdefault(seg, []).append(pt)
            if grid.carpet[i]:
                carpet_cells[seg] = carpet_cells.get(seg, 0) + 1
            for d, dx, dy in steps:
                nx, ny = gx + dx, gy + dy
                if not (0 <= nx < w and 0 <= ny < h) or room[i + d] != seg:
                    edges[seg] = edges.get(seg, 0) + 1
                else:
                    continue
                # Look across a wall or an unsegmented strip for the room on the other side.
                j, jx, jy = i, gx, gy
                for _ in range(NEIGHBOUR_REACH):
                    j, jx, jy = j + d, jx + dx, jy + dy
                    if not (0 <= jx < w and 0 <= jy < h) or kind[j] == OUTSIDE:
                        break
                    other = room[j]
                    if other and other != seg:
                        pair = (min(seg, other), max(seg, other))
                        contacts[pair] = contacts.get(pair, 0) + 1
                        break

    if len(wall_cells) >= 20:
        angle = dominant_angle(wall_cells)
    else:
        floor_set = set(floor_cells)
        boundary = [(x, y) for x, y in floor_cells
                    if not {(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)} <= floor_set]
        angle = dominant_angle(boundary) if len(boundary) >= 20 else 0.0
        warnings.append("Too few wall cells to read the house orientation from walls; "
                        + ("used the floor outline instead." if len(boundary) >= 20 else "assumed 0°."))
    shrink = abs(math.cos(math.radians(angle))) + abs(math.sin(math.radians(angle)))

    neighbours: dict[int, list[int]] = {}
    for (a, b), n in contacts.items():
        if n >= NEIGHBOUR_MIN_CONTACTS:
            neighbours.setdefault(a, []).append(b)
            neighbours.setdefault(b, []).append(a)

    rooms: dict[str, dict[str, Any]] = {}
    for seg in sorted(room_cells):
        pts = room_cells[seg]
        n = len(pts)
        wc, dc = _oriented_size(pts, angle, seg)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        cx, cy = sum(xs) / n, sum(ys) / n
        label = min(pts, key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2)  # a cell inside the room
        info = lookup.get(seg, {})
        area = n * CELL_M2
        rooms[str(seg)] = {
            "id": seg,
            "name": info.get("app_name") or f"Room {seg}",
            "aliases": info.get("aliases", []),
            "area_m2": round(area, 2),
            "area_ft2": round(area * M2_TO_FT2, 1),
            "width_mm": _mm(wc),
            "depth_mm": _mm(dc),
            "width_ft_in": ft_in(_mm(wc)),
            "depth_ft_in": ft_in(_mm(dc)),
            "perimeter_mm": _mm(edges.get(seg, 0) / shrink),
            "bbox_mm": [min(xs) * RESOLUTION_MM, min(ys) * RESOLUTION_MM,
                        max(xs) * RESOLUTION_MM, max(ys) * RESOLUTION_MM],
            "label_mm": [label[0] * RESOLUTION_MM, label[1] * RESOLUTION_MM],
            "carpet_m2": round(carpet_cells.get(seg, 0) * CELL_M2, 2),
            "cells": n,
            "neighbours": sorted(neighbours.get(seg, [])),
        }
    if not rooms:
        warnings.append("No segmented rooms in the map, so only house totals are measured. "
                        "Let the robot divide the map into rooms in the Roborock app, then run this again.")
    missing = sorted(seg for seg in lookup if str(seg) not in rooms)
    if missing and rooms:
        warnings.append(f"Rooms named in the app but not in the map grid: {', '.join(map(str, missing))}.")

    room_total = sum(len(pts) for pts in room_cells.values())
    house: dict[str, Any] = {
        "dominant_angle_deg": angle,
        "floor_area_m2": round(len(floor_cells) * CELL_M2, 2),
        "floor_area_ft2": round(len(floor_cells) * CELL_M2 * M2_TO_FT2, 1),
        "room_area_m2": round(room_total * CELL_M2, 2),
        "room_area_ft2": round(room_total * CELL_M2 * M2_TO_FT2, 1),
        "unsegmented_floor_m2": round(unsegmented * CELL_M2, 2),
        "rooms": len(rooms),
    }
    if floor_cells:
        hw, hd = _oriented_size(floor_cells, angle, 0)
        xs = [p[0] for p in floor_cells]
        ys = [p[1] for p in floor_cells]
        house.update({
            "width_mm": _mm(hw), "depth_mm": _mm(hd),
            "width_ft_in": ft_in(_mm(hw)), "depth_ft_in": ft_in(_mm(hd)),
            "bbox_mm": [min(xs) * RESOLUTION_MM, min(ys) * RESOLUTION_MM,
                        max(xs) * RESOLUTION_MM, max(ys) * RESOLUTION_MM],
        })
    else:
        warnings.append("The map grid has no floor cells.")
    return {
        "resolution_mm": RESOLUTION_MM,
        "units": "millimetres in map coordinates (x across, y up, as in `map`); areas in m² and ft²",
        "accuracy": ACCURACY_NOTE,
        "house": house,
        "rooms": rooms,
        "dock_mm": list(grid.charger) if grid.charger else None,
        "robot_mm": list(grid.robot) if grid.robot else None,
        "virtual_walls_mm": grid.virtual_walls,
        "no_go_areas_mm": grid.no_go_areas,
        "warnings": warnings,
    }


# ---- picture ----------------------------------------------------------------------
OUTSIDE_RGB = (255, 255, 255)
WALL_RGB = (38, 38, 42)
FLOOR_RGB = (238, 234, 226)
HATCH_RGB = (150, 130, 110)
TEXT_RGB = (30, 30, 34)
DOCK_RGB = (200, 40, 40)
ROOM_TINTS = [(242, 226, 205), (214, 230, 242), (222, 238, 214), (240, 220, 226), (230, 222, 242),
              (242, 238, 204), (210, 236, 234), (238, 224, 212), (224, 232, 220), (236, 230, 238)]
MARGIN_PX = 24
FOOTER_PX = 44


def _content_box(grid: Grid) -> tuple[int, int, int, int]:
    """Columns and rows (inclusive) holding anything but outside, with a one-cell border."""
    w, h = grid.width, grid.height
    rows = [gy for gy in range(h) if grid.kind[gy * w:(gy + 1) * w].strip(b"\x00")]
    if not rows:
        return 0, 0, w - 1, h - 1
    x0, x1 = w, -1
    for gy in rows:
        row = grid.kind[gy * w:(gy + 1) * w]
        stripped = row.lstrip(b"\x00")
        x0 = min(x0, w - len(stripped))
        x1 = max(x1, len(row.rstrip(b"\x00")) - 1)
    return max(0, x0 - 1), max(0, rows[0] - 1), min(w - 1, x1 + 1), min(h - 1, rows[-1] + 1)


def fit_px_per_cell(grid: Grid, px_per_cell: int) -> int:
    x0, y0, x1, y1 = _content_box(grid)
    side = max(x1 - x0 + 1, y1 - y0 + 1)
    return max(1, min(px_per_cell, MAX_PNG_SIDE // side))


def render_png(grid: Grid, rooms: dict[str, Any], px_per_cell: int = 8) -> bytes:
    """True-scale floor plan: px_per_cell pixels for every 50 mm cell, room labels, a 1 m scale bar and the dock.

    `rooms` is measure()'s result (or just its "rooms" dict).
    """
    room_info = rooms.get("rooms", rooms) if isinstance(rooms, dict) else {}
    ppc = int(px_per_cell)
    if ppc < 1:
        raise ValueError("px_per_cell must be at least 1.")
    w = grid.width
    x0, y0, x1, y1 = _content_box(grid)
    cw, ch = x1 - x0 + 1, y1 - y0 + 1

    # One pixel per cell first (top row of the picture = highest gy), then scale up with no smoothing.
    palette = bytearray(256 * 3)
    for idx, rgb in ((OUTSIDE, OUTSIDE_RGB), (WALL, WALL_RGB), (FLOOR, FLOOR_RGB)):
        palette[idx * 3:idx * 3 + 3] = bytes(rgb)
    for seg in range(1, 32):
        palette[(3 + seg) * 3:(3 + seg) * 3 + 3] = bytes(ROOM_TINTS[(seg - 1) % len(ROOM_TINTS)])
    small = bytearray()
    carpet = bytearray()
    for gy in range(y1, y0 - 1, -1):
        a, b = gy * w + x0, gy * w + x1 + 1
        small.extend(3 + r if k == ROOM and r else k for k, r in zip(grid.kind[a:b], grid.room[a:b]))
        carpet.extend(255 if c else 0 for c in grid.carpet[a:b])
    img = Image.frombytes("P", (cw, ch), bytes(small))
    img.putpalette(bytes(palette))
    img = img.convert("RGB").resize((cw * ppc, ch * ppc), Image.NEAREST)
    if any(carpet):
        mask = Image.frombytes("L", (cw, ch), bytes(carpet)).resize(img.size, Image.NEAREST)
        hatch = Image.new("L", img.size, 0)
        hd = ImageDraw.Draw(hatch)
        step = max(4, ppc)
        for off in range(-img.height, img.width, step):
            hd.line([(off, img.height), (off + img.height, 0)], fill=110, width=1)
        img = Image.composite(Image.new("RGB", img.size, HATCH_RGB), img, ImageChops.multiply(mask, hatch))

    canvas = Image.new("RGB", (img.width + 2 * MARGIN_PX, img.height + 2 * MARGIN_PX + FOOTER_PX), OUTSIDE_RGB)
    canvas.paste(img, (MARGIN_PX, MARGIN_PX))
    d = ImageDraw.Draw(canvas)

    def to_px(x_mm: float, y_mm: float) -> tuple[float, float]:
        gx, gy = grid.mm_cell(x_mm, y_mm)
        return MARGIN_PX + (gx - x0 + 0.5) * ppc, MARGIN_PX + (y1 - gy + 0.5) * ppc

    size = max(11, min(32, int(ppc * 2)))
    font, small_font = mapviz._font(size), mapviz._font(max(10, int(size * 0.8)))
    for r in room_info.values():
        lx, ly = to_px(*r["label_mm"])
        lines = [(r["name"], font),
                 (f"{r['width_mm'] / 1000:.2f} × {r['depth_mm'] / 1000:.2f} m · {r['area_m2']:.1f} m²", small_font),
                 (f"{r['width_ft_in']} × {r['depth_ft_in']} · {r['area_ft2']:.0f} ft²", small_font)]
        heights = [d.textbbox((0, 0), t, font=f)[3] + 3 for t, f in lines]
        y = ly - sum(heights) / 2
        for (text, f), lh in zip(lines, heights):
            tw = d.textlength(text, font=f)
            d.text((lx - tw / 2, y), text, fill=TEXT_RGB, font=f, stroke_width=2, stroke_fill=(255, 255, 255))
            y += lh

    if grid.charger:
        dx, dy = to_px(*grid.charger)
        rad = max(5, ppc)
        d.ellipse([dx - rad, dy - rad, dx + rad, dy + rad], fill=DOCK_RGB, outline=(255, 255, 255), width=2)
        d.text((dx + rad + 4, dy - size / 2), "dock", fill=DOCK_RGB, font=small_font,
               stroke_width=2, stroke_fill=(255, 255, 255))

    factor = float(rooms.get("scale_factor", 1.0)) if isinstance(rooms, dict) else 1.0
    bar = int(round(1000 / (RESOLUTION_MM * factor) * ppc))  # 1 m after any tape calibration
    bx, by = MARGIN_PX, canvas.height - FOOTER_PX + 8
    d.rectangle([bx, by, bx + bar, by + 5], fill=TEXT_RGB)
    for tick in (bx, bx + bar):
        d.line([(tick, by - 4), (tick, by + 9)], fill=TEXT_RGB, width=2)
    d.text((bx + bar + 8, by - 6), "1 m", fill=TEXT_RGB, font=small_font)
    note = f"1 cell = {RESOLUTION_MM} mm = {ppc} px · sizes ±{RESOLUTION_MM} mm"
    if abs(factor - 1) > 1e-9:
        note += f" · tape-calibrated ×{factor:.4f}"
    d.text((bx, by + 14), note, fill=(110, 110, 116), font=mapviz._font(11))
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


# ---- vector plan ------------------------------------------------------------------
# Every room outline is traced from the cell grid, simplified (Douglas-Peucker), then straightened: an edge within
# SNAP_DEG of the house's axes is snapped to that axis and refitted to all the cells along it, while other edges
# keep their own direction. Geometry is worked out in cells in the "plan frame" (the map turned so the house's
# dominant wall direction is horizontal) and only turned into millimetres at the end.
DP_TOL_CELLS = 1.0  # Douglas-Peucker tolerance
SNAP_DEG = 10.0  # edges this close to the house axes are snapped onto them; others stay as they are
NOISE_CELLS = 2.2  # ...as are short edges whose ends are within the map's ±1 cell of an axis line
NOISE_MAX_DEG = 30.0  # (but never one steeper than this)
JOG_CELLS = 2.5  # shorter simplified edges are noise between their neighbours, not walls of their own
STEP_CELLS = 6.0  # a shorter unsnapped edge between two parts of one wall, or between two snapped walls, is
#                   a step of the cell staircase or a rounded corner, not a wall
DIAG_RUN_TOL_CELLS = 1.5  # a run of simplified edges this close to one diagonal chord is one diagonal wall
DIAG_MERGE_DEG = 8.0  # neighbouring unsnapped edges this close in direction are one wall
HOLE_MIN_CELLS = 100  # 0.25 m²: smaller islands inside a room are not drawn
CARPET_MIN_CELLS = 40  # 0.1 m²
STRAIGHTEN_MIN_CELLS = 20  # smaller outlines are only simplified
CORNER_ROUND_CELLS = 1.6  # an unsnapped edge hugging the corner of two square walls this closely is a rounded corner
CORNER_REACH_CELLS = 4.0  # a straightened corner further than this from the traced one is not trusted
NOTCH_MIN_CELLS = 1.5  # a perpendicular step at least this long can be the side of a real notch...
NOTCH_RUN_CELLS = 6.0  # ...when the wall runs straight for this long on both sides of it...
NOTCH_RMS_CELLS = 0.4  # ...(no more than this far off its own line, on average)...
NOTCH_OFFSET_CELLS = 1.5  # ...and the two sides are this far apart: a 2-cell (100 mm) notch survives, ±1-cell noise not
FLOOR_REGION_MIN_CELLS = 200  # 0.5 m²: unsegmented floor regions this big are drawn as "unassigned floor"
FLOOR_LABEL0 = 32  # vector labels: 1..31 are rooms, 32.. unassigned floor regions
DOOR_MIN_MM = 300  # narrower contacts between rooms are map noise, not openings
DOOR_STRIP_CELLS = 2  # rooms this many unsegmented cells apart (and no wall) still meet at a doorway
DOOR_PERP_CELLS = 2.5  # room outline edges this close to a doorway line are left out of the wall stroke there
EXTERIOR_REACH = 3  # wall cells further than this from every room are drawn as walls of their own
EXTERIOR_MIN_CELLS = 4
WALL_STROKE_CELLS = 1.8  # 90 mm, about an interior wall
WALL_BAND_CELLS = 3.0  # 150 mm light band under the stroke: fills the gap between two rooms' outlines at a wall
DIM_MIN_ROOM_MM = 2000  # rooms narrower or shallower than this get no dimension lines (the label carries W x D)
DIM_OFFSET_MM = 200  # dimension lines run this far inside the room's top and left edges
CHAR_W = 0.62  # estimated text width per character, in font sizes
CALIBRATION_RANGE = (0.9, 1.1)

Pt = tuple[float, float]


def _left_turn_score(prev: tuple[int, int] | None, cur: tuple[int, int], nxt: tuple[int, int]) -> int:
    if prev is None:
        return 0
    ax, ay = cur[0] - prev[0], cur[1] - prev[1]
    bx, by = nxt[0] - cur[0], nxt[1] - cur[1]
    cross = ax * by - ay * bx
    return 2 if cross > 0 else 1 if cross == 0 else 0


def _chain(edges: dict[tuple[int, int], list[tuple[int, int]]]) -> list[list[tuple[int, int]]]:
    """Closed loops from directed unit edges with the inside on the left.

    Where two loops touch at a corner, the left turn is taken, so cells that touch only diagonally get separate
    loops (4-connectivity). Each loop starts at a corner with a single way out, so it closes on itself.
    """
    loops = []
    while edges:
        start = next((k for k, v in edges.items() if len(v) == 1), next(iter(edges)))
        loop, prev, cur = [start], None, start
        while True:
            outs = edges[cur]
            nxt = max(outs, key=lambda e: _left_turn_score(prev, cur, e)) if len(outs) > 1 else outs[0]
            outs.remove(nxt)
            if not outs:
                del edges[cur]
            prev, cur = cur, nxt
            if cur == start:
                break
            loop.append(cur)
            if cur not in edges:  # cannot happen for a well-formed boundary; never loop forever
                break
        loops.append(loop)
    return loops


def _add_cell_edges(edges: dict, gx: int, gy: int, left: bool, right: bool, below: bool, above: bool) -> None:
    """Boundary edges of one cell on corner lattice points; corner (i, j) is the lower-left corner of cell (i, j)."""
    if below:
        edges.setdefault((gx, gy), []).append((gx + 1, gy))
    if right:
        edges.setdefault((gx + 1, gy), []).append((gx + 1, gy + 1))
    if above:
        edges.setdefault((gx + 1, gy + 1), []).append((gx, gy + 1))
    if left:
        edges.setdefault((gx, gy + 1), []).append((gx, gy))


def _label_loops(labels: bytes, w: int, h: int, grid: Grid | None = None,
                 contacts: dict | None = None) -> dict[int, list[list[tuple[int, int]]]]:
    """Boundary loops of every non-zero label, in one pass over the grid.

    With `grid` and `contacts`, also records where two different labels (rooms, or unassigned floor regions) meet
    with no wall between them (directly, or across at most DOOR_STRIP_CELLS unlabelled floor cells):
    contacts[(a, b)] gets the midpoints, in grid cells.
    """
    per: dict[int, dict] = {}
    zero = bytes(w)
    for gy in range(h):
        row0 = gy * w
        row = labels[row0:row0 + w]
        if not row.strip(b"\x00"):
            continue
        below = labels[row0 - w:row0] if gy > 0 else zero
        above = labels[row0 + w:row0 + 2 * w] if gy < h - 1 else zero
        for gx in range(w):
            lab = row[gx]
            if not lab:
                continue
            l_ = gx == 0 or row[gx - 1] != lab
            r_ = gx == w - 1 or row[gx + 1] != lab
            b_ = below[gx] != lab
            a_ = above[gx] != lab
            if not (l_ or r_ or b_ or a_):
                continue
            _add_cell_edges(per.setdefault(lab, {}), gx, gy, l_, r_, b_, a_)
            if contacts is not None:
                if r_:
                    _contact_walk(labels, grid, contacts, gx, gy, 1, 0, lab)
                if a_:
                    _contact_walk(labels, grid, contacts, gx, gy, 0, 1, lab)
    return {lab: _chain(edges) for lab, edges in per.items()}


def _contact_walk(labels: bytes, grid: Grid, contacts: dict, gx: int, gy: int, dx: int, dy: int, seg: int) -> None:
    w, h = grid.width, grid.height
    for k in range(1, DOOR_STRIP_CELLS + 2):
        x, y = gx + dx * k, gy + dy * k
        if not (0 <= x < w and 0 <= y < h):
            return
        i = x + w * y
        other = labels[i]
        if other:
            if other != seg:
                pair = (min(seg, other), max(seg, other))
                contacts.setdefault(pair, []).append((gx + dx * k / 2, gy + dy * k / 2))
            return
        if grid.kind[i] != FLOOR:  # a wall, or outside: no doorway here
            return


def _set_loops(cells: set[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    edges: dict = {}
    for x, y in cells:
        _add_cell_edges(edges, x, y, (x - 1, y) not in cells, (x + 1, y) not in cells,
                        (x, y - 1) not in cells, (x, y + 1) not in cells)
    return _chain(edges)


def _area(poly: list[Pt]) -> float:
    """Signed area (positive counter-clockwise)."""
    s = 0.0
    for k in range(len(poly)):
        x0, y0 = poly[k - 1]
        x1, y1 = poly[k]
        s += x0 * y1 - x1 * y0
    return s / 2


def _inside(pt: Pt, poly: list[Pt]) -> bool:
    x, y = pt
    hit = False
    for k in range(len(poly)):
        x0, y0 = poly[k - 1]
        x1, y1 = poly[k]
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            hit = not hit
    return hit


def _seg_dist(p: Pt, a: Pt, b: Pt) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    n2 = dx * dx + dy * dy
    t = 0.0 if n2 == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / n2))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def _dp(pts: list[Pt], idx: list[int], tol: float) -> list[int]:
    """Douglas-Peucker over pts[idx[0]] .. pts[idx[-1]]; returns the kept indices, both ends included."""
    keep = {0, len(idx) - 1}
    stack = [(0, len(idx) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        pa, pb = pts[idx[a]], pts[idx[b]]
        best, at = -1.0, a
        for k in range(a + 1, b):
            d = _seg_dist(pts[idx[k]], pa, pb)
            if d > best:
                best, at = d, k
        if best > tol:
            keep.add(at)
            stack += [(a, at), (at, b)]
    return [idx[k] for k in sorted(keep)]


def _simplify_closed(raw: list[Pt], tol: float = DP_TOL_CELLS) -> list[int]:
    """Douglas-Peucker on a closed loop: indices into raw, in loop order."""
    n = len(raw)
    corners = []
    for i in range(n):
        (x0, y0), (x1, y1), (x2, y2) = raw[i - 1], raw[i], raw[(i + 1) % n]
        if abs((x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)) > 1e-9:
            corners.append(i)
    if len(corners) < 3:
        return corners or list(range(n))
    cx, cy = sum(p[0] for p in raw) / n, sum(p[1] for p in raw) / n
    a = max(corners, key=lambda i: (raw[i][0] - cx) ** 2 + (raw[i][1] - cy) ** 2)
    pos = corners.index(a)
    corners = corners[pos:] + corners[:pos]
    b = max(range(len(corners)), key=lambda k: (raw[corners[k]][0] - raw[a][0]) ** 2
            + (raw[corners[k]][1] - raw[a][1]) ** 2)
    first = _dp(raw, corners[:b + 1], tol)
    second = _dp(raw, corners[b:] + [a], tol)
    return first[:-1] + second[:-1]


def _merge_diagonal_runs(raw: list[Pt], kept: list[int]) -> list[int]:
    """Join consecutive simplified edges into one when together they follow a single diagonal line.

    A diagonal wall whose cell staircase has coarse steps can simplify to a run of short edges, each of which
    would pass for a noisy horizontal or vertical edge on its own; this keeps such a wall diagonal.
    """
    n, m = len(raw), len(kept)
    out, k = [], 0
    while k < m:
        out.append(kept[k])
        best = k + 1
        for e in range(k + 2, m + 1):
            a, b = raw[kept[k]], raw[kept[e % m]]
            length = math.hypot(b[0] - a[0], b[1] - a[1])
            if length < 1e-9:
                break
            span = (kept[e % m] - kept[k]) % n
            dev = max(abs((raw[(kept[k] + q) % n][0] - a[0]) * (b[1] - a[1])
                          - (raw[(kept[k] + q) % n][1] - a[1]) * (b[0] - a[0])) / length for q in range(span + 1))
            if dev > DIAG_RUN_TOL_CELLS:
                break
            if isinstance(_edge_class(a, b), float) and length >= 2 * STEP_CELLS:
                best = e
        k = best
    return out


def _edge_class(a: Pt, b: Pt) -> str | float | None:
    """'H' or 'V' when within SNAP_DEG of a house axis, else the edge's own direction (degrees, 0..180); None if
    the edge is too short to count as a wall of its own.

    A short edge whose two ends are no more than NOISE_CELLS apart across an axis is also that axis: with every
    cell edge uncertain by ±1 cell, its own direction means nothing. A true diagonal is never that close.
    """
    du, dv = b[0] - a[0], b[1] - a[1]
    if math.hypot(du, dv) < JOG_CELLS:
        return None
    ang = math.degrees(math.atan2(dv, du)) % 180.0
    off_h, off_v = min(ang, 180.0 - ang), abs(ang - 90.0)
    if off_h <= SNAP_DEG or (abs(dv) <= NOISE_CELLS and off_h <= NOISE_MAX_DEG):
        return "H"
    if off_v <= SNAP_DEG or (abs(du) <= NOISE_CELLS and off_v <= NOISE_MAX_DEG):
        return "V"
    return ang


def _same_class(c1: str | float | None, c2: str | float | None) -> bool:
    if isinstance(c1, str) or isinstance(c2, str):
        return c1 == c2
    if c1 is None or c2 is None:
        return False
    d = abs(c1 - c2) % 180.0
    return min(d, 180.0 - d) <= DIAG_MERGE_DEG


def _fit_line(cls: str | float, pts: list[Pt]) -> tuple[Pt, Pt]:
    """(point, unit direction) of the line through pts: along a house axis for 'H'/'V', total least squares else."""
    n = len(pts)
    mu, mv = sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n
    if cls == "H":
        return (mu, mv), (1.0, 0.0)
    if cls == "V":
        return (mu, mv), (0.0, 1.0)
    suu = sum((p[0] - mu) ** 2 for p in pts)
    svv = sum((p[1] - mv) ** 2 for p in pts)
    suv = sum((p[0] - mu) * (p[1] - mv) for p in pts)
    theta = 0.5 * math.atan2(2 * suv, suu - svv)
    return (mu, mv), (math.cos(theta), math.sin(theta))


def _line_dist(p: Pt, line: tuple[Pt, Pt]) -> float:
    (px, py), (dx, dy) = line
    return abs((p[0] - px) * -dy + (p[1] - py) * dx)


def _project(p: Pt, line: tuple[Pt, Pt]) -> Pt:
    (px, py), (dx, dy) = line
    t = (p[0] - px) * dx + (p[1] - py) * dy
    return px + t * dx, py + t * dy


def _corner(l1: tuple[Pt, Pt], l2: tuple[Pt, Pt], start: Pt, end: Pt) -> list[Pt]:
    """Where two walls meet: their intersection when it lies near the traced corner (start..end, the stretch of
    absorbed short edges between them), else the traced corner projected onto each wall."""
    (p1, d1), (p2, d2) = l1, l2
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) > math.sin(math.radians(15)):
        t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / cross
        x = (p1[0] + t * d1[0], p1[1] + t * d1[1])
        if _seg_dist(x, start, end) <= CORNER_REACH_CELLS:
            return [x]
    return [_project(start, l1), _project(end, l2)]


def _clean(poly: list[Pt]) -> list[Pt]:
    """Drop repeated points and merge collinear edges."""
    out = list(poly)
    changed = True
    while changed and len(out) >= 3:
        changed = False
        for k in range(len(out)):
            a, b, c = out[k - 1], out[k], out[(k + 1) % len(out)]
            ab, bc = math.hypot(b[0] - a[0], b[1] - a[1]), math.hypot(c[0] - b[0], c[1] - b[1])
            if ab < 1e-6 or bc < 1e-6:
                del out[k]
                changed = True
                break
            cross = ((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])) / (ab * bc)
            dot = (b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1])
            if abs(cross) < 1e-3 and dot > 0:
                del out[k]
                changed = True
                break
    return out


def straighten(raw: list[Pt], snap: bool = True) -> list[Pt]:
    """Simplified, straightened polygon of a traced closed loop (plan frame, cells; unit steps, no repeat).

    Douglas-Peucker first; then edges within SNAP_DEG of the house axes become exactly horizontal or vertical,
    short jogs are absorbed, neighbouring edges of the same direction are merged, each wall is refitted to every
    traced cell edge along it, and corners are the walls' intersections. Diagonal walls keep their own angle.
    Falls back to the plain simplified loop if straightening would change the area by more than a fifth.
    """
    kept = _simplify_closed(raw)
    simple = [raw[i] for i in kept]
    raw_area = _area(raw)
    if not snap or len(kept) < 3 or abs(raw_area) < STRAIGHTEN_MIN_CELLS:
        return _clean(simple)
    kept = _merge_diagonal_runs(raw, kept)
    segs = [(kept[t], kept[(t + 1) % len(kept)]) for t in range(len(kept))]
    classes = [_edge_class(raw[i], raw[j]) for i, j in segs]
    # A rotated wall's cell staircase leaves short edges at the grid's angle between pieces of the same wall, and
    # corners come out slightly rounded.
    real = [t for t, c in enumerate(classes) if c is not None]
    for k, t in enumerate(real):
        i, j = segs[t]
        if isinstance(classes[t], float) and math.hypot(raw[j][0] - raw[i][0], raw[j][1] - raw[i][1]) < STEP_CELLS:
            before, after = classes[real[k - 1]], classes[real[(k + 1) % len(real)]]
            if (isinstance(before, str) and isinstance(after, str)) or (
                    _same_class(before, after) and not _same_class(before, classes[t])):
                classes[t] = None
    real = [t for t, c in enumerate(classes) if c is not None]
    start = next((t for k, t in enumerate(real) if not _same_class(classes[real[k - 1]], classes[t])), None)
    if len(real) < 3 or start is None:
        return _clean(simple)
    order = list(range(start, len(segs))) + list(range(start))
    groups: list[dict[str, Any]] = []
    for t in order:
        c = classes[t]
        if groups and (c is None or _same_class(groups[-1]["cls"], c)):
            groups[-1]["segs"].append(t)
        else:
            groups.append({"cls": c, "segs": [t]})
    groups = _split_notches(groups, segs, classes, raw)
    if len(groups) < 3:
        return _clean(simple)
    lines = [_fit_line(g["cls"], _group_points(g["segs"], segs, classes, raw)) for g in groups]
    k = 0
    while k < len(groups) and len(groups) > 3:
        before, after = groups[k - 1]["cls"], groups[(k + 1) % len(groups)]["cls"]
        if isinstance(groups[k]["cls"], float) and isinstance(before, str) and isinstance(after, str) \
                and before != after:
            l1, l2 = lines[k - 1], lines[(k + 1) % len(groups)]
            hug = max(min(_line_dist(p, l1), _line_dist(p, l2))
                      for p in _group_points(groups[k]["segs"], segs, classes, raw))
            if hug <= CORNER_ROUND_CELLS:  # a rounded corner: let the two walls meet
                for t in groups[k]["segs"]:
                    classes[t] = None
                groups[k - 1]["segs"] += groups[k]["segs"]
                del groups[k]
                del lines[k]
                continue
        k += 1
    poly: list[Pt] = []
    for k, g in enumerate(groups):
        prev = groups[k - 1]["segs"]
        tail = len(prev)
        while tail > 1 and classes[prev[tail - 1]] is None:
            tail -= 1
        start = raw[segs[prev[tail - 1]][1]]  # end of the previous wall's last real edge
        poly += _corner(lines[k - 1], lines[k], start, raw[segs[g["segs"][0]][0]])
    poly = _clean(poly)
    if len(poly) < 3:
        return _clean(simple)
    area = _area(poly)
    if area * raw_area <= 0 or abs(area - raw_area) > 0.2 * abs(raw_area):
        return _clean(simple)
    return poly


def _group_points(ts: list[int], segs: list[tuple[int, int]], classes: list, raw: list[Pt]) -> list[Pt]:
    """Midpoints of the traced unit edges under the real (classified) simplified edges ts."""
    n = len(raw)
    pts = []
    for t in ts:
        if classes[t] is None:
            continue
        i, j = segs[t]
        for k in range((j - i) % n or n):
            (x0, y0), (x1, y1) = raw[(i + k) % n], raw[(i + k + 1) % n]
            pts.append(((x0 + x1) / 2, (y0 + y1) / 2))
    return pts


def _split_notches(groups: list[dict[str, Any]], segs: list[tuple[int, int]], classes: list,
                   raw: list[Pt]) -> list[dict[str, Any]]:
    """Split a snapped wall back at a short perpendicular step when that step is a real notch, not noise.

    A step of two cells is absorbed like noise at first. It is kept (as a wall of its own) when the wall runs
    straight for NOTCH_RUN_CELLS on both sides of it and the two sides are NOTCH_OFFSET_CELLS or more apart.
    A ±1-cell jagged edge never runs that straight between its steps.
    """
    def stats(ts: list[int], axis: int) -> tuple[float, float, float] | None:
        pts = _group_points(ts, segs, classes, raw)
        if not pts:
            return None
        along = [p[axis] for p in pts]
        across = [p[1 - axis] for p in pts]
        mean = sum(across) / len(across)
        rms = math.sqrt(sum((a - mean) ** 2 for a in across) / len(across))
        return max(along) - min(along) + 1.0, mean, rms

    out = []
    for g in groups:
        cls = g["cls"]
        if cls not in ("H", "V"):
            out.append(g)
            continue
        axis = 0 if cls == "H" else 1
        other = "V" if cls == "H" else "H"
        pieces: list[list[int]] = [[]]
        jogs = []
        for t in g["segs"]:
            i, j = segs[t]
            du, dv = raw[j][0] - raw[i][0], raw[j][1] - raw[i][1]
            along, across = abs(du if axis == 0 else dv), abs(dv if axis == 0 else du)
            if classes[t] is None and pieces[-1] and across >= NOTCH_MIN_CELLS and along <= 2 * across:
                jogs.append(t)
                pieces.append([])
            else:
                pieces[-1].append(t)
        if not jogs:
            out.append(g)
            continue
        def notch(a_ts: list[int], b_ts: list[int]) -> bool:
            a, b = stats(a_ts, axis), stats(b_ts, axis)
            return bool(a and b and min(a[0], b[0]) >= NOTCH_RUN_CELLS and max(a[2], b[2]) <= NOTCH_RMS_CELLS
                        and abs(a[1] - b[1]) >= NOTCH_OFFSET_CELLS)

        # Merge across every step that is not a notch, until each remaining step is one between its final pieces.
        merged, kept = pieces, jogs
        while True:
            k = next((k for k in range(len(kept)) if not notch(merged[k], merged[k + 1])), None)
            if k is None:
                break
            merged[k:k + 2] = [merged[k] + [kept[k]] + merged[k + 1]]
            del kept[k]
        for k, piece in enumerate(merged):
            if k:
                classes[kept[k - 1]] = other
                out.append({"cls": other, "segs": [kept[k - 1]]})
            out.append({"cls": cls, "segs": piece})
    return out


@dataclass
class Plan:
    """The straightened vector plan, in plan-frame millimetres (calibrated): x along the house, y up."""

    rotation_deg: float
    factor: float
    rooms: dict[str, dict[str, Any]]
    floors: dict[str, dict[str, Any]]  # unsegmented floor regions ("floor-1", ...): polygon, holes, label, area
    walls: list[list[Pt]]
    exterior_walls: list[list[Pt]]  # open centre lines, or closed outlines (first point repeated)
    doorways: list[dict[str, Any]]
    carpet: list[list[Pt]]
    dock: Pt | None
    warnings: list[str]

    def bounds(self) -> tuple[float, float, float, float]:
        pts = [p for r in list(self.rooms.values()) + list(self.floors.values()) for p in r["polygon"]]
        pts += [p for line in self.walls + self.exterior_walls for p in line]
        if self.dock:
            pts.append(self.dock)
        if not pts:
            return 0.0, 0.0, 1000.0, 1000.0
        return (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))


class _Frame:
    """Map cells <-> plan frame: the plan is the map turned by -angle about the map origin, then scaled."""

    def __init__(self, grid: Grid, angle_deg: float, factor: float):
        self.left, self.top = grid.left, grid.top
        self.c, self.s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
        self.mm = RESOLUTION_MM * factor

    def cells(self, x: float, y: float) -> Pt:
        """Map cells (cell centres on integers) to plan-frame cells."""
        return x * self.c + y * self.s, y * self.c - x * self.s

    def corner(self, i: int, j: int) -> Pt:
        """Grid corner lattice point to plan-frame cells."""
        return self.cells(i - 0.5 + self.left, j - 0.5 + self.top)

    def grid(self, gx: float, gy: float) -> Pt:
        return self.cells(gx + self.left, gy + self.top)

    def map_mm(self, u: float, v: float) -> Pt:
        """Plan-frame cells back to (uncalibrated) map millimetres."""
        return ((u * self.c - v * self.s) * RESOLUTION_MM, (u * self.s + v * self.c) * RESOLUTION_MM)

    def out(self, pts: list[Pt]) -> list[Pt]:
        return [(round(u * self.mm, 1), round(v * self.mm, 1)) for u, v in pts]


def _doorways(contacts: dict, frame: _Frame) -> list[dict[str, Any]]:
    """One doorway per connected run of contacts between the same two rooms."""
    found = []
    for (a, b), mids in sorted(contacts.items()):
        buckets: dict[tuple[int, int], list[int]] = {}
        for k, (x, y) in enumerate(mids):
            buckets.setdefault((math.floor(x), math.floor(y)), []).append(k)
        seen = [False] * len(mids)
        for k0 in range(len(mids)):
            if seen[k0]:
                continue
            seen[k0] = True
            cluster, todo = [], [k0]
            while todo:
                k = todo.pop()
                cluster.append(k)
                x, y = mids[k]
                bx, by = math.floor(x), math.floor(y)
                for nx in (bx - 1, bx, bx + 1):
                    for ny in (by - 1, by, by + 1):
                        for j in buckets.get((nx, ny), ()):
                            if not seen[j] and abs(mids[j][0] - x) <= 1.01 and abs(mids[j][1] - y) <= 1.01:
                                seen[j] = True
                                todo.append(j)
            pts = [frame.grid(*mids[k]) for k in cluster]
            (mu, mv), d = _fit_line(0.0, pts) if len(pts) > 1 else ((pts[0][0], pts[0][1]), (1.0, 0.0))
            ang = math.degrees(math.atan2(d[1], d[0])) % 180.0
            if min(ang, 180.0 - ang) <= SNAP_DEG:
                d = (1.0, 0.0)
            elif abs(ang - 90.0) <= SNAP_DEG:
                d = (0.0, 1.0)
            ts = [(p[0] - mu) * d[0] + (p[1] - mv) * d[1] for p in pts]
            t0, t1 = min(ts), max(ts)
            width_cells = t1 - t0 + 1.0
            if width_cells * RESOLUTION_MM < DOOR_MIN_MM:
                continue
            tc = (t0 + t1) / 2
            centre = (mu + d[0] * tc, mv + d[1] * tc)
            half = width_cells / 2
            found.append({
                "rooms": [a, b],
                "centre": centre,
                "direction": d,
                "half_width": half,
                "ends": [(centre[0] - d[0] * half, centre[1] - d[1] * half),
                         (centre[0] + d[0] * half, centre[1] + d[1] * half)],
                "width_cells": width_cells,
            })
    return found


def _cut_doorways(edges: list[list[Pt]], doorways: list[dict[str, Any]]) -> list[list[Pt]]:
    """Wall segments with the parts that run across a doorway removed."""
    out = edges
    for door in doorways:
        (cx, cy), (dx, dy), half = door["centre"], door["direction"], door["half_width"]
        nxt = []
        for a, b in out:
            ex, ey = b[0] - a[0], b[1] - a[1]
            length = math.hypot(ex, ey)
            near = all(abs((p[0] - cx) * -dy + (p[1] - cy) * dx) <= DOOR_PERP_CELLS for p in (a, b))
            if length < 1e-9 or not near or abs(ex * dx + ey * dy) / length < math.cos(math.radians(20)):
                nxt.append([a, b])
                continue
            ta = (a[0] - cx) * dx + (a[1] - cy) * dy
            tb = (b[0] - cx) * dx + (b[1] - cy) * dy

            def at(t: float) -> Pt:
                f = (t - ta) / (tb - ta)
                return a[0] + f * ex, a[1] + f * ey

            lo, hi = min(ta, tb), max(ta, tb)
            pieces = []
            if lo < -half:
                pieces.append((lo, min(hi, -half)))
            if hi > half:
                pieces.append((max(lo, half), hi))
            for p0, p1 in pieces:
                if p1 - p0 > 1e-6:
                    seg = [at(p0), at(p1)]
                    nxt.append(seg if ta < tb else seg[::-1])
        out = nxt
    return out


def _vector_labels(grid: Grid) -> tuple[bytes, dict[int, dict[str, Any]]]:
    """Room ids per cell, plus a label (FLOOR_LABEL0 + k) for every 4-connected unsegmented floor region of at
    least FLOOR_REGION_MIN_CELLS, such as a hallway the robot left out of every room."""
    w, h = grid.width, grid.height
    labels = bytearray(grid.room)
    seen = bytearray(w * h)
    regions: dict[int, dict[str, Any]] = {}
    kind = grid.kind
    floor = bytes([FLOOR])
    pos = kind.find(floor)
    while pos != -1:
        if not seen[pos] and not labels[pos]:
            seen[pos] = 1
            cells, todo = [pos], [pos]
            while todo:
                i = todo.pop()
                x = i % w
                for j, ok in ((i - 1, x > 0), (i + 1, x < w - 1), (i - w, i >= w), (i + w, i < w * (h - 1))):
                    if ok and not seen[j] and kind[j] == FLOOR and not labels[j]:
                        seen[j] = 1
                        cells.append(j)
                        todo.append(j)
            if len(cells) >= FLOOR_REGION_MIN_CELLS and FLOOR_LABEL0 + len(regions) <= 255:
                lab = FLOOR_LABEL0 + len(regions)
                for i in cells:
                    labels[i] = lab
                cx = sum(i % w for i in cells) / len(cells)
                cy = sum(i // w for i in cells) / len(cells)
                best = min(cells, key=lambda i: (i % w - cx) ** 2 + (i // w - cy) ** 2)
                regions[lab] = {"cells": len(cells), "label": (best % w, best // w)}
        pos = kind.find(floor, pos + 1)
    return bytes(labels), regions


def _label_name(lab: int) -> int | str:
    return lab if lab < FLOOR_LABEL0 else f"floor-{lab - FLOOR_LABEL0 + 1}"


def _exterior_wall_cells(grid: Grid, labels: bytes) -> list[set[tuple[int, int]]]:
    """Groups (8-connected) of wall cells with no room or floor region cell within EXTERIOR_REACH cells."""
    w, h, reach = grid.width, grid.height, EXTERIOR_REACH
    to_bits = bytes.maketrans(bytes(range(256)), b"0" + b"1" * 255)
    wall_bits = bytes.maketrans(bytes(range(256)), bytes(49 if k == WALL else 48 for k in range(256)))
    full = (1 << w) - 1
    near = []
    for gy in range(h):
        m = int(labels[gy * w:(gy + 1) * w].translate(to_bits), 2)
        d = m
        for k in range(1, reach + 1):
            d |= (m << k) | (m >> k)
        near.append(d & full)
    cells: set[tuple[int, int]] = set()
    for gy in range(h):
        walls = int(grid.kind[gy * w:(gy + 1) * w].translate(wall_bits), 2)
        if not walls:
            continue
        block = 0
        for y in range(max(0, gy - reach), min(h, gy + reach + 1)):
            block |= near[y]
        lone = walls & ~block
        if lone:
            bits = format(lone, f"0{w}b")
            cells.update((gx, gy) for gx, ch in enumerate(bits) if ch == "1")
    groups = []
    while cells:
        seed = cells.pop()
        group, todo = {seed}, [seed]
        while todo:
            x, y = todo.pop()
            for nx in (x - 1, x, x + 1):
                for ny in (y - 1, y, y + 1):
                    if (nx, ny) in cells:
                        cells.remove((nx, ny))
                        group.add((nx, ny))
                        todo.append((nx, ny))
        if len(group) >= EXTERIOR_MIN_CELLS:
            groups.append(group)
    return groups


def _thin_wall(cells: set[tuple[int, int]], frame: _Frame) -> list[Pt] | None:
    """A straight wall a few cells thick as its centre line (two points), or None if the cells are not one."""
    pts = [frame.grid(x, y) for x, y in cells]
    (mu, mv), d = _fit_line(0.0, pts)
    ang = math.degrees(math.atan2(d[1], d[0])) % 180.0
    if min(ang, 180.0 - ang) <= SNAP_DEG:
        d = (1.0, 0.0)
    elif abs(ang - 90.0) <= SNAP_DEG:
        d = (0.0, 1.0)
    ts = [(p[0] - mu) * d[0] + (p[1] - mv) * d[1] for p in pts]
    off = [(p[0] - mu) * -d[1] + (p[1] - mv) * d[0] for p in pts]
    if max(off) - min(off) > 3.0 or max(ts) - min(ts) < 3.0:
        return None
    mid = (max(off) + min(off)) / 2
    cu, cv = mu - d[1] * mid, mv + d[0] * mid
    return [(cu + d[0] * (min(ts) - 0.5), cv + d[1] * (min(ts) - 0.5)),
            (cu + d[0] * (max(ts) + 0.5), cv + d[1] * (max(ts) + 0.5))]


def vectorize(grid: Grid, result: dict[str, Any], factor: float = 1.0) -> Plan:
    """The straightened plan: room polygons, walls with doorway gaps, exterior walls, doorways, carpet and dock.

    `result` is measure()'s result for the same grid (its dominant angle and room labels are used).
    """
    angle = float(result["house"].get("dominant_angle_deg", 0.0))
    frame = _Frame(grid, angle, factor)
    warnings: list[str] = []
    contacts: dict[tuple[int, int], list[Pt]] = {}
    labels, regions = _vector_labels(grid)
    loops = _label_loops(labels, grid.width, grid.height, grid, contacts)

    rooms: dict[str, dict[str, Any]] = {}
    floors: dict[str, dict[str, Any]] = {}
    outline_edges: list[list[Pt]] = []
    for seg in sorted(loops):
        traced = [[frame.corner(i, j) for i, j in loop] for loop in loops[seg]]
        areas = [_area(p) for p in traced]
        outers = [k for k, a in enumerate(areas) if a > 0]
        if not outers:
            continue
        main = max(outers, key=lambda k: areas[k])
        dropped = sum(areas[k] for k in outers if k != main) * CELL_M2
        if dropped >= 1.0 and seg < FLOOR_LABEL0:
            warnings.append(f"Room {seg} has {dropped:.1f} m² in separate pieces; the plan draws its largest piece.")
        poly = straighten(traced[main])
        holes = [straighten(traced[k]) for k, a in enumerate(areas)
                 if a < 0 and -a >= HOLE_MIN_CELLS and _inside(traced[k][0], traced[main])]
        holes = [hp for hp in holes if len(hp) >= 3]
        for ring in [poly] + holes:
            outline_edges += [[ring[k - 1], ring[k]] for k in range(len(ring))]
        if seg >= FLOOR_LABEL0:
            reg = regions[seg]
            area = reg["cells"] * CELL_M2 * factor * factor
            floors[_label_name(seg)] = {
                "polygon": frame.out(poly),
                "holes": [frame.out(hp) for hp in holes],
                "label": frame.out([frame.grid(*reg["label"])])[0],
                "area_m2": round(area, 2),
                "area_ft2": round(area * M2_TO_FT2, 1),
            }
            continue
        info = result["rooms"].get(str(seg), {})
        label = info.get("label_mm")
        rooms[str(seg)] = {
            "polygon": frame.out(poly),
            "holes": [frame.out(hp) for hp in holes],
            "label": frame.out([frame.cells(label[0] / RESOLUTION_MM, label[1] / RESOLUTION_MM)])[0] if label else None,
        }

    doors = _doorways(contacts, frame)
    walls = [frame.out(seg) for seg in _cut_doorways(outline_edges, doors)]
    exterior = []
    for group in _exterior_wall_cells(grid, labels):
        line = _thin_wall(group, frame)
        if line:
            exterior.append(frame.out(line))
            continue
        traced = [[frame.corner(i, j) for i, j in loop] for loop in _set_loops(group)]
        outer = straighten(max(traced, key=_area))
        exterior.append(frame.out(outer + outer[:1]))  # closed: first point repeated

    carpet = []
    for loop in _label_loops(grid.carpet, grid.width, grid.height).get(1, []):
        traced = [frame.corner(i, j) for i, j in loop]
        if abs(_area(traced)) >= CARPET_MIN_CELLS:
            carpet.append(frame.out(straighten(traced, snap=False)))

    doorways = []
    for door in doors:
        mx, my = frame.map_mm(*door["centre"])
        width = door["width_cells"] * frame.mm
        doorways.append({
            "rooms": [_label_name(lab) for lab in door["rooms"]],
            "width_mm": int(round(width)),
            "width_ft_in": ft_in(width),
            "centre_mm": [round(mx), round(my)],
            "plan_centre_mm": frame.out([door["centre"]])[0],
            "plan_ends_mm": frame.out(door["ends"]),
        })
    dock = None
    if grid.charger:
        dock = frame.out([frame.cells(grid.charger[0] / RESOLUTION_MM, grid.charger[1] / RESOLUTION_MM)])[0]
        for fl in floors.values():  # keep a floor region's label off the dock marker
            (lx, ly), poly = fl["label"], fl["polygon"]
            if math.hypot(lx - dock[0], ly - dock[1]) < 900 * factor:
                wide = max(p[0] for p in poly) - min(p[0] for p in poly) >= max(p[1] for p in poly) - min(
                    p[1] for p in poly)
                for step in (1, -1, 2, -2):
                    shift = step * 1500 * factor
                    cand = (lx + shift, ly) if wide else (lx, ly + shift)
                    if _inside(cand, poly) and math.hypot(cand[0] - dock[0], cand[1] - dock[1]) >= 900 * factor:
                        fl["label"] = (round(cand[0], 1), round(cand[1], 1))
                        break
    return Plan(round(-angle, 1) + 0.0, factor, rooms, floors, walls, exterior, doorways, carpet, dock, warnings)


# ---- calibration ------------------------------------------------------------------
_NUM = r"\s*(-?\d+(?:\.\d+)?)\s*"
_CAL_RE = re.compile(rf"{_NUM},{_NUM}\s{_NUM},{_NUM}={_NUM}(?:mm)?\s*")


def parse_calibration(text: str) -> dict[str, Any]:
    """'X0,Y0 X1,Y1=MM' (map millimetres of a wall's two ends, then its tape-measured length) to a scale factor.

    Raises ValueError for bad syntax or a factor outside CALIBRATION_RANGE.
    """
    m = _CAL_RE.fullmatch(text or "")
    if not m:
        raise ValueError(f"--calibrate wants \"X0,Y0 X1,Y1=MM\" (map millimetres of both ends of one wall, then its "
                         f"tape-measured length in mm), got {text!r}.")
    x0, y0, x1, y1, tape = (float(v) for v in m.groups())
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 100 or tape <= 0:
        raise ValueError("--calibrate needs two different points at least 100 mm apart and a positive tape length.")
    factor = tape / dist
    lo, hi = CALIBRATION_RANGE
    if not lo <= factor <= hi:
        raise ValueError(f"--calibrate refused: the tape says {tape:g} mm but the map says {dist:.0f} mm, a factor "
                         f"of {factor:.3f}, outside {lo}-{hi}. The robot's map is never that far off, so the two "
                         f"points are probably not the ends of the wall you measured. Read them again from `map` "
                         f"or rooms.json. Nothing was written.")
    return {"factor": factor, "source": {"method": "tape", "from_mm": [x0, y0], "to_mm": [x1, y1],
                                         "map_distance_mm": round(dist, 1), "tape_mm": tape}}


def apply_scale(result: dict[str, Any], factor: float, source: dict[str, Any] | None = None) -> None:
    """Scale every length and area in measure()'s result by one isotropic factor (areas by its square).

    Robot map coordinates (bbox_mm, label_mm, dock_mm, virtual walls, no-go areas) are left alone: they address
    the robot's own map and must keep matching it.
    """
    f, f2 = factor, factor * factor
    result["scale_factor"] = round(f, 6)
    result["scale_source"] = source or {"method": "none", "note": "map scale as reported by the robot"}
    for r in result["rooms"].values():
        for key in ("width_mm", "depth_mm", "perimeter_mm"):
            r[key] = int(round(r[key] * f))
        r["width_ft_in"], r["depth_ft_in"] = ft_in(r["width_mm"]), ft_in(r["depth_mm"])
        area = r["cells"] * CELL_M2 * f2
        r["area_m2"], r["area_ft2"] = round(area, 2), round(area * M2_TO_FT2, 1)
        r["carpet_m2"] = round(r["carpet_m2"] * f2, 2)
    house = result["house"]
    for key in ("width_mm", "depth_mm"):
        if key in house:
            house[key] = int(round(house[key] * f))
            house[key.replace("_mm", "_ft_in")] = ft_in(house[key])
    for key in ("floor_area", "room_area"):
        m2 = house[f"{key}_m2"] * f2
        house[f"{key}_m2"], house[f"{key}_ft2"] = round(m2, 2), round(m2 * M2_TO_FT2, 1)
    house["unsegmented_floor_m2"] = round(house["unsegmented_floor_m2"] * f2, 2)


def attach_plan(result: dict[str, Any], plan: Plan) -> None:
    """Add the plan's rotation, room polygons and doorways to measure()'s (already scaled) result."""
    result["plan"] = {
        "rotation_deg": plan.rotation_deg,
        "frame": ("floorplan.svg, floorplan.dxf and every plan_* value: the map turned by rotation_deg "
                  "(counter-clockwise) about the map origin so the house's main walls are horizontal, then "
                  "multiplied by scale_factor; millimetres, y up"),
    }
    for key, r in result["rooms"].items():
        p = plan.rooms.get(key)
        r["plan_polygon_mm"] = [list(pt) for pt in p["polygon"]] if p else []
        r["plan_holes_mm"] = [[list(pt) for pt in hole] for hole in p["holes"]] if p else []
    result["doorways"] = plan.doorways
    result["unassigned_floor"] = [
        {"id": key, "area_m2": f["area_m2"], "area_ft2": f["area_ft2"],
         "plan_polygon_mm": [list(pt) for pt in f["polygon"]],
         "plan_holes_mm": [[list(pt) for pt in hole] for hole in f["holes"]]}
        for key, f in plan.floors.items()]
    result["warnings"].extend(plan.warnings)


# ---- SVG ---------------------------------------------------------------------------
SVG_WALL = "#26262a"
SVG_DIM = "#b0392b"
SVG_TEXT = "#1e1e22"
SVG_FONT = "-apple-system, 'Helvetica Neue', Helvetica, Arial, sans-serif"


def _hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def _pts(poly: list[Pt]) -> str:
    """SVG points: plan y is up, SVG y is down."""
    return " ".join(f"{u:.1f},{-v:.1f}" for u, v in poly)


def _path(polys: list[list[Pt]], closed: bool) -> str:
    out = []
    for poly in polys:
        if len(poly) < 2:
            continue
        out.append("M" + " L".join(f"{u:.1f},{-v:.1f}" for u, v in poly) + (" Z" if closed else ""))
    return " ".join(out)


def _text(x: float, y: float, text: str, size: float, *, weight: str = "normal", fill: str = SVG_TEXT,
          rotate: float = 0.0, cls: str = "") -> str:
    """One centred text line at plan (x, y)."""
    tr = f' transform="rotate({rotate:g} {x:.1f} {-y:.1f})"' if rotate else ""
    c = f' class="{cls}"' if cls else ""
    return (f'<text{c} x="{x:.1f}" y="{-y:.1f}" font-size="{size:.0f}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="middle" dominant-baseline="central"{tr}>{xml_escape(text)}</text>')


def room_label_lines(r: dict[str, Any]) -> list[str]:
    return [r["name"],
            f"{r['width_mm'] / 1000:.2f} × {r['depth_mm'] / 1000:.2f} m · {r['area_m2']:.1f} m²",
            f"{r['width_ft_in']} × {r['depth_ft_in']} · {r['area_ft2']:.0f} ft²"]


def _dim_text(mm: float) -> str:
    return f"{mm / 1000:.2f} m ({ft_in(mm)})"


def _text_limits(plan: Plan) -> tuple[float, float]:
    """Smallest and largest label size for this plan (mm). The smallest stays readable with the whole house in
    view (0.85 % of its longer side, never under 80 mm); both are picked on the uncalibrated plan, so a
    calibration scales every text exactly."""
    u0, v0, u1, v1 = plan.bounds()
    f = plan.factor
    smallest = max(80.0, max(u1 - u0, v1 - v0) / f * 0.0085)
    return smallest * f, max(smallest, 260.0) * f


def label_variants(r: dict[str, Any]) -> list[list[str]]:
    """A room's label, from fullest to shortest: every variant keeps the name and, but for the last, W x D."""
    full = room_label_lines(r)
    return [full, full[:2], [full[0], f"{r['width_mm'] / 1000:.2f} × {r['depth_mm'] / 1000:.2f} m"], full[:1]]


def _label_sizes(lines: list[str], size: float, floor: float = 0.0) -> list[float]:
    """Name size, then the smaller detail lines (never under `floor`, the readable minimum for details)."""
    return [size] + [max(size * 0.72, floor)] * (len(lines) - 1)


def _label_extent(lines: list[str], size: float, floor: float = 0.0) -> tuple[float, float]:
    """Estimated width and height of a label block."""
    sizes = _label_sizes(lines, size, floor)
    return max(len(t) * CHAR_W * sz for t, sz in zip(lines, sizes)), sum(sz * 1.3 for sz in sizes)


def label_options(r: dict[str, Any], rw: float, rd: float, plan: Plan) -> list[tuple[list[str], float]]:
    """(lines, name size) to try for a room's label, best first: each variant from fullest to shortest, at sizes
    from in-proportion-to-the-room down to the readable minimum, keeping only those that fit the room."""
    lo, hi = _text_limits(plan)
    target = max(lo, min(hi, math.sqrt(max(rw * rd, 0.0)) * 0.065))
    out = []
    for lines in label_variants(r):
        w1, h1 = _label_extent(lines, 1.0)
        size = min(target, 0.9 * rw / w1, 0.85 * rd / h1)
        while size >= lo - 1e-9:
            w, h = _label_extent(lines, size, lo * 0.8)
            if w <= 0.9 * rw and h <= 0.85 * rd:
                out.append((lines, size))
            if size <= lo:
                break
            size = max(lo, size * 0.85)
    return out or [(label_variants(r)[-1], lo)]


def fit_label(r: dict[str, Any], rw: float, rd: float, plan: Plan) -> tuple[list[str], float]:
    """The best label for a room of this size, before any clearance check."""
    return label_options(r, rw, rd, plan)[0]


Box = tuple[float, float, float, float]  # x0, y0, x1, y1 in plan millimetres (y up)


def _overlap(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _grow(b: Box, pad: float) -> Box:
    return b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad


def _seg_box(a: Pt, b: Pt, pad: float) -> Box:
    return min(a[0], b[0]) - pad, min(a[1], b[1]) - pad, max(a[0], b[0]) + pad, max(a[1], b[1]) + pad


def _seg_crosses_box(a: Pt, b: Pt, box: Box) -> bool:
    """Liang-Barsky: does segment a-b pass through the inside of the box?"""
    t0, t1 = 0.0, 1.0
    for d, lo_, hi_, v in ((b[0] - a[0], box[0], box[2], a[0]), (b[1] - a[1], box[1], box[3], a[1])):
        if abs(d) < 1e-12:
            if not lo_ < v < hi_:
                return False
            continue
        p0, p1 = (lo_ - v) / d, (hi_ - v) / d
        t0, t1 = max(t0, min(p0, p1)), min(t1, max(p0, p1))
        if t0 >= t1:
            return False
    return True


def _in_room(pt: Pt, rings: list[list[Pt]]) -> bool:
    return _inside(pt, rings[0]) and not any(_inside(pt, hole) for hole in rings[1:])


def _clear(rings: list[list[Pt]], box: Box, pad: float) -> bool:
    """The box, grown by pad, lies inside the room and touches no outline or hole edge (nor their wall stroke)."""
    big = _grow(box, pad)
    if not _in_room(((big[0] + big[2]) / 2, (big[1] + big[3]) / 2), rings):
        return False
    return not any(_seg_crosses_box(ring[k - 1], ring[k], big) for ring in rings for k in range(len(ring)))


def _pole(rings: list[list[Pt]], box: Box) -> Pt:
    """The point of the room (holes excluded) farthest from every edge: a pole of inaccessibility, found on a
    32 x 32 grid over the room's box and refined on a finer grid. In a long room, where a whole ridge of points
    is about as far from the walls, the one nearest the middle of the room's floor is taken."""
    def edge_dist(pt: Pt) -> float:
        return min(_seg_dist(pt, ring[k - 1], ring[k]) for ring in rings for k in range(len(ring)))

    x0, y0, x1, y1 = box
    sx, sy = (x1 - x0) / 32, (y1 - y0) / 32
    inner = [pt for pt in ((x0 + (i + 0.5) * sx, y0 + (j + 0.5) * sy) for i in range(32) for j in range(32))
             if _in_room(pt, rings)]
    if not inner:
        return (x0 + x1) / 2, (y0 + y1) / 2
    mx, my = sum(p[0] for p in inner) / len(inner), sum(p[1] for p in inner) / len(inner)
    scored = [(edge_dist(pt), pt) for pt in inner]
    top = max(d for d, _ in scored)
    near_top = [pt for d, pt in scored if d >= top - max(sx, sy)]
    best = min(near_top, key=lambda pt: (pt[0] - mx) ** 2 + (pt[1] - my) ** 2)
    cx, cy = best
    fine = [(cx + (i - 4) * sx / 4, cy + (j - 4) * sy / 4) for i in range(9) for j in range(9)]
    fine = [pt for pt in fine if _in_room(pt, rings)]
    return max(fine, key=lambda pt: (round(edge_dist(pt) / max(sx, sy, 1e-9), 1),
                                     -((pt[0] - mx) ** 2 + (pt[1] - my) ** 2)), default=best)


def _label_spot(rings: list[list[Pt]], area: Box, near: Pt, lw: float, lh: float, avoid: list[Box],
                pad: float) -> Pt | None:
    """The point nearest `near` where a lw x lh label clears every edge of the room by `pad` and every `avoid`
    box; None if there is none."""
    x0, y0, x1, y1 = area[0] + lw / 2, area[1] + lh / 2, area[2] - lw / 2, area[3] - lh / 2
    if x1 < x0 or y1 < y0:
        return None
    n = 30
    cands = [(min(max(near[0], x0), x1), min(max(near[1], y0), y1))]
    cands += [(x0 + (x1 - x0) * i / (n - 1), y0 + (y1 - y0) * j / (n - 1)) for i in range(n) for j in range(n)]
    cands.sort(key=lambda c: (c[0] - near[0]) ** 2 + (c[1] - near[1]) ** 2)
    for cx, cy in cands:
        box = (cx - lw / 2, cy - lh / 2, cx + lw / 2, cy + lh / 2)
        if not any(_overlap(box, b) for b in avoid) and _clear(rings, box, pad):
            return cx, cy
    return None


def _place_dims(r: dict[str, Any], box: Box, rings: list[list[Pt]], dsize: float, f: float,
                pad: float) -> dict[str, Any] | None:
    """Width line just inside the top edge and depth line just inside the left edge. Each text slides along its
    line to the first place clear of every edge and of the other line; a line whose text fits nowhere is left
    out. None when neither fits."""
    ru0, rv0, ru1, rv1 = box
    off = DIM_OFFSET_MM * f
    y, x = rv1 - off, ru0 + off
    tick = dsize * 0.5
    wsegs = [((ru0, y), (ru1, y)), ((ru0, y - tick), (ru0, y + tick)), ((ru1, y - tick), (ru1, y + tick))]
    dsegs = [((x, rv0), (x, rv1)), ((x - tick, rv0), (x + tick, rv0)), ((x - tick, rv1), (x + tick, rv1))]
    gap = dsize * 0.3

    def slide(lo_: float, hi_: float, length: float, make: Any, other: list[tuple[Pt, Pt]]) -> Box | None:
        mid = (lo_ + hi_) / 2
        reach = (hi_ - lo_) / 2 - length / 2 - dsize
        k = 0
        while k * dsize * 0.5 <= reach:
            for c in ((mid,) if k == 0 else (mid + k * dsize * 0.5, mid - k * dsize * 0.5)):
                b = make(c)
                if _clear(rings, b, pad) and not any(_seg_crosses_box(a, e, _grow(b, gap)) for a, e in other):
                    return b
            k += 1
        return None

    wt, dt = _dim_text(r["width_mm"]), _dim_text(r["depth_mm"])
    ww, dw = len(wt) * CHAR_W * dsize, len(dt) * CHAR_W * dsize
    wy, dx = y - dsize * 0.8, x + dsize * 0.8
    wbox = slide(ru0, ru1, ww, lambda c: (c - ww / 2, wy - dsize / 2, c + ww / 2, wy + dsize / 2), dsegs)
    dbox = slide(rv0, rv1, dw, lambda c: (dx - dsize / 2, c - dw / 2, dx + dsize / 2, c + dw / 2),
                 wsegs if wbox else [])
    segs, texts = [], []
    if wbox:
        segs += wsegs
        texts.append((((wbox[0] + wbox[2]) / 2, wy), wt, "dim-width", 0.0, wbox))
    if dbox:
        segs += dsegs
        texts.append(((dx, (dbox[1] + dbox[3]) / 2), dt, "dim-depth", -90.0, dbox))
    if not segs:
        return None
    return {"segs": segs, "texts": texts, "size": dsize,
            "boxes": [_seg_box(a, b, dsize * 0.1) for a, b in segs] + [t[4] for t in texts]}


def layout_labels(plan: Plan, result: dict[str, Any]) -> dict[str, Any]:
    """Where every room label, dimension line and floor label goes, with nothing on top of anything else.

    Each label is centred as near as it fits to the room's pole of inaccessibility (holes included), clear of
    every outline and hole edge and its wall stroke, shortening or shrinking (never under the readable minimum)
    until it fits. Dimension lines are kept only where their texts also clear every edge and every label.
    """
    rooms = result.get("rooms", {})
    f = plan.factor
    lo, _ = _text_limits(plan)
    pad = WALL_STROKE_CELLS * RESOLUTION_MM * f / 2 + 30 * f
    placed: list[dict[str, Any]] = []
    taken: list[Box] = []
    for key, p in plan.rooms.items():
        r = rooms.get(key)
        if not r or len(p["polygon"]) < 3:
            continue
        rings = [p["polygon"]] + [hole for hole in p["holes"] if len(hole) >= 3]
        box = (min(q[0] for q in p["polygon"]), min(q[1] for q in p["polygon"]),
               max(q[0] for q in p["polygon"]), max(q[1] for q in p["polygon"]))
        rw, rd = box[2] - box[0], box[3] - box[1]
        pole = _pole(rings, box)
        options = label_options(r, rw, rd, plan)
        dims = None
        if min(rw, rd) >= DIM_MIN_ROOM_MM * f:
            dims = _place_dims(r, box, rings, max(lo * 0.8, min(options[0][1] * 0.62, rw / 9, rd / 9)), f, pad)
        choice = None
        for with_dims in ((True, False) if dims else (False,)):
            avoid = [_grow(b, dims["size"] * 0.3) for b in dims["boxes"]] if with_dims else []
            for lines, size in options:
                lw, lh = _label_extent(lines, size, lo * 0.8)
                spot = _label_spot(rings, box, pole, lw, lh, avoid, pad)
                if spot:
                    choice = (lines, size, spot, lw, lh)
                    break
            if choice:
                if not with_dims:
                    dims = None
                break
        if choice is None:  # nowhere clear even at the smallest: the pole, with the shortest label
            lines, size = options[-1]
            lw, lh = _label_extent(lines, size, lo * 0.8)
            choice, dims = (lines, size, pole, lw, lh), None
        lines, size, (lx, ly), lw, lh = choice
        lbox = (lx - lw / 2, ly - lh / 2, lx + lw / 2, ly + lh / 2)
        taken.append(lbox)
        rows, cy = [], ly + lh / 2
        for text, sz in zip(lines, _label_sizes(lines, size, lo * 0.8)):
            cy -= sz * 0.65
            rows.append((lx, cy, text, sz))
            cy -= sz * 0.65
        placed.append({"key": key, "rows": rows, "size": size, "dims": dims, "box": lbox})
    floors = []
    for key, fl in plan.floors.items():
        lx, ly = fl["label"]
        size = lo * 0.9
        items = [((lx, ly + size * 0.7), "unassigned floor", size),
                 ((lx, ly - size * 0.7), f"{fl['area_m2']:.1f} m² · {fl['area_ft2']:.0f} ft²", size * 0.85)]
        boxes = [(x - len(t) * CHAR_W * sz / 2, y - sz / 2, x + len(t) * CHAR_W * sz / 2, y + sz / 2)
                 for (x, y), t, sz in items]
        if any(_overlap(b, t) for b in boxes for t in taken):
            continue  # a room label already sits there
        taken += boxes
        floors.append((key, items))
    # Dimension texts must clear every other label too (a label can spill into a neighbour) and each other.
    for item in placed:
        dims = item["dims"]
        if dims is None:
            continue
        others = [b for b in taken if b is not item["box"]]  # its own label was cleared when it was placed
        if any(_overlap(b, o) for b in dims["boxes"] for o in others):
            item["dims"] = None
            continue
        taken += [t[4] for t in dims["texts"]]
    return {"rooms": placed, "floors": floors, "taken": taken}


def render_svg(plan: Plan, result: dict[str, Any]) -> str:
    """The straightened plan as a true-scale SVG: viewBox in plan millimetres (1 unit = 1 mm)."""
    rooms = result.get("rooms", {})
    f = plan.factor
    u0, v0, u1, v1 = plan.bounds()
    margin = 600.0
    footer = 500.0
    lo, _ = _text_limits(plan)
    vb = (u0 - margin, -v1 - margin, (u1 - u0) + 2 * margin, (v1 - v0) + 2 * margin + footer)
    wall_w = WALL_STROKE_CELLS * RESOLUTION_MM * f
    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb[0]:.1f} {vb[1]:.1f} {vb[2]:.1f} {vb[3]:.1f}" '
        f'font-family="{SVG_FONT}" data-units="mm" data-rotation-deg="{plan.rotation_deg:g}" '
        f'data-scale-factor="{f:.6f}">',
        "<title>Floor plan</title>",
        f"<desc>True scale: 1 unit = 1 mm. The map is turned {plan.rotation_deg:g}° so the main walls are "
        f"horizontal. Scale factor {f:.4f}. Sizes are ±{RESOLUTION_MM} mm.</desc>",
        "<defs>",
        '<pattern id="carpet-hatch" patternUnits="userSpaceOnUse" width="120" height="120" '
        'patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="120" stroke="#968270" stroke-width="16" '
        'stroke-opacity="0.45"/></pattern>',
        "</defs>",
        f'<rect x="{vb[0]:.1f}" y="{vb[1]:.1f}" width="{vb[2]:.1f}" height="{vb[3]:.1f}" fill="#ffffff"/>',
    ]
    band = WALL_BAND_CELLS * RESOLUTION_MM * f
    out.append(f'<g id="wall-band" fill="none" stroke="#b9b9be" stroke-width="{band:.0f}" stroke-linecap="square">')
    if plan.walls:
        out.append(f'<path d="{_path(plan.walls, False)}"/>')
    out.append("</g>")
    out.append('<g id="rooms" stroke="none">')
    for key, p in plan.rooms.items():
        seg = int(key)
        tint = _hex(ROOM_TINTS[(seg - 1) % len(ROOM_TINTS)])
        out.append(f'<polygon class="room" data-room="{seg}" points="{_pts(p["polygon"])}" fill="{tint}"/>')
        for hole in p["holes"]:
            out.append(f'<polygon class="hole" data-room="{seg}" points="{_pts(hole)}" fill="#e6e6e8"/>')
    for key, fl in plan.floors.items():
        out.append(f'<polygon class="floor" data-floor="{key}" points="{_pts(fl["polygon"])}" '
                   f'fill="{_hex(FLOOR_RGB)}"/>')
        for hole in fl["holes"]:
            out.append(f'<polygon class="hole" data-floor="{key}" points="{_pts(hole)}" fill="#e6e6e8"/>')
    out.append("</g>")
    if plan.carpet:
        out.append(f'<g id="carpet"><path d="{_path(plan.carpet, True)}" fill="url(#carpet-hatch)" '
                   'fill-rule="evenodd" stroke="none"/></g>')
    out.append(f'<g id="walls" fill="none" stroke="{SVG_WALL}" stroke-width="{wall_w:.0f}" stroke-linecap="square">')
    if plan.walls:
        out.append(f'<path class="wall" d="{_path(plan.walls, False)}"/>')
    for poly in plan.exterior_walls:
        if len(poly) > 2 and poly[0] == poly[-1]:
            out.append(f'<polygon class="exterior-wall" points="{_pts(poly[:-1])}" fill="{SVG_WALL}" '
                       f'stroke-width="{wall_w / 2:.0f}" stroke-linejoin="round"/>')
        else:
            out.append(f'<path class="exterior-wall" d="{_path([poly], False)}"/>')
    out.append("</g>")
    out.append(f'<g id="doors" fill="none" stroke="#9a9aa0" stroke-width="{12 * f:.0f}" stroke-dasharray="60 40">')
    for d in plan.doorways:
        out.append(f'<path class="door" data-rooms="{d["rooms"][0]} {d["rooms"][1]}" '
                   f'd="{_path([d["plan_ends_mm"]], False)}"/>')
    out.append("</g>")

    layout = layout_labels(plan, result)
    placed, floor_texts, taken = layout["rooms"], layout["floors"], layout["taken"]
    dim_out, label_out = ['<g id="dimensions">'], ['<g id="labels">']
    for item in placed:
        key, dims = item["key"], item["dims"]
        if dims:
            dsize = dims["size"]
            d = " ".join(f"M{a[0]:.1f},{-a[1]:.1f} L{b[0]:.1f},{-b[1]:.1f}" for a, b in dims["segs"])
            dim_out.append(f'<path class="dimension" data-room="{key}" d="{d}" stroke="{SVG_DIM}" '
                           f'stroke-width="{max(8.0, dsize * 0.1):.0f}" fill="none"/>')
            for (x, y), text, cls, rot, _ in dims["texts"]:
                dim_out.append(_text(x, y, text, dsize, fill=SVG_DIM, rotate=rot, cls=cls))
        size = item["size"]
        label_out.append(f'<g class="label" data-room="{key}" stroke="#ffffff" stroke-width="{size * 0.12:.0f}" '
                         'paint-order="stroke" stroke-linejoin="round">')
        for k, (x, y, text, sz) in enumerate(item["rows"]):
            label_out.append(_text(x, y, text, sz, weight="600" if k == 0 else "normal"))
        label_out.append("</g>")
    for key, items in floor_texts:
        label_out.append(f'<g class="floor-label" data-floor="{key}" fill-opacity="0.75">')
        label_out += [_text(x, y, t, sz, fill="#6e6e74") for (x, y), t, sz in items]
        label_out.append("</g>")
    out += dim_out + ["</g>"] + label_out + ["</g>"]

    if plan.dock:
        dx, dy = plan.dock
        rad = 130 * f
        fs = rad * 1.2
        tw = 4 * CHAR_W * fs
        spots = [(dx + rad * 1.5, dy, "start"), (dx - rad * 1.5, dy, "end"),
                 (dx, dy + rad * 1.2 + fs / 2, "middle"), (dx, dy - rad * 1.2 - fs / 2, "middle")]

        def spot_box(spot: tuple[float, float, str]) -> Box:
            x, y, anchor = spot
            x0 = x if anchor == "start" else x - tw if anchor == "end" else x - tw / 2
            return x0, y - fs / 2, x0 + tw, y + fs / 2

        wall_lines = [seg for seg in plan.walls] + [
            (line[k - 1], line[k]) for line in plan.exterior_walls for k in range(1, len(line))]

        def free(spot: tuple[float, float, str]) -> bool:
            b = spot_box(spot)
            return not any(_overlap(b, t) for t in taken) and not any(
                _seg_crosses_box(a, e, _grow(b, wall_w / 2)) for a, e in wall_lines)

        tx, ty, anchor = next((sp for sp in spots if free(sp)), spots[0])
        out.append(f'<g id="dock"><circle cx="{dx:.1f}" cy="{-dy:.1f}" r="{rad:.0f}" fill="{_hex(DOCK_RGB)}" '
                   f'stroke="#ffffff" stroke-width="{rad * 0.25:.0f}"/>'
                   f'<text x="{tx:.1f}" y="{-ty:.1f}" font-size="{fs:.0f}" fill="{_hex(DOCK_RGB)}" '
                   f'text-anchor="{anchor}" dominant-baseline="central" stroke="#ffffff" '
                   f'stroke-width="{rad * 0.2:.0f}" paint-order="stroke">dock</text></g>')

    bx, by = u0, -(v0 - margin * 0.6)
    out.append(f'<g id="scale-bar" data-length-mm="1000">'
               f'<rect x="{bx:.1f}" y="{by:.1f}" width="1000" height="40" fill="{SVG_TEXT}"/>'
               f'<path d="M{bx:.1f},{by - 50:.1f} L{bx:.1f},{by + 90:.1f} M{bx + 1000:.1f},{by - 50:.1f} '
               f'L{bx + 1000:.1f},{by + 90:.1f}" stroke="{SVG_TEXT}" stroke-width="16"/>'
               f'<text x="{bx + 1100:.1f}" y="{by + 20:.1f}" font-size="160" fill="{SVG_TEXT}" '
               f'dominant-baseline="central">1 m</text></g>')
    cal = "" if abs(f - 1) < 1e-9 else f" · tape-calibrated ×{f:.4f}"
    note = (f"1 unit = 1 mm · turned {plan.rotation_deg:g}° · sizes ±{RESOLUTION_MM} mm{cal} · "
            "furniture against a wall can make a room measure small")
    out.append(f'<text id="note" x="{bx:.1f}" y="{by + 300:.1f}" font-size="110" fill="#6e6e74">'
               f"{xml_escape(note)}</text>")
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---- DXF ---------------------------------------------------------------------------
DXF_LAYERS = (("WALLS", 7), ("ROOMS", 3), ("DOORS", 1), ("TEXT", 5))


def _dxf_str(text: str) -> str:
    """ASCII for an R12 TEXT: plain characters kept, others as \\U+XXXX."""
    text = text.replace("×", "x").replace("²", "2").replace("·", "-").replace("\n", " ")
    return "".join(ch if 32 <= ord(ch) < 127 else f"\\U+{ord(ch):04X}" for ch in text)


def render_dxf(plan: Plan, result: dict[str, Any]) -> str:
    """ASCII DXF R12 of the plan: layers WALLS, ROOMS, DOORS and TEXT, millimetres, plan frame (y up)."""
    rows: list[tuple[int, Any]] = []

    def add(*pairs: tuple[int, Any]) -> None:
        rows.extend(pairs)

    def num(v: float) -> str:
        return f"{v:.1f}"

    u0, v0, u1, v1 = plan.bounds()
    add((0, "SECTION"), (2, "HEADER"),
        (9, "$ACADVER"), (1, "AC1009"),
        (9, "$INSUNITS"), (70, 4),
        (9, "$EXTMIN"), (10, num(u0)), (20, num(v0)), (30, "0.0"),
        (9, "$EXTMAX"), (10, num(u1)), (20, num(v1)), (30, "0.0"),
        (0, "ENDSEC"))
    add((0, "SECTION"), (2, "TABLES"),
        (0, "TABLE"), (2, "LTYPE"), (70, 1),
        (0, "LTYPE"), (2, "CONTINUOUS"), (70, 0), (3, "Solid line"), (72, 65), (73, 0), (40, "0.0"),
        (0, "ENDTAB"),
        (0, "TABLE"), (2, "LAYER"), (70, len(DXF_LAYERS)))
    for name, colour in DXF_LAYERS:
        add((0, "LAYER"), (2, name), (70, 0), (62, colour), (6, "CONTINUOUS"))
    add((0, "ENDTAB"), (0, "ENDSEC"))
    add((0, "SECTION"), (2, "ENTITIES"))

    def line(layer: str, a: Pt, b: Pt) -> None:
        add((0, "LINE"), (8, layer), (10, num(a[0])), (20, num(a[1])), (30, "0.0"),
            (11, num(b[0])), (21, num(b[1])), (31, "0.0"))

    def polyline(layer: str, pts: list[Pt], closed: bool = True) -> None:
        add((0, "POLYLINE"), (8, layer), (66, 1), (10, "0.0"), (20, "0.0"), (30, "0.0"), (70, 1 if closed else 0))
        for u, v in pts:
            add((0, "VERTEX"), (8, layer), (10, num(u)), (20, num(v)), (30, "0.0"))
        add((0, "SEQEND"), (8, layer))

    def text(x: float, y: float, height: float, value: str) -> None:
        add((0, "TEXT"), (8, "TEXT"), (10, num(x)), (20, num(y)), (30, "0.0"), (40, num(height)),
            (1, _dxf_str(value)), (72, 1), (11, num(x)), (21, num(y)), (31, "0.0"))

    for a, b in plan.walls:
        line("WALLS", a, b)
    for poly in plan.exterior_walls:
        closed = len(poly) > 2 and poly[0] == poly[-1]
        polyline("WALLS", poly[:-1] if closed else poly, closed)
    for p in plan.rooms.values():
        polyline("ROOMS", p["polygon"])
        for hole in p["holes"]:
            polyline("ROOMS", hole)
    for item in layout_labels(plan, result)["rooms"]:  # the same places as in the SVG
        for x, y, value, size in item["rows"]:
            text(x, y, size, value)
    for key, fl in plan.floors.items():
        polyline("ROOMS", fl["polygon"])
        for hole in fl["holes"]:
            polyline("ROOMS", hole)
        size = _text_limits(plan)[0] * 0.9
        text(fl["label"][0], fl["label"][1] + size * 0.7, size, "unassigned floor")
        text(fl["label"][0], fl["label"][1] - size * 0.7, size * 0.85, f"{fl['area_m2']:.1f} m2")
    for d in plan.doorways:
        line("DOORS", *d["plan_ends_mm"])
    if plan.dock:
        text(plan.dock[0], plan.dock[1], 120 * plan.factor, "dock")
    add((0, "ENDSEC"), (0, "EOF"))
    return "".join(f"{code:>3}\n{value}\n" for code, value in rows)


# ---- export -----------------------------------------------------------------------
def default_out_dir() -> pathlib.Path:
    return config.HOME / "floorplans" / time.strftime("%Y%m%d-%H%M%S")


def _private_dir(path: pathlib.Path) -> None:
    """Create a directory (and missing parents) with mode 0700."""
    missing = []
    probe = path
    while not probe.exists():
        missing.append(probe)
        probe = probe.parent
    for p in reversed(missing):
        p.mkdir(mode=0o700, exist_ok=True)
        os.chmod(p, 0o700)
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"Output parent {path} is not a directory.")


def _write_private(path: pathlib.Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb", closefd=False) as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    finally:
        os.close(fd)


def export(raw: bytes, out_dir: str | os.PathLike[str] | None = None, names: dict | None = None,
           px_per_cell: int = 8, calibrate: str | dict[str, Any] | None = None, dxf: bool = True) -> dict[str, Any]:
    """Decode, measure and draw, then write map.raw.gz, rooms.json, floorplan.png, floorplan.svg and (unless
    dxf=False) floorplan.dxf into one new private folder.

    `calibrate` is a "X0,Y0 X1,Y1=MM" string or parse_calibration()'s result: one tape-measured wall that scales
    every exported length, area and plan coordinate. Everything is computed first and written into a temporary
    folder next to the target, which is then renamed, so a failure leaves no partial output. Raises ValueError for
    an unusable blob, a refused calibration or an existing target.
    """
    cal = parse_calibration(calibrate) if isinstance(calibrate, str) else calibrate
    factor = float(cal["factor"]) if cal else 1.0
    lo, hi = CALIBRATION_RANGE
    if not lo <= factor <= hi:
        raise ValueError(f"Scale factor {factor:.3f} is outside {lo}-{hi}; nothing was written.")
    plain = unpack(raw)
    grid = decode(plain)
    result = measure(grid, names)
    plan = vectorize(grid, result, factor)
    apply_scale(result, factor, cal["source"] if cal else None)
    attach_plan(result, plan)
    ppc = fit_px_per_cell(grid, px_per_cell)
    if ppc != px_per_cell:
        result["warnings"].append(f"Picture scale lowered from {px_per_cell} to {ppc} px per cell to keep it "
                                  f"under {MAX_PNG_SIDE} px.")
    result["png_px_per_cell"] = ppc
    png = render_png(grid, result, ppc)
    svg = render_svg(plan, result).encode()
    dxf_text = render_dxf(plan, result).encode("ascii") if dxf else None
    blob = gzip.compress(plain, mtime=0)
    names_out = ["map.raw.gz", "rooms.json", "floorplan.png", "floorplan.svg"] + (["floorplan.dxf"] if dxf else [])

    target = pathlib.Path(out_dir).expanduser() if out_dir else default_out_dir()
    target = pathlib.Path(os.path.abspath(target))
    if out_dir is None:
        base, n = target, 2
        while target.exists():
            target = base.with_name(f"{base.name}-{n}")
            n += 1
    if target.exists() or target.is_symlink():
        raise ValueError(f"Output folder {target} already exists. Choose a new --out folder.")
    _private_dir(target.parent)
    tmp = pathlib.Path(tempfile.mkdtemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent))
    try:
        os.chmod(tmp, 0o700)
        _write_private(tmp / "map.raw.gz", blob)
        _write_private(tmp / "rooms.json", (json.dumps(result, indent=1) + "\n").encode())
        _write_private(tmp / "floorplan.png", png)
        _write_private(tmp / "floorplan.svg", svg)
        if dxf_text is not None:
            _write_private(tmp / "floorplan.dxf", dxf_text)
        os.rename(tmp, target)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return {
        "out_dir": str(target),
        "files": {name: str(target / name) for name in names_out},
        "house": result["house"],
        "scale_factor": result["scale_factor"],
        "plan_rotation_deg": plan.rotation_deg,
        "doorways": [{k: d[k] for k in ("rooms", "width_mm", "width_ft_in", "centre_mm")} for d in plan.doorways],
        "rooms": {key: {k: r[k] for k in ("name", "width_mm", "depth_mm", "width_ft_in", "depth_ft_in",
                                          "area_m2", "area_ft2")}
                  for key, r in result["rooms"].items()},
        "accuracy": ACCURACY_NOTE,
        "warnings": result["warnings"],
    }
