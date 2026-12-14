"""A dimensioned floor plan from the robot's raw 50 mm SLAM grid (not the rendered map picture).

decode() reads the raw map blob, measure() sizes every room along the house's own axes, render_png() draws a
true-scale picture and export() writes everything into a private folder in one step (temp folder, then rename).
Pure Python plus Pillow: no numpy.
"""

from __future__ import annotations

import gzip
import io
import json
import math
import os
import pathlib
import random
import shutil
import tempfile
import time
import zlib
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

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

    bar = 1000 // RESOLUTION_MM * ppc
    bx, by = MARGIN_PX, canvas.height - FOOTER_PX + 8
    d.rectangle([bx, by, bx + bar, by + 5], fill=TEXT_RGB)
    for tick in (bx, bx + bar):
        d.line([(tick, by - 4), (tick, by + 9)], fill=TEXT_RGB, width=2)
    d.text((bx + bar + 8, by - 6), "1 m", fill=TEXT_RGB, font=small_font)
    note = f"1 cell = {RESOLUTION_MM} mm = {ppc} px · sizes ±{RESOLUTION_MM} mm"
    d.text((bx, by + 14), note, fill=(110, 110, 116), font=mapviz._font(11))
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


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
           px_per_cell: int = 8) -> dict[str, Any]:
    """Decode, measure and draw, then write map.raw.gz, rooms.json and floorplan.png into one new private folder.

    Everything is computed first and written into a temporary folder next to the target, which is then renamed,
    so a failure leaves no partial output. Raises ValueError for an unusable blob or an existing target.
    """
    plain = unpack(raw)
    grid = decode(plain)
    result = measure(grid, names)
    ppc = fit_px_per_cell(grid, px_per_cell)
    if ppc != px_per_cell:
        result["warnings"].append(f"Picture scale lowered from {px_per_cell} to {ppc} px per cell to keep it "
                                  f"under {MAX_PNG_SIDE} px.")
    result["png_px_per_cell"] = ppc
    png = render_png(grid, result, ppc)
    blob = gzip.compress(plain, mtime=0)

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
        os.rename(tmp, target)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return {
        "out_dir": str(target),
        "files": {name: str(target / name) for name in ("map.raw.gz", "rooms.json", "floorplan.png")},
        "house": result["house"],
        "rooms": {key: {k: r[k] for k in ("name", "width_mm", "depth_mm", "width_ft_in", "depth_ft_in",
                                          "area_m2", "area_ft2")}
                  for key, r in result["rooms"].items()},
        "accuracy": ACCURACY_NOTE,
        "warnings": result["warnings"],
    }
