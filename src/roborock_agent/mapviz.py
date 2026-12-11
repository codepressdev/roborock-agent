"""Map pictures an agent can read coordinates from, and coverage checks for a cleaned area."""

from __future__ import annotations

import io
import math
from typing import Any, Iterable

from PIL import Image, ImageDraw, ImageFont
from vacuum_map_parser_base.map_data import Point

ROBOT_CLEAN_RADIUS_MM = 150  # roughly half the robot's cleaning width


def to_px(dims, x: float, y: float) -> tuple[float, float]:  # noqa: ANN001
    p = dims.to_img(Point(x, y))
    return p.x, p.y


def to_mm(dims, px: float, py: float) -> tuple[int, int]:  # noqa: ANN001
    """Inverse of ImageDimensions.to_img for Roborock maps (50 mm per map pixel)."""
    ix = px / dims.scale + dims.left
    iy = dims.height - 1 - py / dims.scale + dims.top
    return round(ix * 50), round(iy * 50)


def path_points(md) -> list[Point]:  # noqa: ANN001
    if not md.path or not md.path.path:
        return []
    out: list[Point] = []
    for seg in md.path.path:
        out.extend(seg if isinstance(seg, list) else [seg])
    return out


def _font(size: int):  # noqa: ANN202
    for name in ("Arial.ttf", "DejaVuSans.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render(
    md,  # noqa: ANN001
    base: Image.Image,
    *,
    crop_mm: tuple[float, float, float, float] | None = None,
    zone: tuple[float, float, float, float] | None = None,
    marks: Iterable[tuple[float, float, str]] = (),
    uncovered: Iterable[tuple[float, float, float, float]] = (),
    grid_mm: int = 1000,
) -> bytes:
    """Draw a labelled millimetre grid, an optional zone, marks and uncovered cells; optionally crop and enlarge."""
    dims = md.image.dimensions
    img = base.convert("RGB")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    for cx0, cy0, cx1, cy1 in uncovered:
        (ax, ay), (bx, by) = to_px(dims, cx0, cy0), to_px(dims, cx1, cy1)
        d.rectangle([min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)], fill=(255, 0, 0, 120))
    if zone:
        (ax, ay), (bx, by) = to_px(dims, zone[0], zone[1]), to_px(dims, zone[2], zone[3])
        d.rectangle([min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)], outline=(255, 0, 255, 255), width=3)
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

    if crop_mm:
        (ax, ay), (bx, by) = to_px(dims, crop_mm[0], crop_mm[1]), to_px(dims, crop_mm[2], crop_mm[3])
        box = (max(0, int(min(ax, bx))), max(0, int(min(ay, by))),
               min(img.width, int(max(ax, bx)) + 1), min(img.height, int(max(ay, by)) + 1))
    else:
        box = (0, 0, img.width, img.height)
    img = img.crop(box)
    zoom = max(1.0, 900 / max(1, img.width))
    img = img.resize((round(img.width * zoom), round(img.height * zoom)), Image.NEAREST)

    def px(x: float, y: float) -> tuple[float, float]:
        u, v = to_px(dims, x, y)
        return (u - box[0]) * zoom, (v - box[1]) * zoom

    d = ImageDraw.Draw(img)
    font = _font(14)
    # Grid lines: find the mm range visible in the picture.
    x_mm0, y_mm1 = to_mm(dims, box[0], box[1])
    x_mm1, y_mm0 = to_mm(dims, box[2], box[3])
    gx = math.ceil(min(x_mm0, x_mm1) / grid_mm) * grid_mm
    while gx <= max(x_mm0, x_mm1):
        u, _ = px(gx, 0)
        d.line([(u, 0), (u, img.height)], fill=(255, 255, 255), width=1)
        d.text((u + 3, 3), str(gx), fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        gx += grid_mm
    gy = math.ceil(min(y_mm0, y_mm1) / grid_mm) * grid_mm
    while gy <= max(y_mm0, y_mm1):
        _, v = px(0, gy)
        d.line([(0, v), (img.width, v)], fill=(255, 255, 255), width=1)
        d.text((3, v + 3), str(gy), fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        gy += grid_mm
    for x, y, label in marks:
        u, v = px(x, y)
        d.ellipse([u - 6, v - 6, u + 6, v + 6], outline=(255, 0, 255), width=3)
        d.text((u + 9, v - 8), label, fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    d.text((img.width - 230, img.height - 20), "grid labels: map mm (x across, y up)", fill=(255, 255, 255),
           font=_font(12), stroke_width=2, stroke_fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _seg_dist(px_: float, py_: float, a: Point, b: Point) -> float:
    dx, dy = b.x - a.x, b.y - a.y
    if dx == 0 and dy == 0:
        return math.hypot(px_ - a.x, py_ - a.y)
    t = max(0.0, min(1.0, ((px_ - a.x) * dx + (py_ - a.y) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px_ - (a.x + t * dx), py_ - (a.y + t * dy))


def coverage(md, zone: tuple[float, float, float, float], cell_mm: int = 100) -> dict[str, Any]:  # noqa: ANN001
    """Share of the zone's floor cells the robot's path passed over during the current or last job.

    Cells the map marks as walls, furniture or outside the floor are skipped, so a zone that
    includes a bed frame or a wall is not reported as missed there.
    """
    x0, x1 = sorted((zone[0], zone[2]))
    y0, y1 = sorted((zone[1], zone[3]))
    dims = md.image.dimensions
    base = md.image.data.convert("RGB")
    pix = base.load()
    pts = path_points(md)
    segs = [(a, b) for a, b in zip(pts, pts[1:])
            if max(a.x, b.x) >= x0 - 400 and min(a.x, b.x) <= x1 + 400
            and max(a.y, b.y) >= y0 - 400 and min(a.y, b.y) <= y1 + 400]
    floor_cells = covered = 0
    missed: list[tuple[float, float, float, float]] = []
    y = y0
    while y < y1:
        x = x0
        while x < x1:
            cx, cy = x + cell_mm / 2, y + cell_mm / 2
            u, v = to_px(dims, cx, cy)
            if 0 <= u < base.width and 0 <= v < base.height and _is_floor(pix[int(u), int(v)]):
                floor_cells += 1
                if any(_seg_dist(cx, cy, a, b) <= ROBOT_CLEAN_RADIUS_MM for a, b in segs):
                    covered += 1
                else:
                    missed.append((x, y, x + cell_mm, y + cell_mm))
            x += cell_mm
        y += cell_mm
    pct = round(100 * covered / floor_cells, 1) if floor_cells else None
    return {"zone": [x0, y0, x1, y1], "floor_cells": floor_cells, "covered_cells": covered,
            "covered_percent": pct, "missed_cells": missed}


# Colours the map renderer uses for things that are not open floor: background, walls/furniture, unknown.
_NOT_FLOOR = [(19, 87, 148), (93, 109, 126), (0, 0, 0), (255, 255, 255)]


def _is_floor(rgb: tuple[int, int, int]) -> bool:
    r, g, b = rgb[:3]
    return all(abs(r - c[0]) + abs(g - c[1]) + abs(b - c[2]) > 40 for c in _NOT_FLOOR)
