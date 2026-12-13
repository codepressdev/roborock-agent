"""Fast (< 100 ms) local floor-anomaly pre-screener, 1:1 native ROI cropper, and scan contact sheets.

Uses only Pillow and Python stdlib so roborock-agent stays lightweight and deterministic.
All staged images are written atomically into config.sheet_directory() (0700 dir, 0600 files)
with bounded retention.
"""

from __future__ import annotations

import io
import math
import os
import secrets
import tempfile
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageStat

from . import config, projection

MAX_CROPS = 3
MAX_STAGED_FILES = 24
ANALYSIS_WIDTH = 160
MIN_CROP_SIDE = 192
MAX_CROP_SIDE = 384
TILE_WIDTH = 640
TILE_HEIGHT = 360
TILE_HEADER_H = 30

_BOX_COLORS = ("#00e5ff", "#ffd600", "#ff6e40")


def _font(size: int) -> Any:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow 10.0
        return ImageFont.load_default()


@dataclass(frozen=True)
class PhotoSignature:
    mean_rgb: tuple[float, float, float]
    hist64: tuple[float, ...]
    bright_target: bool


@dataclass
class Candidate:
    heading_index: int
    heading_deg: float
    box_px: tuple[int, int, int, int]
    score: float
    anomaly_strength: float
    photo_similarity: float | None
    local_flags: list[str]
    projected_mm: dict[str, int] | None
    suggested_zone_mm: list[int] | None
    reapproach_only: bool
    reapproach_mm: dict[str, int] | None


def _build_hist64(rgb_samples: Sequence[tuple[int, int, int]]) -> tuple[float, ...]:
    bins = [0.0] * 64
    if not rgb_samples:
        return tuple(bins)
    for r, g, b in rgb_samples:
        idx = ((r >> 6) << 4) | ((g >> 6) << 2) | (b >> 6)
        bins[idx] += 1.0
    norm = math.sqrt(sum(v * v for v in bins))
    if norm <= 1e-9:
        return tuple(bins)
    inv = 1.0 / norm
    return tuple(v * inv for v in bins)


def _extract_photo_signature(photo_bytes: bytes) -> PhotoSignature:
    try:
        with Image.open(io.BytesIO(photo_bytes)) as opened:
            img = opened.convert("RGB").resize((48, 48), Image.BILINEAR)
    except Exception as exc:
        raise ValueError("Reference photo is not a readable image.") from exc

    raw = img.tobytes()
    w, h = img.size
    # Sample border pixels to estimate the background floor colour in the reference photo.
    border: list[tuple[int, int, int]] = []
    for x in range(w):
        for y in (0, 1, h - 2, h - 1):
            i = (y * w + x) * 3
            border.append((raw[i], raw[i + 1], raw[i + 2]))
    for y in range(2, h - 2):
        for x in (0, 1, w - 2, w - 1):
            i = (y * w + x) * 3
            border.append((raw[i], raw[i + 1], raw[i + 2]))
    br = sorted(p[0] for p in border)[len(border) // 2]
    bg = sorted(p[1] for p in border)[len(border) // 2]
    bb = sorted(p[2] for p in border)[len(border) // 2]

    scored: list[tuple[int, tuple[int, int, int]]] = []
    center: list[tuple[int, int, int]] = []
    for y in range(h):
        in_cy = h // 4 <= y < (3 * h) // 4
        for x in range(w):
            i = (y * w + x) * 3
            rgb = (raw[i], raw[i + 1], raw[i + 2])
            d = max(abs(rgb[0] - br), abs(rgb[1] - bg), abs(rgb[2] - bb))
            scored.append((d, rgb))
            if in_cy and w // 4 <= x < (3 * w) // 4:
                center.append(rgb)

    max_d = max((item[0] for item in scored), default=0)
    if max_d >= 20:
        scored.sort(key=lambda item: item[0], reverse=True)
        salient = [rgb for d, rgb in scored[: max(16, len(scored) // 4)] if d >= max(16, max_d * 0.45)]
        if len(salient) < 8:
            salient = [rgb for _, rgb in scored[: max(16, len(scored) // 5)]]
    else:
        salient = center or [rgb for _, rgb in scored]

    n = len(salient)
    mr = sum(p[0] for p in salient) / n
    mg = sum(p[1] for p in salient) / n
    mb = sum(p[2] for p in salient) / n
    bright_target = min(mr, mg, mb) >= 215.0 and (max(mr, mg, mb) - min(mr, mg, mb)) <= 28.0
    return PhotoSignature(mean_rgb=(mr, mg, mb), hist64=_build_hist64(salient), bright_target=bright_target)


def _score_crop_against_photo(
    crop_img: Image.Image,
    floor_rgb: tuple[int, int, int],
    ref: PhotoSignature,
) -> float:
    small = crop_img.resize((32, 32), Image.BILINEAR)
    raw = small.tobytes()
    fr, fg, fb = floor_rgb
    salient: list[tuple[int, int, int]] = []
    all_px: list[tuple[int, int, int]] = []
    for i in range(0, len(raw), 3):
        rgb = (raw[i], raw[i + 1], raw[i + 2])
        all_px.append(rgb)
        if max(abs(rgb[0] - fr), abs(rgb[1] - fg), abs(rgb[2] - fb)) >= 18:
            salient.append(rgb)
    samples = salient if len(salient) >= 6 else all_px
    n = len(samples)
    mr = sum(p[0] for p in samples) / n
    mg = sum(p[1] for p in samples) / n
    mb = sum(p[2] for p in samples) / n
    rgb_dist = math.sqrt((mr - ref.mean_rgb[0]) ** 2 + (mg - ref.mean_rgb[1]) ** 2 + (mb - ref.mean_rgb[2]) ** 2)
    color_sim = max(0.0, 1.0 - rgb_dist / 240.0)
    cand_hist = _build_hist64(samples)
    hist_sim = sum(a * b for a, b in zip(cand_hist, ref.hist64))
    return max(0.0, min(1.0, 0.55 * color_sim + 0.45 * hist_sim))


def _floor_band_y(model: projection.CameraModel, width: int, height: int) -> tuple[int, int]:
    hy = model.horizon_y(image_size=(width, height))
    if hy is not None and 0.0 <= hy < height * 0.85:
        y_start = min(height - 16, max(int(math.ceil(hy)) + 6, int(height * 0.36)))
    else:
        y_start = int(height * 0.45)
    y_end = max(y_start + 16, height - 2)
    return y_start, min(height, y_end)


def _refine_native_box(
    rgb: Image.Image,
    coarse_box: tuple[int, int, int, int],
    floor_rgb: tuple[int, int, int],
    y_start: int,
) -> tuple[int, int, int, int]:
    """Tighten a coarse grid bounding box to native pixel precision inside its local crop."""
    left, top, right, bottom = coarse_box
    w, h = rgb.size
    crop = rgb.crop((left, top, right, bottom))
    cw, ch = crop.size
    if cw * ch > 240 * 240:
        return coarse_box
    raw = crop.tobytes()
    fr, fg, fb = floor_rgb
    # Adaptive local threshold relative to peak contrast in the coarse window.
    max_d = 0
    for i in range(0, len(raw), 3):
        d = max(abs(raw[i] - fr), abs(raw[i + 1] - fg), abs(raw[i + 2] - fb))
        if d > max_d:
            max_d = d
    if max_d < 22:
        return coarse_box
    thresh = max(18, int(max_d * 0.45))
    min_x, min_y = cw, ch
    max_x = max_y = -1
    idx = 0
    for y in range(ch):
        for x in range(cw):
            d = max(abs(raw[idx] - fr), abs(raw[idx + 1] - fg), abs(raw[idx + 2] - fb))
            idx += 3
            if d >= thresh:
                if x < min_x:
                    min_x = x
                if x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y
    if max_x < min_x or max_y < min_y:
        return coarse_box
    nl = max(0, left + min_x - 2)
    nt = max(y_start, top + min_y - 2)
    nr = min(w, left + max_x + 3)
    nb = min(h, top + max_y + 3)
    if nr - nl < 8 or nb - nt < 8:
        return coarse_box
    return (nl, nt, nr, nb)


def detect_candidates(
    image: Image.Image,
    model: projection.CameraModel,
    pose_x_mm: float,
    pose_y_mm: float,
    heading_deg: float,
    *,
    heading_index: int = 0,
    photo_sig: PhotoSignature | None = None,
    allow_reapproach: bool = True,
) -> list[Candidate]:
    """Run fast local floor-anomaly + glare/edge pre-screening on one RGB frame."""
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    w, h = rgb.size
    y_start, y_end = _floor_band_y(model, w, h)
    band_h = y_end - y_start
    if band_h < 16 or w < 32:
        return []

    aw = min(ANALYSIS_WIDTH, w)
    ah = max(24, round(band_h * (aw / w)))
    band = rgb.crop((0, y_start, w, y_end))
    small = band.resize((aw, ah), Image.BILINEAR)

    # Local illumination-normalized floor difference + mild global floor difference (all C-accelerated in Pillow).
    local_bg = small.filter(ImageFilter.BoxBlur(7))
    ldiff = ImageChops.difference(small, local_bg)
    lr, lg, lb = ldiff.split()
    anom_local = ImageChops.lighter(ImageChops.lighter(lr, lg), lb)

    med_stat = ImageStat.Stat(small).median
    floor_rgb = (int(med_stat[0]), int(med_stat[1]), int(med_stat[2]))
    gdiff = ImageChops.difference(small, Image.new("RGB", (aw, ah), floor_rgb))
    gr, gg, gb = gdiff.split()
    anom_global = ImageChops.lighter(ImageChops.lighter(gr, gg), gb)

    anom_img = Image.blend(anom_local, anom_global, 0.25)
    edges_img = small.convert("L").filter(ImageFilter.FIND_EDGES)

    stat = ImageStat.Stat(anom_img)
    mean_a = stat.mean[0]
    std_a = stat.stddev[0]
    threshold = max(16.0, mean_a + 2.4 * std_a)

    anom_bytes = anom_img.tobytes()
    edge_bytes = edges_img.tobytes()
    rgb_bytes = small.tobytes()
    total_cells = aw * ah

    # Connected components over supra-threshold cells.
    visited = bytearray(total_cells)
    raw_blobs: list[tuple[int, int, int, int, int, float, int, float]] = []
    # (x0, y0, x1, y1, count, sum_anom, glare_count, sum_edge)
    for idx in range(total_cells):
        val = anom_bytes[idx]
        if val < threshold or visited[idx]:
            continue
        stack = [idx]
        visited[idx] = 1
        bx0 = bx1 = idx % aw
        by0 = by1 = idx // aw
        count = 0
        sum_a = 0.0
        peak_a = 0
        glare_n = 0
        sum_e = 0.0
        while stack:
            cur = stack.pop()
            cx = cur % aw
            cy = cur // aw
            a_v = anom_bytes[cur]
            count += 1
            sum_a += a_v
            if a_v > peak_a:
                peak_a = a_v
            sum_e += edge_bytes[cur]
            p3 = cur * 3
            r_v, g_v, b_v = rgb_bytes[p3], rgb_bytes[p3 + 1], rgb_bytes[p3 + 2]
            hi = max(r_v, g_v, b_v)
            lo = min(r_v, g_v, b_v)
            if hi >= 235 and lo >= 210 and (hi - lo) <= 26:
                glare_n += 1
            if cx < bx0:
                bx0 = cx
            elif cx > bx1:
                bx1 = cx
            if cy < by0:
                by0 = cy
            elif cy > by1:
                by1 = cy
            if cx > 0:
                nb = cur - 1
                if not visited[nb] and anom_bytes[nb] >= threshold:
                    visited[nb] = 1
                    stack.append(nb)
            if cx + 1 < aw:
                nb = cur + 1
                if not visited[nb] and anom_bytes[nb] >= threshold:
                    visited[nb] = 1
                    stack.append(nb)
            if cy > 0:
                nb = cur - aw
                if not visited[nb] and anom_bytes[nb] >= threshold:
                    visited[nb] = 1
                    stack.append(nb)
            if cy + 1 < ah:
                nb = cur + aw
                if not visited[nb] and anom_bytes[nb] >= threshold:
                    visited[nb] = 1
                    stack.append(nb)
        if (count >= 2 or peak_a >= 45) and count <= total_cells * 0.35:
            raw_blobs.append((bx0, by0, bx1, by1, count, sum_a, glare_n, sum_e))

    if not raw_blobs:
        return []

    # Merge nearby fragments (within 3 analysis cells) so scattered crumbs stay one crisp ROI.
    merge_gap = 3
    merged: list[list[Any]] = []
    for blob in sorted(raw_blobs, key=lambda b: b[5], reverse=True):
        bx0, by0, bx1, by1, cnt, sum_a, glr, sum_e = blob
        placed = False
        for m in merged:
            if not (bx1 + merge_gap < m[0] or bx0 - merge_gap > m[2] or by1 + merge_gap < m[1] or by0 - merge_gap > m[3]):
                m[0] = min(m[0], bx0)
                m[1] = min(m[1], by0)
                m[2] = max(m[2], bx1)
                m[3] = max(m[3], by1)
                m[4] += cnt
                m[5] += sum_a
                m[6] += glr
                m[7] += sum_e
                placed = True
                break
        if not placed:
            merged.append([bx0, by0, bx1, by1, cnt, sum_a, glr, sum_e])

    sx = w / aw
    sy = band_h / ah
    candidates: list[Candidate] = []
    # Cap detailed photo scoring to the strongest 12 blobs for predictable sub-100 ms runtime.
    merged.sort(key=lambda m: m[5], reverse=True)
    for bx0, by0, bx1, by1, cnt, sum_a, glr, sum_e in merged[:12]:
        left = max(0, int(math.floor(bx0 * sx)) - 6)
        top = max(y_start, int(math.floor(y_start + by0 * sy)) - 6)
        right = min(w, int(math.ceil((bx1 + 1) * sx)) + 6)
        bottom = min(h, int(math.ceil(y_start + (by1 + 1) * sy)) + 6)
        if right - left < 16:
            cx_px = (left + right) // 2
            left = max(0, cx_px - 8)
            right = min(w, left + 16)
        if bottom - top < 16:
            cy_px = (top + bottom) // 2
            top = max(y_start, cy_px - 8)
            bottom = min(h, top + 16)
        left, top, right, bottom = _refine_native_box(rgb, (left, top, right, bottom), floor_rgb, y_start)

        mean_anom = sum_a / max(1, cnt)
        glare_frac = glr / max(1, cnt)
        edge_mean = sum_e / max(1, cnt)
        bw_cells = bx1 - bx0 + 1
        bh_cells = by1 - by0 + 1
        aspect = max(bw_cells / max(1, bh_cells), bh_cells / max(1, bw_cells))

        flags = ["anomaly"]
        if glare_frac >= 0.45:
            flags.append("specular_glare")
        if edge_mean >= 45.0 and aspect >= 3.2:
            flags.append("possible_cable_or_obstacle")
        elif edge_mean >= 55.0:
            flags.append("high_edge")

        crop_native = rgb.crop((left, top, right, bottom))
        crop_luma = ImageStat.Stat(crop_native.convert("L")).mean[0]
        if crop_luma < 55.0:
            flags.append("dark_patch")

        projected_mm: dict[str, int] | None = None
        suggested_zone: list[int] | None = None
        reapproach_only = False
        reapproach_mm: dict[str, int] | None = None
        range_bonus = 0.0
        try:
            proj = projection.project_box(
                model,
                (left, top, right, bottom),
                pose_x_mm,
                pose_y_mm,
                heading_deg,
                (w, h),
                allow_reapproach=allow_reapproach,
            )
            projected_mm = {
                **proj["target_mm"],
                **proj["robot_local_mm"],
            }
            suggested_zone = proj["zone_mm"]
            reapproach_only = bool(proj["reapproach_only"])
            reapproach_mm = proj["reapproach_mm"]
            if reapproach_only:
                flags.append("reapproach_only")
                range_bonus = 0.03
            else:
                range_bonus = 0.08
        except projection.ProjectionError:
            flags.append("out_of_range")
            range_bonus = -0.25

        anom_norm = min(1.0, mean_anom / 85.0)
        photo_sim: float | None = None
        if photo_sig is not None:
            photo_sim = _score_crop_against_photo(crop_native, floor_rgb, photo_sig)
            if photo_sim >= 0.55:
                flags.append("photo_match")
            score = 0.72 * photo_sim + 0.28 * anom_norm + range_bonus
        else:
            score = anom_norm + range_bonus

        if "specular_glare" in flags and not (photo_sig and photo_sig.bright_target):
            score *= 0.35

        candidates.append(
            Candidate(
                heading_index=heading_index,
                heading_deg=heading_deg,
                box_px=(left, top, right, bottom),
                score=round(score, 4),
                anomaly_strength=round(mean_anom, 2),
                photo_similarity=round(photo_sim, 4) if photo_sim is not None else None,
                local_flags=flags,
                projected_mm=projected_mm,
                suggested_zone_mm=suggested_zone,
                reapproach_only=reapproach_only,
                reapproach_mm=reapproach_mm,
            )
        )

    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates


def _native_crop_window(box_px: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    left, top, right, bottom = box_px
    bw = right - left
    bh = bottom - top
    pad = max(48, int(max(bw, bh) * 0.75))
    cw = max(MIN_CROP_SIDE, min(MAX_CROP_SIDE, bw + 2 * pad))
    ch = max(MIN_CROP_SIDE, min(MAX_CROP_SIDE, bh + 2 * pad))
    cw = min(cw, width)
    ch = min(ch, height)
    cx = (left + right) // 2
    cy = (top + bottom) // 2
    x0 = max(0, min(width - cw, cx - cw // 2))
    y0 = max(0, min(height - ch, cy - ch // 2))
    return (x0, y0, x0 + cw, y0 + ch)


def render_overview(
    image: Image.Image,
    model: projection.CameraModel,
    candidates: Sequence[Candidate],
    *,
    heading_deg: float,
) -> Image.Image:
    """Draw pixel axes, horizon indicator, and ranked candidate boxes onto a copy of the frame."""
    canvas = (image if image.mode == "RGB" else image.convert("RGB")).copy()
    w, h = canvas.size
    draw = ImageDraw.Draw(canvas)
    font_sm = _font(14)
    font_tag = _font(16)

    # Pixel ruler ticks on top and left edges.
    step_x = 200 if w >= 900 else 100
    step_y = 100
    for x in range(0, w, step_x):
        draw.line([(x, 0), (x, 12)], fill="white", width=2)
        if x > 0:
            draw.text((x + 3, 2), str(x), fill="white", font=font_sm, stroke_width=2, stroke_fill="black")
    for y in range(step_y, h, step_y):
        draw.line([(0, y), (12, y)], fill="white", width=2)
        draw.text((15, y - 7), str(y), fill="white", font=font_sm, stroke_width=2, stroke_fill="black")

    hy = model.horizon_y(image_size=(w, h))
    if hy is not None and 0 <= hy < h:
        iy = int(round(hy))
        for x in range(0, w, 24):
            draw.line([(x, iy), (min(w, x + 12), iy)], fill="#ffcc80", width=1)
        draw.text((w - 130, max(2, iy - 18)), f"horizon y={iy}", fill="#ffcc80",
                  font=font_sm, stroke_width=2, stroke_fill="black")

    draw.text((w - 220, h - 22), f"{w}x{h} px  hdg={heading_deg:.0f} deg",
              fill="white", font=font_sm, stroke_width=2, stroke_fill="black")

    for rank, cand in enumerate(candidates, start=1):
        color = _BOX_COLORS[(rank - 1) % len(_BOX_COLORS)]
        l, t, r, b = cand.box_px
        draw.rectangle([l, t, r, b], outline=color, width=3)
        dist_note = ""
        if cand.projected_mm:
            dist_note = f" {cand.projected_mm['range_mm']}mm"
            if cand.reapproach_only:
                dist_note += " reapproach"
        label = f"#{rank}{dist_note}"
        ty = max(18, t - 20)
        draw.text((l, ty), label, fill=color, font=font_tag, stroke_width=2, stroke_fill="black")
    return canvas


def render_scan_sheet(
    frames: Sequence[tuple[int, float, Image.Image]],
    candidates: Sequence[Candidate],
) -> Image.Image:
    """Build a labelled multi-heading contact sheet highlighting top candidates."""
    n = len(frames)
    cols = 2 if n > 1 else 1
    rows = math.ceil(n / cols)
    stride_y = TILE_HEIGHT + TILE_HEADER_H
    sheet = Image.new("RGB", (cols * TILE_WIDTH, rows * stride_y), "#121a1e")
    draw = ImageDraw.Draw(sheet)
    font_hdr = _font(18)
    font_sm = _font(13)

    by_heading: dict[int, list[tuple[int, Candidate]]] = {}
    for rank, cand in enumerate(candidates, start=1):
        by_heading.setdefault(cand.heading_index, []).append((rank, cand))

    for slot, (h_idx, h_deg, frame) in enumerate(frames):
        ox = (slot % cols) * TILE_WIDTH
        oy = (slot // cols) * stride_y
        rgb = frame if frame.mode == "RGB" else frame.convert("RGB")
        orig_w, orig_h = rgb.size
        tile = rgb.resize((TILE_WIDTH, TILE_HEIGHT), Image.BILINEAR)
        sheet.paste(tile, (ox, oy + TILE_HEADER_H))
        draw.text((ox + 10, oy + 5), f"H{h_idx}   {h_deg:+.0f} deg   ({orig_w}x{orig_h})",
                  fill="white", font=font_hdr)

        sx = TILE_WIDTH / orig_w
        sy = TILE_HEIGHT / orig_h
        for tick_x in range(200, orig_w, 200):
            tx = ox + round(tick_x * sx)
            draw.line([(tx, oy + TILE_HEADER_H), (tx, oy + TILE_HEADER_H + 8)], fill="white", width=1)
        for tick_y in range(200, orig_h, 200):
            ty = oy + TILE_HEADER_H + round(tick_y * sy)
            draw.line([(ox, ty), (ox + 8, ty)], fill="white", width=1)

        for rank, cand in by_heading.get(h_idx, ()):
            color = _BOX_COLORS[(rank - 1) % len(_BOX_COLORS)]
            l, t, r, b = cand.box_px
            rect = [
                ox + round(l * sx),
                oy + TILE_HEADER_H + round(t * sy),
                ox + round(r * sx),
                oy + TILE_HEADER_H + round(b * sy),
            ]
            draw.rectangle(rect, outline=color, width=3)
            draw.text((rect[0], max(oy + TILE_HEADER_H + 2, rect[1] - 16)), f"#{rank}",
                      fill=color, font=font_sm, stroke_width=2, stroke_fill="black")
    return sheet


class SpotStore:
    """Bounded private JPEG staging in config.sheet_directory() (0700 dir, 0600 files)."""

    def __init__(self, max_files: int = MAX_STAGED_FILES) -> None:
        self._max_files = max_files
        self.files: deque[Path] = deque()

    def stage_jpeg(self, image: Image.Image, *, prefix: str = "spot", quality: int = 88) -> Path:
        directory = config.sheet_directory()
        tmp = tempfile.NamedTemporaryFile(dir=directory, prefix=f"{prefix}-", delete=False)
        tmp_path = Path(tmp.name)
        try:
            with tmp as f:
                image.convert("RGB").save(f, format="JPEG", quality=quality)
                f.flush()
            os.chmod(tmp_path, 0o600)
            while len(self.files) >= self._max_files:
                old = self.files.popleft()
                with suppress(OSError):
                    old.unlink(missing_ok=True)
            final = tmp_path.with_name(f"{prefix}-{secrets.token_hex(12)}.jpg")
            tmp_path.replace(final)
            self.files.append(final)
            return final
        finally:
            with suppress(OSError):
                tmp_path.unlink(missing_ok=True)

    def clear(self) -> None:
        while self.files:
            path = self.files.popleft()
            with suppress(OSError):
                path.unlink(missing_ok=True)


def run_inspect(
    image: Image.Image,
    model: projection.CameraModel,
    pose_x_mm: float,
    pose_y_mm: float,
    heading_deg: float,
    store: SpotStore,
    *,
    photo_bytes: bytes | None = None,
    max_crops: int = MAX_CROPS,
) -> dict[str, Any]:
    """Pre-screen a stationary frame, stage annotated overview + 1:1 native crops, return payload."""
    t0 = time.perf_counter()
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    photo_sig = _extract_photo_signature(photo_bytes) if photo_bytes else None
    candidates = detect_candidates(
        rgb,
        model,
        pose_x_mm,
        pose_y_mm,
        heading_deg,
        heading_index=0,
        photo_sig=photo_sig,
        allow_reapproach=True,
    )
    top = candidates[:max_crops]
    prescreen_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    overview = render_overview(rgb, model, top, heading_deg=heading_deg)
    overview_path = store.stage_jpeg(overview, prefix="spot", quality=88)

    w, h = rgb.size
    crops_out: list[dict[str, Any]] = []
    for rank, cand in enumerate(top, start=1):
        cw = _native_crop_window(cand.box_px, w, h)
        native_crop = rgb.crop(cw)
        crop_path = store.stage_jpeg(native_crop, prefix="crop", quality=92)
        crops_out.append({
            "rank": rank,
            "heading_index": 0,
            "heading_deg": round(heading_deg, 2),
            "box_px": list(cand.box_px),
            "crop_image": str(crop_path),
            "crop_box_px": list(cw),
            "crop_size_px": [native_crop.width, native_crop.height],
            "projected_mm": cand.projected_mm,
            "suggested_zone_mm": cand.suggested_zone_mm,
            "reapproach_only": cand.reapproach_only,
            "reapproach_mm": cand.reapproach_mm,
            "score": cand.score,
            "local_flags": cand.local_flags,
        })

    return {
        "image": str(overview_path),
        "image_size": [w, h],
        "crops": crops_out,
        "prescreen_ms": prescreen_ms,
        "calibrated": model.calibrated,
    }


def run_scan(
    frames: Sequence[tuple[int, float, Image.Image]],
    model: projection.CameraModel,
    pose_x_mm: float,
    pose_y_mm: float,
    store: SpotStore,
    *,
    photo_bytes: bytes | None = None,
    max_crops: int = MAX_CROPS,
) -> dict[str, Any]:
    """Pre-screen all scanned headings, stage contact sheet + top 1:1 native crops, return payload."""
    t0 = time.perf_counter()
    photo_sig = _extract_photo_signature(photo_bytes) if photo_bytes else None
    rgb_frames: list[tuple[int, float, Image.Image]] = []
    all_candidates: list[Candidate] = []
    for h_idx, h_deg, frame in frames:
        rgb = frame if frame.mode == "RGB" else frame.convert("RGB")
        rgb_frames.append((h_idx, h_deg, rgb))
        all_candidates.extend(
            detect_candidates(
                rgb,
                model,
                pose_x_mm,
                pose_y_mm,
                h_deg,
                heading_index=h_idx,
                photo_sig=photo_sig,
                allow_reapproach=True,
            )
        )

    all_candidates.sort(key=lambda c: c.score, reverse=True)
    top = all_candidates[:max_crops]
    prescreen_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    sheet = render_scan_sheet(rgb_frames, top)
    sheet_path = store.stage_jpeg(sheet, prefix="scan", quality=86)

    frame_by_heading = {h_idx: rgb for h_idx, _, rgb in rgb_frames}
    crops_out: list[dict[str, Any]] = []
    for rank, cand in enumerate(top, start=1):
        src = frame_by_heading[cand.heading_index]
        cw = _native_crop_window(cand.box_px, src.width, src.height)
        native_crop = src.crop(cw)
        crop_path = store.stage_jpeg(native_crop, prefix="crop", quality=92)
        crops_out.append({
            "rank": rank,
            "heading_index": cand.heading_index,
            "heading_deg": round(cand.heading_deg, 2),
            "box_px": list(cand.box_px),
            "crop_image": str(crop_path),
            "crop_box_px": list(cw),
            "crop_size_px": [native_crop.width, native_crop.height],
            "projected_mm": cand.projected_mm,
            "suggested_zone_mm": cand.suggested_zone_mm,
            "reapproach_only": cand.reapproach_only,
            "reapproach_mm": cand.reapproach_mm,
            "score": cand.score,
            "local_flags": cand.local_flags,
        })

    return {
        "image": str(sheet_path),
        "crops": crops_out,
        "prescreen_ms": prescreen_ms,
        "calibrated": model.calibrated,
    }
