"""Independent local model and floor/shape evidence."""

import hashlib

from localio import MB, cv, np, regular
from target import center

SHA = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
NAMES = {0: "person", 24: "backpack", 26: "handbag", 28: "suitcase", 56: "chair"}


def letterbox(img, size=640, swap=True):
    """Top-left letterbox with 114 padding. The defaults are the YOLOX-S path."""
    h, w = img.shape[:2]
    scale = size / max(h, w)
    x, y = int(w * scale), int(h * scale)
    padded = np.full((size, size, 3), 114, np.uint8)
    padded[:y, :x] = cv.resize(img, (x, y))
    return cv.dnn.blobFromImage(padded, swapRB=swap), (x / w, y / h)


def anchors(size=640):
    grid = []
    for stride in (8, 16, 32):
        cells = size // stride
        grid.extend((x, y, stride) for y in range(cells) for x in range(cells))
    return np.array(grid, np.float32)


GRID = anchors()


def boxes(
    pred,
    scales,
    shape,
    grid=GRID,
    num_classes=80,
    threshold=0.30,
    nms_score=0.2999,
    names=NAMES,
    agnostic=False,
    multi_label=False,
):
    """Decode raw YOLOX rows (decode outside the graph) for any input size.

    The defaults reproduce the pinned YOLOX-S path exactly. When
    `multi_label=True`, each class score `obj * cls_k` is evaluated
    independently above `threshold` with per-class NMS so co-located classes
    cannot suppress each other via `argmax`.
    """
    if pred.shape != (1, len(grid), 5 + num_classes) or not np.isfinite(pred).all():
        raise ValueError("model output")
    rows = pred[0]
    if multi_label:
        matrix = rows[:, 4:5] * rows[:, 5:]
        ids, classes = np.nonzero(matrix >= threshold)
        if not ids.size:
            return []
        cand_scores = matrix[ids, classes]
        cand_classes = classes
    else:
        classes = rows[:, 5:].argmax(1)
        scores = rows[:, 4] * rows[:, 5:].max(1)
        ids = np.flatnonzero(scores >= threshold)
        if not ids.size:
            return []
        cand_scores = scores[ids]
        cand_classes = classes[ids]
    stride = grid[ids, 2:]
    xy = (rows[ids, :2] + grid[ids, :2]) * stride / scales
    wh = np.exp(rows[ids, 2:4].astype(float)) * stride / scales
    if not np.isfinite(wh).all():
        raise ValueError("invalid box")
    H, W = shape[:2]
    corners = np.clip(np.column_stack([xy - wh / 2, xy + wh / 2]), 0, [W, H, W, H])
    bounds = np.column_stack(
        [np.floor(corners[:, :2]), np.ceil(corners[:, 2:])]
    ).astype(int)
    rects = bounds.copy()
    rects[:, 2:] -= rects[:, :2]
    valid = np.flatnonzero(np.all(rects[:, 2:] > 0, axis=1))
    if not valid.size:
        return []
    if agnostic:
        keep = cv.dnn.NMSBoxes(
            rects[valid].tolist(), cand_scores[valid].tolist(), nms_score, 0.5
        )
    else:
        keep = cv.dnn.NMSBoxesBatched(
            rects[valid].tolist(),
            cand_scores[valid].tolist(),
            cand_classes[valid].tolist(),
            nms_score,
            0.5,
        )
    out = []
    for i in valid[np.asarray(keep, dtype=int).ravel()]:
        cls = int(cand_classes[i])
        out.append(
            {
                "kind": names.get(cls, f"coco_{cls}"),
                "score": float(cand_scores[i]),
                "box": bounds[i].tolist(),
            }
        )
    return out


def _valid_pin(pin):
    return (
        isinstance(pin, str)
        and len(pin) == 64
        and pin == pin.lower()
        and all(c in "0123456789abcdef" for c in pin)
    )


class Detector:
    def __init__(self, path, pin=SHA, size=640, swap=True, threshold=0.30):
        self.problem = "missing_model"
        self.size = int(size)
        self.swap = bool(swap)
        self.threshold = float(threshold)
        self.grid = (
            GRID
            if self.size == 640
            else anchors(self.size)
            if self.size % 32 == 0 and 64 <= self.size <= 1024
            else None
        )
        if path:
            try:
                if (
                    self.grid is None
                    or not _valid_pin(pin)
                    or not 0 < self.threshold <= 1
                ):
                    raise ValueError("settings")
                with regular(path, 40 * MB) as f:
                    data = f.read(40 * MB)
                if hashlib.sha256(data).hexdigest() != pin:
                    raise ValueError("checksum")
                self.net = cv.dnn.readNetFromONNX(np.frombuffer(data, np.uint8))
                self.net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
                self.net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)
                self.problem = None
            except (OSError, cv.error, ValueError):
                self.problem = "invalid_model"

    def infer(self, img):
        if not self.problem:
            try:
                if self.size == 640 and self.swap and self.threshold == 0.30:
                    blob, scales = letterbox(img)
                    self.net.setInput(blob)
                    return boxes(self.net.forward(), scales, img.shape), None
                blob, scales = letterbox(img, size=self.size, swap=self.swap)
                self.net.setInput(blob)
                return (
                    boxes(
                        self.net.forward(),
                        scales,
                        img.shape,
                        grid=self.grid,
                        threshold=self.threshold,
                        nms_score=max(0.0, self.threshold - 1e-4),
                        names=NAMES,
                    ),
                    None,
                )
            except (cv.error, ValueError, OverflowError):
                self.problem = "failed_model"
        return [], self.problem


class FastHazardDetector:
    """Optional pinned 416px NanoDet-Plus hazard wrapper matching Detector.infer."""

    def __init__(self, path, pin, threshold=0.30):
        self.problem = "missing_model"
        self.size = 416
        self.threshold = float(threshold)
        if path:
            try:
                if not _valid_pin(pin) or not 0 < self.threshold <= 1:
                    raise ValueError("settings")
                with regular(path, 40 * MB) as f:
                    data = f.read(40 * MB)
                if hashlib.sha256(data).hexdigest() != pin:
                    raise ValueError("checksum")
                self.net = cv.dnn.readNetFromONNX(np.frombuffer(data, np.uint8))
                self.net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
                self.net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)
                self.problem = None
            except (OSError, cv.error, ValueError):
                self.problem = "invalid_model"

    def infer(self, img):
        if not self.problem:
            try:
                import zero_shot

                blob, scales = zero_shot.nanodet_letterbox(img, size=self.size)
                self.net.setInput(blob)
                outputs = self.net.forward(self.net.getUnconnectedOutLayersNames())
                rows = zero_shot.nanodet_decode(
                    outputs, scales, img.shape, self.threshold, size=self.size
                )
                out = []
                for kind, score, box in rows:
                    cls = int(kind[5:]) if kind.startswith("coco_") else -1
                    out.append(
                        {
                            "kind": NAMES.get(cls, kind),
                            "score": float(score),
                            "box": list(box),
                        }
                    )
                return out, None
            except (cv.error, ValueError, OverflowError):
                self.problem = "failed_model"
        return [], self.problem


def fast_detector(path, pin=None, model="yolox_nano", threshold=0.30):
    """Build a pinned fast hazard detector (416px YOLOX-Nano, NanoDet, or YOLOX-S)."""
    if model == "yolox_s":
        return Detector(path, pin=pin or SHA, size=640, swap=True, threshold=threshold)
    if model == "yolox_nano":
        return Detector(path, pin=pin, size=416, swap=False, threshold=threshold)
    if model == "nanodet":
        import detector_weights

        pin = pin or detector_weights.REGISTRY["nanodet_plus_m_1.5x_416.onnx"].sha256
        return FastHazardDetector(path, pin=pin, threshold=threshold)
    raise ValueError("unknown hazard model")


def overlaps(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def regions(shape, box):
    h, w = shape[:2]
    if not box:
        return [[w // 3, h // 2, 2 * w // 3, h]]
    x, y = center(box)
    m = max(12, w // 20)
    return [
        [
            max(0, box[0] - m),
            max(0, box[1] - m),
            min(w, box[2] + m),
            min(h, box[3] + m),
        ],
        [max(0, min(w // 2, x) - 2 * m), y, min(w, max(w // 2, x) + 2 * m), h],
    ]


def geometry(img, areas):
    # Use a bottom-centre patch for the putative floor. Check support
    # throughout the entire corridor, including the target itself.
    h, w = img.shape[:2]
    base = img[-h // 12 :, w * 2 // 5 : w * 3 // 5]
    color = np.median(base, axis=(0, 1))
    reasons = set()
    if (
        color.mean() < 55
        or color.mean() > 225
        or np.ptp(color) > 60
        or not 0.5 <= np.max(base.std(axis=(0, 1))) <= 12
    ):
        reasons.add("uncertain_floor")
    found = []
    for x, y, r, b in areas:
        patch = img[y:b, x:r]
        diff = np.max(np.abs(patch.astype(np.int16) - color.astype(np.int16)), axis=2)
        gray = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
        if (diff <= 15).mean() < 0.92 or gray.std() < 0.5:
            reasons.add("insufficient_floor")
        if np.any(gray >= 244) or np.mean(diff > 25) > 0.14:
            reasons.add("suspect_surface")
        mask = ((diff > 18) | (cv.Canny(gray, 24, 60) > 0)).astype("uint8")
        _, _, stats, _ = cv.connectedComponentsWithStats(mask)
        for left, top, a, d, n in stats[1:].tolist():
            if max(a, d) < max(15, w // 40) and n < max(75, w * h // 1800):
                continue
            kind = (
                "boundary"
                if d > 2 * a
                else "line"
                if a > 3 * d or n < 0.25 * a * d
                else "solid"
            )
            reasons.add(kind)
            if len(found) < 64:
                found.append(
                    {
                        "kind": kind,
                        "box": [x + left, y + top, x + left + a, y + top + d],
                    }
                )
    return found, sorted(reasons)


def review(img, box, detections, problem):
    areas = regions(img.shape, box)
    shapes, reasons = geometry(img, areas)
    conflict = any(overlaps(o["box"], a) for a in areas for o in detections)
    if conflict:
        reasons.append("object")
    if problem:
        reasons.append(problem)
    return {
        "areas": areas,
        "model": detections,
        "model_problem": problem,
        "model_conflict": conflict,
        "geometry": shapes,
        "geometry_conflict": any(k not in ("object", problem) for k in reasons),
        "reasons": reasons,
    }


def _fit_floor_plane(img, box=None):
    """Robust 2D linear BGR plane fit across the lower floor reference band."""
    h, w = img.shape[:2]
    y0 = h // 2
    x0, x1 = w // 6, max(w // 6 + 1, w - w // 6)
    step = max(1, min(h, w) // 90)
    ys = np.arange(y0, h, step)
    xs = np.arange(x0, x1, step)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    mask = np.ones(gy.shape, dtype=bool)
    if box is not None:
        l, t, r, b = box
        mask &= ~((gx >= l - 2) & (gx < r + 2) & (gy >= t - 2) & (gy < b + 2))
    if int(mask.sum()) < 16:
        y0 = max(0, h - max(4, h // 12))
        ys = np.arange(y0, h, max(1, step // 2))
        xs = np.arange(0, w, max(1, step))
        gy, gx = np.meshgrid(ys, xs, indexing="ij")
        mask = np.ones(gy.shape, dtype=bool)
    px = gx[mask].astype(np.float64)
    py = gy[mask].astype(np.float64)
    pixels = img[gy[mask], gx[mask]].astype(np.float64)
    xn = (px - w / 2.0) / max(w, 1)
    yn = (py - h / 2.0) / max(h, 1)
    design = np.column_stack([np.ones_like(xn), xn, yn])
    keep = np.ones(len(pixels), dtype=bool)
    coeff = np.zeros((3, 3), dtype=np.float64)
    res = np.zeros(len(pixels), dtype=np.float64)
    for _ in range(3):
        coeff, _, _, _ = np.linalg.lstsq(design[keep], pixels[keep], rcond=None)
        pred = coeff[0] + design[:, 1:2] * coeff[1] + design[:, 2:3] * coeff[2]
        res = np.max(np.abs(pixels - pred), axis=1)
        med = float(np.median(res))
        cutoff = max(18.0, 2.5 * med)
        nxt = res <= cutoff
        min_keep = max(12, len(res) // 3)
        if int(nxt.sum()) < min_keep:
            order = np.argsort(res)
            nxt = np.zeros(len(res), dtype=bool)
            nxt[order[:min_keep]] = True
        keep = nxt
    inliers = pixels[keep]
    mean_color = inliers.mean(axis=0)
    inlier_pred = (
        coeff[0] + design[keep, 1:2] * coeff[1] + design[keep, 2:3] * coeff[2]
    )
    inlier_std = float(np.max(np.std(inliers - inlier_pred, axis=0)))
    inlier_frac = float((res <= 28.0).mean())
    ref_gray = cv.cvtColor(img[y0:h, x0:x1], cv.COLOR_BGR2GRAY)
    raw_std = float(ref_gray.std()) if ref_gray.size else 0.0
    valid = (
        35.0 <= float(mean_color.mean()) <= 235.0
        and float(np.ptp(mean_color)) <= 105.0
        and raw_std >= 0.5
        and inlier_std <= 22.0
        and inlier_frac >= 0.72
    )
    return coeff.astype(np.float32), {
        "valid": valid,
        "brightness": float(mean_color.mean()),
        "channel_span": float(np.ptp(mean_color)),
        "inlier_std": inlier_std,
        "inlier_fraction": inlier_frac,
        "raw_std": raw_std,
    }


def _geometry_v2_patch(img, box, bounds, coeff, plane_info):
    """Evaluate one area against the fitted 2D floor plane, masking `box` interior."""
    h, w = img.shape[:2]
    x, y, r, b = bounds
    patch = img[y:b, x:r]
    px = (np.arange(x, r, dtype=np.float32) - w / 2.0) / max(w, 1)
    py = (np.arange(y, b, dtype=np.float32) - h / 2.0) / max(h, 1)
    plane_patch = (
        coeff[0][None, None, :]
        + py[:, None, None] * coeff[2][None, None, :]
        + px[None, :, None] * coeff[1][None, None, :]
    )
    diff = np.max(np.abs(patch.astype(np.float32) - plane_patch), axis=2)
    gray = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
    plane_gray = (
        0.114 * plane_patch[..., 0]
        + 0.587 * plane_patch[..., 1]
        + 0.299 * plane_patch[..., 2]
    )
    luma_res = gray.astype(np.float32) - plane_gray

    target_mask = np.zeros(patch.shape[:2], dtype=bool)
    if box is not None:
        bx0 = max(0, int(box[0]) - x)
        by0 = max(0, int(box[1]) - y)
        bx1 = min(r - x, int(box[2]) - x)
        by1 = min(b - y, int(box[3]) - y)
        if bx0 < bx1 and by0 < by1:
            target_mask[by0:by1, bx0:bx1] = True
    check_mask = ~target_mask

    reasons = set()
    if not plane_info["valid"]:
        reasons.add("uncertain_floor")

    # Specular liquid glare is checked everywhere, including inside the target box.
    highlights = int(np.count_nonzero(gray >= 244))
    if highlights:
        reasons.add("suspect_surface")

    inlier_std = plane_info["inlier_std"]
    tol = max(28.0, min(42.0, 2.5 * inlier_std + 18.0))
    outlier_tol = max(40.0, tol + 12.0)
    residual_thresh = max(32.0, min(48.0, 3.0 * inlier_std + 16.0))
    edge_diff_floor = max(26.0, min(40.0, 2.2 * inlier_std + 14.0))

    valid_diff = diff[check_mask]
    valid_gray = gray[check_mask]
    if valid_diff.size < 16:
        agreement = 0.0
        texture = 0.0
        outliers = 1.0
        reasons.add("insufficient_floor")
    else:
        agreement = float((valid_diff <= tol).mean())
        texture = float(valid_gray.std())
        outliers = float((valid_diff > outlier_tol).mean())
        if agreement < 0.85 or texture < 0.5:
            reasons.add("insufficient_floor")
        if outliers > 0.14:
            reasons.add("suspect_surface")

    norm_gray = np.clip(128.0 + luma_res, 0, 255).astype(np.uint8)
    edge_lo = max(60, min(110, int(4.5 * inlier_std + 45)))
    edge_hi = min(220, int(edge_lo * 2.2))
    edges = cv.Canny(norm_gray, edge_lo, edge_hi)
    obs_mask = (diff > residual_thresh) | ((edges > 0) & (diff > edge_diff_floor))
    obs_mask[target_mask] = False

    found = []
    _, _, stats, _ = cv.connectedComponentsWithStats(
        obs_mask.astype(np.uint8), connectivity=8
    )
    large_side = max(15, w // 40)
    large_area = max(75, w * h // 1800)
    for left, top, a, d, n in stats[1:].tolist():
        if max(a, d) >= large_side or n >= large_area:
            kind = (
                "boundary"
                if d > 2 * a
                else "line"
                if a > 3 * d or n < 0.25 * a * d
                else "solid"
            )
        elif n >= 20 or (max(a, d) >= 9 and n >= 12):
            kind = "small"
        else:
            continue
        reasons.add(kind)
        if len(found) < 64:
            found.append(
                {
                    "kind": kind,
                    "box": [x + left, y + top, x + left + a, y + top + d],
                }
            )
    return {
        "bounds": bounds,
        "shapes": found,
        "reasons": sorted(reasons),
        "highlights": highlights,
        "agreement": agreement,
        "tolerance": tol,
        "texture": texture,
        "outlier_fraction": outliers,
        "edge_pixels": int(np.count_nonzero(edges & check_mask)),
    }


def geometry_v2(img, box, areas=None, detections=(), problem=None):
    """Target-masked, 2D-plane-normalized floor geometry check.

    Fits a smooth 2D linear BGR plane over the lower floor reference band to
    absorb perspective lighting gradients and wood-plank tone variation, masks
    the interior of `box` so dry target debris does not self-veto, and checks
    the outer margin ring around `box`, the approach corridor, model boxes, and
    specular highlights (including inside `box`).
    """
    if areas is None:
        areas = regions(img.shape, box)
    coeff, plane_info = _fit_floor_plane(img, box)
    reasons = set()
    found = []
    total_highlights = 0
    region_rows = []
    for bounds in areas:
        part = _geometry_v2_patch(img, box, bounds, coeff, plane_info)
        region_rows.append(part)
        reasons.update(part["reasons"])
        total_highlights += part["highlights"]
        for shape in part["shapes"]:
            if len(found) < 64:
                found.append(shape)
    model_conflict = any(overlaps(o["box"], a) for a in areas for o in detections)
    if model_conflict:
        reasons.add("object")
    if problem:
        reasons.add(problem)
    if box is None:
        reasons.add("no_match")
    ordered = sorted(reasons)
    supported = not bool(reasons & {"uncertain_floor", "insufficient_floor"})
    conflict = bool(
        reasons & {"suspect_surface", "boundary", "line", "solid", "small", "object"}
    )
    return {
        "areas": areas,
        "shapes": found,
        "regions": region_rows,
        "reasons": ordered,
        "supported": supported,
        "conflict": conflict,
        "eligible": not reasons,
        "highlights": total_highlights,
        "model": list(detections),
        "model_problem": problem,
        "model_conflict": model_conflict,
        "plane": plane_info,
    }


def review_v2(img, box, detections, problem):
    """Drop-in v2 review using target-masked, plane-normalized geometry_v2."""
    areas = regions(img.shape, box)
    res = geometry_v2(img, box, areas, detections=detections, problem=problem)
    return {
        "areas": areas,
        "model": res["model"],
        "model_problem": problem,
        "model_conflict": res["model_conflict"],
        "geometry": res["shapes"],
        "geometry_conflict": any(
            k not in ("object", "no_match", problem) for k in res["reasons"]
        ),
        "reasons": res["reasons"],
        "eligible": res["eligible"],
    }
