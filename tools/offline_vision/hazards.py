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
):
    """Decode raw YOLOX rows (decode outside the graph) for any input size.

    The defaults reproduce the pinned YOLOX-S path exactly.
    """
    if pred.shape != (1, len(grid), 5 + num_classes) or not np.isfinite(pred).all():
        raise ValueError("model output")
    rows = pred[0]
    classes = rows[:, 5:].argmax(1)
    scores = rows[:, 4] * rows[:, 5:].max(1)
    ids = np.flatnonzero(scores >= threshold)
    if not ids.size:
        return []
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
            rects[valid].tolist(), scores[ids[valid]].tolist(), nms_score, 0.5
        )
    else:
        keep = cv.dnn.NMSBoxesBatched(
            rects[valid].tolist(),
            scores[ids[valid]].tolist(),
            classes[ids[valid]].tolist(),
            nms_score,
            0.5,
        )
    out = []
    for i in valid[np.asarray(keep, dtype=int).ravel()]:
        j = ids[i]
        cls = int(classes[j])
        out.append(
            {
                "kind": names.get(cls, f"coco_{cls}"),
                "score": float(scores[j]),
                "box": bounds[i].tolist(),
            }
        )
    return out


class Detector:
    def __init__(self, path):
        self.problem = "missing_model"
        if path:
            try:
                with regular(path, 40 * MB) as f:
                    data = f.read(40 * MB)
                if hashlib.sha256(data).hexdigest() != SHA:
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
                blob, scales = letterbox(img)
                self.net.setInput(blob)
                return boxes(self.net.forward(), scales, img.shape), None
            except (cv.error, ValueError, OverflowError):
                self.problem = "failed_model"
        return [], self.problem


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
