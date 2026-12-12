"""Pixel-only candidate scoring for offline review. Scores never imply clearance."""

import json
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

from localio import MB, cv, local, np, regular
from target import center

CLASSES = ("loose", "mark")
SCALES = ((1, 1), (7, 5), (23, 13), (49, 25))
CHANNELS = (
    "dark",
    "bright",
    "warm",
    "red",
    "broad",
    "grain",
    "edge",
    "small",
    "compact",
    "strong",
    "aspect",
    "specks",
    "tone",
    "soft_chroma",
    "soft_dark",
)
SCHEMA = [f"{name}_{w}x{h}" for name in CHANNELS for w, h in SCALES]
LIMIT = 38
TREES = 64


class Score(NamedTuple):
    box: tuple
    loose: float
    mark: float


def components(dark, threshold):
    _, ids, stats, _ = cv.connectedComponentsWithStats(
        (dark > threshold).astype(np.uint8)
    )
    w, h, area = stats[:, 2:].T
    keep = (area >= 2) & (area <= 60) & (w <= 12) & (h <= 10)
    keep[0] = False
    small = keep[ids].astype(np.float32)
    return (
        small,
        (area / (w * h).clip(1))[ids].astype(np.float32) * small,
        (w / h.clip(1))[ids].astype(np.float32) * small,
    )


class Windows:
    def __init__(self, image):
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("BGR uint8 required")
        self.h, self.w = image.shape[:2]
        if min(self.h, self.w) < 48 or self.w * self.h > 2073600:
            raise ValueError("frame size")
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        local_bg = cv.medianBlur(gray, 9)
        dark = cv.subtract(local_bg, gray)
        small, compact, aspect = components(dark, 17)
        strong, _, _ = components(dark, 38)
        b, g, r = cv.split(image.astype(np.float32))
        smoothed = cv.blur(gray.astype(np.float32), (5, 5))
        broad = cv.blur(smoothed, (59, 33)) - smoothed
        warm = (r - b) - cv.blur(r - b, (65, 45))
        red = (r - g) - cv.blur(r - g, (65, 45))
        edge = cv.magnitude(cv.Sobel(smoothed, -1, 1, 0), cv.Sobel(smoothed, -1, 0, 1))
        grain = cv.absdiff(gray, cv.blur(gray, (5, 5)))
        # Recover low-frequency color under scattered dark particles. The
        # closing fills narrow specks without requiring them for a proposal.
        base = cv.morphologyEx(gray, cv.MORPH_CLOSE, np.ones((7, 7), np.uint8)).astype(
            np.float32
        )
        tone = cv.blur(base, (73, 41)) - gray
        soft_dark = cv.blur(base, (73, 41)) - cv.blur(base, (7, 5))
        soft_chroma = cv.blur(warm, (11, 7))
        self.channels = (
            dark,
            cv.subtract(gray, local_bg),
            warm,
            red,
            broad,
            grain,
            edge,
            small,
            compact,
            strong,
            aspect,
            small * dark,
            tone,
            soft_chroma,
            soft_dark,
        )

    def proposals(self):
        dark, _, warm, _, broad, grain, edge, small, *_ = self.channels
        # Anchor speck windows on actual local minima. Broad responses include
        # soft marks with no small connected components at all.
        density = cv.blur(small, (35, 19))
        speck = (density + 0.03) * dark * small
        diffuse = broad.clip(0, 45) + cv.blur(warm, (5, 5)).clip(0, 40) * 1.5
        texture = cv.blur(grain.astype(np.float32) + edge * 0.2, (25, 13))
        tone, chroma, shade = self.channels[-3:]
        color = (warm + chroma).clip(0, 56) * (tone > 4) * (dark < 12)
        soft = (shade.clip(0, 45) + chroma.clip(0, 32)) * (tone > 7) * (dark < 10)
        # Keep several broad windows away from speck clusters, which can
        # otherwise occupy every chroma peak when a mark is beside them.
        isolated = (color + soft) * (density < 0.008)
        boxes = []
        for response, cap, size in (
            (speck, 7, (13, 9)),
            (diffuse, 7, (19, 11)),
            (texture, 4, (33, 19)),
            (color, 7, (9, 7)),
            (soft, 5, (15, 9)),
            (isolated, 8, (23, 13)),
        ):
            peaks = cv.dilate(response, np.ones(size[::-1], np.uint8))
            ys, xs = np.where((response == peaks) & (response > 1))
            keep = ys >= self.h * 0.32
            ys, xs = ys[keep], xs[keep]
            for i in np.argsort(-response[ys, xs], kind="stable")[:cap]:
                x, y = int(xs[i]), int(ys[i])
                # Keep the center fixed at clipped borders.
                u, v = min(24, x, self.w - x - 1), min(12, y, self.h - y - 1)
                box = (x - u, y - v, x + u + 1, y + v + 1)
                if box not in boxes:
                    boxes.append(box)
        return boxes[:LIMIT]

    def features(self, boxes):
        if not boxes:
            return np.empty((0, len(SCHEMA)), np.float32)
        if len(boxes) > 64 or any(
            not (0 <= x < r <= self.w and 0 <= y < b <= self.h) for x, y, r, b in boxes
        ):
            raise ValueError("invalid windows")
        x, y = np.asarray([center(b) for b in boxes]).T
        bounds = []
        for w, h in SCALES:
            l, t = np.maximum(x - w // 2, 0), np.maximum(y - h // 2, 0)
            r, b = (
                np.minimum(x + w // 2 + 1, self.w),
                np.minimum(y + h // 2 + 1, self.h),
            )
            bounds.append((l, t, r, b, (r - l) * (b - t)))
        cols = []
        for channel in self.channels:
            integral = cv.integral(channel, sdepth=cv.CV_64F)
            for l, t, r, b, area in bounds:
                cols.append(
                    (integral[b, r] - integral[t, r] - integral[b, l] + integral[t, l])
                    / area
                )
        return np.ascontiguousarray(np.array(cols, np.float32).T)


def votes(forest, features):
    if not len(features):
        return np.empty(0)
    counts = forest.getVotes(features, 0)
    if not np.array_equal(counts[0], [0, 1]) or not np.all(
        counts[1:].sum(axis=1) == TREES
    ):
        raise ValueError("invalid votes")
    return counts[1:, 1] / TREES


class Model:
    def __init__(self, forests, thresholds):
        self.forests = forests
        self.thresholds = tuple(thresholds)

    def score(self, bgr, boxes=None):
        windows = Windows(bgr)
        boxes = windows.proposals() if boxes is None else list(boxes)
        features = windows.features(boxes)
        return [
            Score(tuple(box), float(a), float(b))
            for box, a, b in zip(boxes, *(votes(f, features) for f in self.forests))
        ]


def suggest(peaks, thresholds, *, surface="unknown", veto=""):
    """Only for offline comparison with independently supplied review evidence."""
    if veto or surface != "hard":
        return "hold", veto or surface or "unknown"
    if len(peaks) != 2 or not all(0 <= p <= 1 for p in peaks):
        return "hold", "unknown"
    a, b = [p >= t for p, t in zip(peaks, thresholds, strict=True)]
    if a and b:
        return "hold", "mixture"
    # Treat even weak evidence of the other class as a possible mixture.
    if any(3 / TREES <= p < max(0.875, t) for p, t in zip(peaks, thresholds)):
        return "hold", "confidence"
    if a or b:
        return ("vacuum" if a else "mop"), ""
    return "none", ""


def digest(data):
    return sha256(data).hexdigest()


def verified(path, expected, limit):
    with regular(path, limit) as f:
        data = f.read(limit + 1)
    if len(data) > limit or digest(data) != expected:
        raise ValueError("digest mismatch")
    return data


def versions():
    return {"opencv": cv.__version__, "numpy": np.__version__}


def load(run, expected_sha256):
    """Caller pins the run manifest digest printed by training, never the weights alone."""
    cv.ocl.setUseOpenCL(False)
    cv.setNumThreads(1)
    root = local(run)
    if (
        root.is_symlink()
        or (root / "INCOMPLETE").exists()
        or (root / "INCOMPLETE").is_symlink()
        or (root / "COMPLETE").is_symlink()
        or not (root / "COMPLETE").is_file()
    ):
        raise ValueError("incomplete run")
    info = json.loads(verified(root / "run.json", expected_sha256, MB))
    if (
        info["schema"] != SCHEMA
        or info["versions"] != versions()
        or info["classes"] != list(CLASSES)
        or info["scorer"] != digest(Path(__file__).read_bytes())
        or len(info["thresholds"]) != 2
        or not all(0 < t <= 1 for t in info["thresholds"])
    ):
        raise ValueError("incompatible model")
    for name in ("split", "fingerprints"):
        verified(root / (name + ".json"), info[name], 8 * MB)
    forests = []
    for name in CLASSES:
        data = verified(root / (name + ".json"), info["weights"][name], 96 * MB)
        fs = cv.FileStorage(
            data.decode("utf8"), cv.FILE_STORAGE_MEMORY | cv.FILE_STORAGE_READ
        )
        forest = cv.ml.RTrees_create()
        forest.read(fs.getFirstTopLevelNode())
        fs.release()
        if (
            not forest.isTrained()
            or not forest.isClassifier()
            or forest.getVarCount() != len(SCHEMA)
        ):
            raise ValueError("invalid classifier")
        votes(forest, np.zeros((1, len(SCHEMA)), np.float32))
        forests.append(forest)
    return Model(forests, info["thresholds"])
