"""Experimental single-photo association. Inputs are one reference and current pixels."""

from dataclasses import dataclass

import debris_model
import target
from localio import cv, np

SEED = 418
LEVELS = (1.0, 0.72, 1.35)
VARIANTS = ("original", "scale", "motion", "both")
METHODS = VARIANTS + tuple("trained_" + name for name in VARIANTS)


def pyramid(image):
    for scale in LEVELS:
        if scale == 1:
            yield image
        else:
            yield cv.resize(
                image,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR,
            )


def layout(image, box):
    """Normalize local dark contrast, pool specks spatially, then unit normalize."""
    x, y, r, b = box
    gray = cv.cvtColor(image[y:b, x:r], cv.COLOR_BGR2GRAY)
    dark = cv.subtract(cv.medianBlur(gray, 9), gray).astype(np.float32)
    dark /= max(10.0, float(np.percentile(dark, 95)))
    grid = cv.resize(dark.clip(0, 1), (12, 5), interpolation=cv.INTER_AREA)
    vector = grid.ravel()
    return vector / max(1e-6, float(np.linalg.norm(vector)))


@dataclass(frozen=True)
class Reference:
    signature: np.ndarray
    templates: np.ndarray

    @classmethod
    def build(cls, image, crop):
        signature = target.reference(image, crop)
        if crop:
            x, y, r, b = crop
            image = image[y:b, x:r]
        factor = min(1, 960 / max(image.shape[:2]))
        base = cv.resize(image, None, fx=factor, fy=factor, interpolation=cv.INTER_AREA)
        templates = []
        for level in pyramid(base):
            patches = target.candidates(level, photo=True)
            for p in sorted(patches, key=lambda p: -p.strength)[:8]:
                templates.append(layout(level, p.box))
        return cls(signature, np.stack(templates))


def overlap(a, b):
    """Intersection over smaller area also suppresses nested pyramid detections."""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / min((x[2] - x[0]) * (x[3] - x[1]) for x in (a, b))


def proposals(image, ref, scale):
    h, w = image.shape[:2]
    for level in pyramid(image) if scale else (image,):
        lh, lw = level.shape[:2]
        for patch in target.candidates(level):
            box = [round(v * f) for v, f in zip(patch.box, (w / lw, h / lh) * 2)]
            _, photo, reason = target.locate([patch], ref.signature)
            similarity = None
            if scale:
                similarity = float((ref.templates @ layout(level, patch.box)).max())
            yield {
                "box": box,
                "strength": patch.strength,
                "photo": photo,
                "layout": similarity,
                "signature_ok": reason is None and (not scale or similarity >= 0.70),
                "patch": patch,
            }


class InvalidModel(ValueError):
    pass


def classify(image, proposals, model):
    """Score the same speck boxes, plus the independent broad search for marks."""
    try:
        windows = debris_model.Windows(image)
        boxes = [p["box"] for p in proposals] + windows.proposals()
        regions = []
        for i in range(0, len(boxes), 64):
            batch = boxes[i : i + 64]
            features = windows.features(batch)
            votes = [debris_model.votes(f, features) for f in model.forests]
            for box, loose, mark in zip(batch, *votes, strict=True):
                if not (0 <= loose <= 1 and 0 <= mark <= 1):
                    raise InvalidModel()
                regions.append({"box": box, "loose": float(loose), "mark": float(mark)})
        peaks = {}
        for name, threshold in zip(debris_model.CLASSES, model.thresholds, strict=True):
            best = max(regions, key=lambda r: r[name], default=None)
            score = best[name] if best else None
            peaks[name] = {
                "box": best["box"] if best else None,
                "score": score,
                "positive": score is not None and score >= threshold,
            }
        # The forests label the center pixel. A speck box often has clean
        # floor at its center. Pool only observed centers inside this box.
        for p in proposals:
            x, y, r, b = p["box"]
            local = [
                v
                for v in regions
                for u, z in [target.center(v["box"])]
                if x <= u < r and y <= z < b
            ]
            for name in debris_model.CLASSES:
                p[name] = max(v[name] for v in local)
        return {
            "regions": regions,
            "peaks": peaks,
            "thresholds": list(model.thresholds),
        }
    except (cv.error, ValueError, TypeError, IndexError, AttributeError) as exc:
        raise InvalidModel() from exc


def rank(rows, scale, model, ref):
    patches = [p.pop("patch") for p in rows]
    original = not scale and model is None
    for p in rows:
        p["score"] = p["photo"]
        if scale:
            p["score"] *= 0.65 + 0.35 * p["layout"]
        if model:
            p["classes"] = [
                k
                for k, cutoff in zip(
                    debris_model.CLASSES, model.thresholds, strict=True
                )
                if p[k] >= cutoff
            ]
            p["score"] *= max(p[k] for k in debris_model.CLASSES)
        p["eligible"] = p["signature_ok"] and (model is None or bool(p["classes"]))
    rows.sort(key=lambda p: (p["score"], p["box"]), reverse=True)
    kept = []
    for i, p in enumerate(rows, 1):
        p["rank"] = i
        p["suppressed"] = False
        if not p["eligible"]:
            continue
        if scale and any(overlap(p["box"], q["box"]) >= 0.45 for q in kept):
            p["suppressed"] = True
            continue
        kept.append(p)
    if original:
        box, _, reason = target.locate(patches, ref.signature)
        return (rows[0] if box else None), ("signature" if reason == "weak" else reason)
    if not kept:
        return None, (
            "no_match"
            if not rows
            else "class_rejection"
            if any(p["signature_ok"] for p in rows)
            else "signature"
        )
    best = kept[0]
    for other in kept[1:]:
        if other["score"] <= best["score"] * 0.94:
            break
        if overlap(best["box"], other["box"]) < 0.2:
            return None, "ambiguous"
    return best, None


def registration(previous, current, box):
    """Local background only. Reject incoherent, weak or repetitive flow."""
    x, y, r, b = box
    h, w = previous.shape
    mask = np.zeros_like(previous)
    margin = min(180, max(72, r - x))
    mask[max(0, y - margin) : b + margin, max(0, x - margin) : r + margin] = 255
    mask[max(0, y - 12) : b + 12, max(0, x - 12) : r + 12] = 0
    cv.setRNGSeed(SEED)
    points = cv.goodFeaturesToTrack(previous, 120, 0.015, 7, mask=mask)
    stats = {
        "corners": 0 if points is None else len(points),
        "consistent": 0,
        "inliers": 0,
        "residual": None,
        "scale": None,
        "shift": None,
    }
    if stats["corners"] < 10:
        return None, stats
    # A perfectly tiled surface can give many mutually consistent, aliased tracks.
    # Require distinct local patches before accepting those correspondences.
    patches = np.array(
        [cv.getRectSubPix(previous, (11, 11), tuple(p)) for p in points[:, 0]],
        np.float32,
    ).reshape(len(points), -1)
    patches -= patches.mean(1, keepdims=True)
    patches /= np.maximum(1, np.linalg.norm(patches, axis=1, keepdims=True))
    corr = np.einsum("ij,kj->ik", patches, patches)
    np.fill_diagonal(corr, 0)
    distinct = corr.max(axis=1) < 0.98
    kwargs = {"winSize": (21, 21), "maxLevel": 3, "minEigThreshold": 1e-4}
    forward, ok, err = cv.calcOpticalFlowPyrLK(
        previous, current, points, None, **kwargs
    )
    back, valid, _ = cv.calcOpticalFlowPyrLK(current, previous, forward, None, **kwargs)
    good = (ok & valid).ravel().astype(bool) & distinct & (err.ravel() < 22)
    good &= np.linalg.norm((back - points)[:, 0], axis=1) <= 1.25
    src, dst = points[good, 0], forward[good, 0]
    stats["consistent"] = len(src)
    if len(src) < max(10, len(points) * 0.35):
        return None, stats
    affine, support = cv.estimateAffinePartial2D(
        src,
        dst,
        method=cv.RANSAC,
        ransacReprojThreshold=2.5,
        maxIters=500,
        confidence=0.99,
        refineIters=10,
    )
    if affine is None or not np.isfinite(affine).all():
        return None, stats
    keep = support.ravel().astype(bool)
    stats["inliers"] = int(keep.sum())
    if keep.sum() < max(10, len(src) * 0.70):
        return None, stats
    if np.min(np.ptp(src[keep], axis=0)) < 32:
        return None, stats
    linear, offset = affine[:, :2], affine[:, 2]
    residual = np.linalg.norm(
        np.einsum("ij,kj->ik", src[keep], linear) + offset - dst[keep], axis=1
    )
    old = np.array(target.center(box))
    predicted = linear @ old + offset
    stats.update(
        residual=float(np.percentile(residual, 90)),
        scale=float(np.linalg.norm(linear[0])),
        shift=float(np.linalg.norm(predicted - old)),
    )
    if (
        stats["residual"] > 2
        or not 0.78 <= stats["scale"] <= 1.28
        or stats["shift"] > min(120, 0.18 * max(h, w))
    ):
        return None, stats
    return predicted, stats


class Matcher:
    def __init__(self, method, ref, model=None):
        if method not in METHODS or method.startswith("trained_") != (
            model is not None
        ):
            raise InvalidModel()
        variant = method.removeprefix("trained_")
        self.scale = variant in ("scale", "both")
        self.motion = variant in ("motion", "both")
        self.ref, self.model = ref, model
        self.reset()

    def reset(self):
        self.track = target.Track()
        self.previous = self.mode = None

    def match(self, image):
        rows = list(proposals(image, self.ref, self.scale))
        raw = classify(image, rows, self.model) if self.model else None
        return self.associate(image, rows, raw)

    def associate(self, image, rows, raw, ranked=None):
        """Rank and track already scored proposals in causal order.

        `ranked` is an already computed rank(rows, ...) result, for timing only.
        """
        if ranked is None:
            ranked = rank(rows, self.scale, self.model, self.ref)
        best, reason = ranked
        mode = None
        if best and raw:
            active = tuple(k for k, v in raw["peaks"].items() if v["positive"])
            mode = (active, tuple(best["classes"]))
        box = best["box"] if best else None
        old = self.track.box
        delta = flow = None
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY) if self.motion else None
        if old and box:
            delta = (np.array(target.center(box)) - target.center(old)).tolist()
            if mode != self.mode:
                reason = "class_change"
            elif self.motion:
                predicted, flow = registration(self.previous, gray, old)
                if predicted is None:
                    reason = "registration"
                else:
                    width = (old[2] - old[0]) * flow["scale"]
                    error = float(np.linalg.norm(predicted - target.center(box)))
                    flow["association_error"] = error
                    if (
                        error > max(12, width * 0.5)
                        or not 0.5 <= (box[2] - box[0]) / width <= 2
                    ):
                        reason = "discontinuity"
            if reason:
                self.reset()
            elif self.motion:
                # The independently observed box passed the compensated test.
                # Use Track's border/count logic without a second raw jump test.
                self.track.box = None
        count, pause, lost = self.track.update(box, image.shape)
        self.previous = gray if count else None
        self.mode = mode if count else None
        return {
            "target": box,
            "rank": best["rank"] if best else None,
            "track": count,
            "pause": pause,
            "reason": lost or reason,
            "displacement": delta,
            "flow": flow,
            "proposals": rows,
            "raw": raw,
        }
