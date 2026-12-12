"""Explain the unchanged photo review on a single image. No scoring inputs."""

import hazards
from localio import cv, np
from review_labels import box as check_box
from review_packet import BINDING, require

SUPPORT = {"uncertain_floor", "insufficient_floor"}
MODEL_ERRORS = {"missing_model", "invalid_model", "failed_model"}
CONFLICT = {"suspect_surface", "boundary", "line", "solid", "object"}


def key(sample):
    return tuple(sample[k] for k in BINDING)


def base_patch(img):
    h, w = img.shape[:2]
    base = img[-h // 12 :, w * 2 // 5 : w * 3 // 5]
    color = np.median(base, axis=(0, 1))
    spread = float(base.std(axis=(0, 1)).max())
    brightness = float(color.mean())
    span = float(np.ptp(color))
    valid = 55 <= brightness <= 225 and span <= 60 and 0.5 <= spread <= 12
    return color.astype(np.int16), {
        "valid": valid,
        "brightness": brightness,
        "channel_span": span,
        "spread": spread,
    }


def diagnose(img, name, bounds, color, base, detections, problem):
    """Instrument support and surface checks. Use the original component classifier."""
    x, y, r, b = bounds
    patch = img[y:b, x:r]
    diff = np.abs(patch.astype(np.int16) - color).max(axis=2)
    gray = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
    agreement = float((diff <= 15).mean())
    texture = float(gray.std())
    highlights = int((gray >= 244).sum())
    outliers = float((diff > 25).mean())
    edges = cv.Canny(gray, 24, 60)
    mask = ((diff > 18) | (edges > 0)).astype(np.uint8)
    components = cv.connectedComponents(mask)[0] - 1

    shapes, original = hazards.geometry(img, [bounds])
    # Shape boxes are capped at 64 in the control. Preserve uncapped vetoes.
    reasons = set(original) & {"boundary", "line", "solid"}
    if not base["valid"]:
        reasons.add("uncertain_floor")
    if agreement < 0.92 or texture < 0.5:
        reasons.add("insufficient_floor")
    if highlights or outliers > 0.14:
        reasons.add("suspect_surface")
    require(sorted(reasons) == original)
    objects = [d for d in detections if hazards.overlaps(d["box"], bounds)]
    if objects:
        reasons.add("object")
    if problem:
        reasons.add(problem)
    return {
        "name": name,
        "bounds": bounds,
        "base": base,
        "agreement_15": agreement,
        "required": 0.92,
        "texture": texture,
        "highlights": highlights,
        "outlier_fraction": outliers,
        "edge_pixels": int(np.count_nonzero(edges)),
        "components": components,
        "shapes": shapes,
        "detections": objects,
        "model_problem": problem,
        "supported": not bool(reasons & SUPPORT),
        "conflict": bool(reasons & CONFLICT),
        "reasons": sorted(reasons),
        "eligible": not reasons,
    }


def assess(sample, img, target, detections, problem, saved=None):
    """Return per-region evidence for an exact sample, never an outline."""
    require(img.shape == (sample["height"], sample["width"], 3))
    require(problem is None or problem in MODEL_ERRORS)
    if target is not None:
        check_box(target, sample)
    for obj in detections:
        check_box(obj["box"], sample)
    control = hazards.review(img, target, detections, problem)
    if saved is not None:
        require(control == saved)
    color, base = base_patch(img)
    names = ("area", "corridor") if target else ("fallback",)
    regions = [
        diagnose(img, name, bounds, color, base, detections, problem)
        for name, bounds in zip(names, control["areas"], strict=True)
    ]
    reasons = set().union(*(row["reasons"] for row in regions))
    geometry = reasons - MODEL_ERRORS - {"object"}
    ordered = sorted(geometry)
    if "object" in reasons:
        ordered.append("object")
    if problem:
        ordered.append(problem)
    require(ordered == control["reasons"])
    require(bool(geometry) == control["geometry_conflict"])
    require(("object" in reasons) == control["model_conflict"])
    require([o for row in regions for o in row["shapes"]][:64] == control["geometry"])
    if target is None:
        reasons.add("no_match")
    return {
        "sample": sample,
        "target": target,
        "regions": regions,
        "model_problem": problem,
        "supported": all(row["supported"] for row in regions),
        "conflict": any(row["conflict"] for row in regions),
        "reasons": sorted(reasons),
        "eligible": not reasons,
    }
