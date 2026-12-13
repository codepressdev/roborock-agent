"""Optional stricter veto and a separate generated-only support experiment."""

from floor_evidence import CONFLICT, MODEL_ERRORS, SUPPORT
from hazards import geometry_v2, overlaps, regions as hazard_regions
from localio import cv, np
from review_labels import box as check_box
from review_packet import require


def specks(gray, target):
    """Only discount tiny dark components in a cluster for background fitting."""
    result = np.zeros(gray.shape, bool)
    if target:
        dark = cv.subtract(cv.medianBlur(gray, 9), gray)
        _, ids, stats, _ = cv.connectedComponentsWithStats((dark > 25).astype(np.uint8))
        x, y, w, h, n = stats.T
        l, t, r, b = target
        compact = (
            (x >= l)
            & (y >= t)
            & (x + w <= r)
            & (y + h <= b)
            & (w <= 4)
            & (h <= 4)
            & (n >= 2)
            & (n <= 10)
        )
        compact[0] = False
        if compact.sum() >= 6:
            result = compact[ids]
    return result


def tiles(patch, excluded):
    # Include left and right columns in every row. Reject the entire area if
    # even one cell lacks enough well-behaved background for a local median.
    h, w = patch.shape[:2]
    nx, ny = max(3, (w + 31) // 32), max(2, (h + 31) // 32)
    if w < nx * 8 or h < ny * 8:
        return "uncovered_tile"
    colors = np.empty((ny, nx, 3))
    for i in range(ny):
        for j in range(nx):
            cell = np.s_[
                i * h // ny : (i + 1) * h // ny, j * w // nx : (j + 1) * w // nx
            ]
            visible = ~excluded[cell]
            if visible.mean() < 0.75:
                return "uncovered_tile"
            pixels = patch[cell][visible].astype(float)
            color = np.median(pixels, axis=0)
            agree = np.abs(pixels - color).max(axis=1) <= 15
            if agree.mean() < 0.92:
                return "tile_disagreement"
            spread = pixels[agree].std(axis=0).max()
            if not (
                55 <= color.mean() <= 225
                and np.ptp(color) <= 60
                and 0.5 <= spread <= 12
            ):
                return "unreliable_tile"
            colors[i, j] = color
    if np.ptp(colors, axis=(0, 1)).max() > 16 or any(
        np.abs(np.diff(colors, axis=axis)).max() > 8 for axis in (0, 1)
    ):
        return "patch_disagreement"
    return None


def small_objects(gray, bounds):
    """Additional veto for compact obstructions below the old size threshold."""
    x, y, r, b = bounds
    patch = gray[y:b, x:r]
    dark = cv.subtract(cv.medianBlur(patch, 15), patch)
    _, _, stats, _ = cv.connectedComponentsWithStats((dark > 30).astype(np.uint8))
    return [
        {"box": [x + l, y + t, x + l + w, y + t + h], "kind": "small"}
        for l, t, w, h, n in stats[1:].tolist()
        if n >= 20 or max(w, h) >= 9
    ][:64]


def summarize(baseline, rows):
    reasons = set().union(*(row["reasons"] for row in rows))
    if baseline["target"] is None:
        reasons.add("no_match")
    return dict(
        baseline,
        regions=rows,
        reasons=sorted(reasons),
        eligible=not reasons,
        conflict=any(row["conflict"] for row in rows),
        supported=all(row["supported"] for row in rows),
    )


def with_small_objects(img, baseline):
    """Add vetoes to assess() on this image without changing support."""
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    rows = []
    for row in baseline["regions"]:
        extra = small_objects(gray, row["bounds"])
        if extra:
            row = dict(
                row,
                eligible=False,
                conflict=True,
                reasons=sorted(set(row["reasons"]) | {"small"}),
                shapes=row["shapes"] + extra,
            )
        rows.append(row)
    return summarize(baseline, rows)


def experimental(img, baseline):
    """Generated cases only. Replace global support while retaining all hazards."""
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    excluded = specks(gray, baseline["target"])
    rows = []
    for row in with_small_objects(img, baseline)["regions"]:
        x, y, r, b = row["bounds"]
        failure = tiles(img[y:b, x:r], excluded[y:b, x:r])
        reasons = set(row["reasons"]) - SUPPORT
        if failure:
            reasons.add(failure)
        rows.append(
            dict(
                row,
                supported=not failure,
                reasons=sorted(reasons),
                eligible=not reasons,
            )
        )
    return summarize(baseline, rows)


def assess_v2(sample, img, target, detections, problem):
    """Drop-in v2 floor assessment using target-masked, plane-normalized geometry_v2."""
    require(img.shape == (sample["height"], sample["width"], 3))
    require(problem is None or problem in MODEL_ERRORS)
    if target is not None:
        check_box(target, sample)
    for obj in detections:
        check_box(obj["box"], sample)
    areas = hazard_regions(img.shape, target)
    names = ("area", "corridor") if target else ("fallback",)
    v2 = geometry_v2(img, target, areas, detections=detections, problem=problem)
    v2_conflict = CONFLICT | {"small"}
    rows = []
    for name, part in zip(names, v2["regions"], strict=True):
        bounds = part["bounds"]
        reasons = set(part["reasons"])
        objects = [d for d in detections if overlaps(d["box"], bounds)]
        if objects:
            reasons.add("object")
        if problem:
            reasons.add(problem)
        ordered = sorted(reasons)
        rows.append(
            {
                "name": name,
                "bounds": bounds,
                "plane": v2["plane"],
                "agreement": part["agreement"],
                "tolerance": part["tolerance"],
                "texture": part["texture"],
                "highlights": part["highlights"],
                "outlier_fraction": part["outlier_fraction"],
                "edge_pixels": part["edge_pixels"],
                "shapes": part["shapes"],
                "detections": objects,
                "model_problem": problem,
                "supported": not bool(reasons & SUPPORT),
                "conflict": bool(reasons & v2_conflict),
                "reasons": ordered,
                "eligible": not reasons,
            }
        )
    all_reasons = set().union(*(row["reasons"] for row in rows))
    if target is None:
        all_reasons.add("no_match")
    return {
        "sample": sample,
        "target": target,
        "regions": rows,
        "model_problem": problem,
        "supported": all(row["supported"] for row in rows),
        "conflict": any(row["conflict"] for row in rows),
        "reasons": sorted(all_reasons),
        "eligible": not all_reasons,
    }
