"""Build a pinned sampling plan from locally reviewed fictional PNGs."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from debris_model import CLASSES, digest
from family_pack import (
    TARGETS,
    directory,
    environment,
    inspect_pack,
    pixels,
    read,
    save,
    save_manifest,
)
from generate_scenes import H, W, blank
from localio import cv, np, run_dir
from train_debris import cpu

VERSION = "family-plan-1"
SIZES = (500, 2000)
SEED = 2117
PHASES = ("far", "approach", "partial", "loss", "return")


@dataclass
class View:
    image: np.ndarray
    visible: tuple
    unknown: tuple
    surface: str
    hazard: bool
    occluded: bool = False

    def labels(self):
        return tuple(
            1 if m.any() else -1 if u.any() else 0
            for m, u in zip(self.visible, self.unknown)
        )

    def decision(self):
        if (
            self.hazard
            or self.occluded
            or self.surface != "supported"
            or any(u.any() for u in self.unknown)
        ):
            return "hold"
        return "none" if self.labels() == (0, 0) else "hold"

    def checksum(self):
        return digest(
            b"".join(m.tobytes() for m in (self.image, *self.visible, *self.unknown))
        )


def project(image, masks, matrix, surface, hazard, block=None):
    frame = cv.warpPerspective(image, matrix, (W, H), borderMode=cv.BORDER_REPLICATE)
    loose, mark, ul, um, support = [
        cv.warpPerspective(m, matrix, (W, H), flags=cv.INTER_NEAREST)
        for m in (*masks, np.ones_like(masks[0]))
    ]
    if block is None:
        block = blank()
    outside = (1 - support) | block
    loose &= ~(ul | outside)
    um |= ul & mark
    mark &= ~(um | outside | loose)
    for m, u, minimum in ((loose, ul, 5), (mark, um, 22)):
        u |= outside
        if 0 < cv.countNonZero(m) < minimum:
            u |= m
            m.fill(0)
    frame[block != 0] = (44, 48, 51)
    return View(frame, (loose, mark), (ul, um), surface, hazard, bool(block.any()))


def native(r, image, masks):
    if r["kind"] == "unknown" and not any(m.any() for m in masks[2:]):
        masks = [*masks[:2], np.ones_like(masks[0]), np.ones_like(masks[0])]
    return project(
        image,
        masks,
        np.eye(3),
        r.get("surface", "unknown"),
        r["kind"] == "hazard" or r.get("hazard", False),
    )


def camera(center, scale, angle, point, tilt):
    mat = np.vstack([cv.getRotationMatrix2D(center, angle, scale), [0.0, 0.0, 1.0]])
    mat[:2, 2] += np.subtract(point, center)
    mat[2] = [0, tilt, 1 - tilt * center[1]]
    return mat


def finish(image, rng, seed):
    y, x = np.ogrid[:H, :W]
    light = 1 + rng.uniform(-0.22, 0.16) * np.exp(
        -(((x + 0.35 * y - rng.uniform(0, W)) / 45) ** 2)
    )
    data = image * light[:, :, None] + rng.normal(0, rng.uniform(0.4, 3), (H, W, 1))
    frame = data.clip(0, 255).astype(np.uint8)
    if seed % 3 == 0:
        frame = cv.blur(frame, (3, 1))
    elif seed % 3 == 1:
        frame = cv.GaussianBlur(frame, (3, 3), 0.6)
    ok, encoded = cv.imencode(
        ".jpg", frame, [cv.IMWRITE_JPEG_QUALITY, int(rng.integers(62, 99))]
    )
    if not ok:
        raise ValueError("JPEG encoding")
    return cv.imdecode(encoded, cv.IMREAD_COLOR)


def trajectory(base, donor, recipe, rng):
    # Transfer only the selected class contrast relative to the surrounding
    # floor, feathering inside the box to avoid copying a rectangular floor tile.
    col = recipe["class"]
    # Choose a single connected region so separated clusters do not shrink
    # into a few pixels or lose their identity on return.
    _, labels, stats, _ = cv.connectedComponentsWithStats(donor.visible[col])
    mask = (labels == 1 + np.argmax(stats[1:, cv.CC_STAT_AREA])).astype(np.uint8)
    x, y, w, h = cv.boundingRect(mask)
    ring = cv.dilate(mask, np.ones((7, 7), np.uint8)) & ~(
        donor.visible[0] | donor.visible[1]
    )
    if not ring.any() or not w or not h:
        raise ValueError("missing donor boundary")
    origin = np.array(cv.mean(donor.image, mask=ring)[:3])
    alpha = cv.distanceTransform(mask, cv.DIST_L2, 3).clip(0, 2) / 2
    residual = (donor.image.astype(float) - origin) * alpha[:, :, None]
    offset = np.random.default_rng(
        recipe["seed"] - PHASES.index(recipe["phase"])
    ).integers(80, 176)
    scale_floor = ((32 if col == 0 else 120) / (w * h)) ** 0.5
    placement = camera(
        (x + w / 2, y + h / 2),
        min(max(1.0, scale_floor), 64 / w, 42 / h),
        0,
        (offset, 96),
        0,
    )
    phase = recipe["phase"]
    i = PHASES.index(phase)
    scale = (0.70, 1.05, 1.18, 1.24, 1.08)[i]
    mat = camera(
        (float(offset), 96.0),
        scale,
        (-2, 0, 1, 2, 18)[i],
        (float(offset), (71, 90, 103, 112, 91)[i]),
        rng.uniform(-0.0006, 0.0006),
    )
    floor = cv.warpPerspective(base.image, mat, (W, H), borderMode=cv.BORDER_REFLECT)
    layer = mat @ placement
    target = cv.warpPerspective(mask, layer, (W, H), flags=cv.INTER_NEAREST)
    if not target.any():
        raise ValueError("clipped donor")
    shade = cv.warpPerspective(residual, layer, (W, H))
    composite = (floor + shade).clip(0, 255).astype(np.uint8)
    delta = cv.absdiff(composite, floor).max(axis=2)
    if delta[target != 0].max() < 4 or delta[target == 0].max() > 105:
        raise ValueError("invisible or discontinuous composite")
    if not recipe["twin"]:
        floor = composite
    block = blank()
    if phase == "loss":
        x, y, w, h = cv.boundingRect(target)
        block[:, max(0, x - 3) : x + w + 3] = 1
    elif phase == "partial":
        xs = np.nonzero(target)[1]
        block[:, int(np.median(xs)) : int(xs.max()) + 2] = 1
    masks = [blank() for _ in range(4)]
    if not recipe["twin"]:
        masks[col] = target
    view = project(floor, masks, np.eye(3), base.surface, base.hazard, block)
    if not recipe["twin"] and phase != "loss" and not view.visible[col].any():
        raise ValueError("target too small")
    return view


class Renderer:
    def __init__(self, pack, rows):
        self.rows = {r["id"]: r for r in rows}
        self.get = lru_cache(64)(lambda name: pixels(pack, self.rows[name])[:2])

    def render(self, p):
        row = self.rows[p["source"]]
        if row["split"] != p["split"]:
            raise ValueError("wrong split")
        image, masks = self.get(row["id"])
        base = native(row, image, masks)
        if p["group"] in ("native", "edit"):
            return base
        seed = p["seed"]
        rng = np.random.default_rng(seed)
        if "donor" in p:
            r = self.rows[p["donor"]]
            if r["split"] != p["split"]:
                raise ValueError("cross-split donor")
            donor = native(r, *self.get(r["id"]))
            if (
                base.decision() != "none"
                or donor.hazard
                or any(u.any() for u in donor.unknown)
                or not donor.visible[p["class"]].any()
            ):
                raise ValueError("ineligible pair")
            view = trajectory(base, donor, p, rng)
        else:
            mat = camera(
                (128.0, 80.0),
                rng.uniform(0.77, 1.28),
                rng.uniform(-15, 15),
                rng.uniform((100, 65), (156, 98)),
                rng.uniform(-0.001, 0.001),
            )
            view = project(
                image, (*base.visible, *base.unknown), mat, base.surface, base.hazard
            )
        view.image = finish(view.image, rng, seed)
        return view


def track_views(pair, start):
    for i, phase in enumerate(PHASES):
        for twin in (False, True):
            if phase == "loss" and twin:
                continue
            yield {**pair, "phase": phase, "seed": start + i, "twin": twin}


def recipes(rows, split, renderer, amount, tracks):
    group = [r for r in rows if r["split"] == split]
    clean = []
    donors = [[], []]
    for r in group:
        p = dict(
            split=split, group="edit" if r.get("parents") else "native", source=r["id"]
        )
        yield p
        v = renderer.render(p)
        if v.decision() == "none":
            clean.append(r["id"])
        if not v.hazard and not any(u.any() for u in v.unknown):
            for i, m in enumerate(v.visible):
                if m.any():
                    donors[i].append(r["id"])
    if not group:
        return
    if not clean or not all(donors):
        raise ValueError("need supported controls and visible loose and mark donors")
    start = SEED + list(TARGETS).index(split) * 100000
    rng = np.random.default_rng(start)
    order = []
    while len(order) < amount:
        order.extend(rng.permutation(len(group)))
    # Complete tracks stay together at both nested boundaries. The occluded
    # loss is identical with and without the target so include it only once.
    next_single = 0
    for j in range(tracks):
        col = j % 2
        for attempt in range(len(donors[col])):
            pair = dict(
                split=split,
                group="augmented" if split == "train" else "diagnostic",
                track=j,
                source=clean[j % len(clean)],
                donor=donors[col][(j // 2 + attempt) % len(donors[col])],
                rejected_pairs=attempt,
            )
            frames = list(track_views({**pair, "class": col}, start + j * 10))
            try:
                for frame in frames:
                    if not frame["twin"]:
                        renderer.render(frame)
            except ValueError:
                continue
            yield from frames
            break
        else:
            raise ValueError("no eligible visible donor for track")
        while next_single < (j + 1) * amount // tracks:
            yield dict(
                split=split,
                source=group[order[next_single]]["id"],
                group="augmented",
                seed=start + 10000 + next_single,
            )
            next_single += 1


def build(pack, key, out, total=SIZES[-1], tracks=40):
    cpu()
    pack = directory(pack)
    env = environment()
    rows, summary = inspect_pack(pack, key)
    renderer = Renderer(pack, rows)
    plans = []
    frames = {}
    if any(not summary[s]["accepted"] for s in ("train", "tune")):
        raise ValueError("missing development originals")
    seen = set()
    examples = {}
    for split in TARGETS:
        counts = Counter()
        n = tracks if split == "train" else 5
        extra = total - 9 * n if split == "train" else 0
        if extra < 0:
            raise ValueError("track budget")
        for p in recipes(rows, split, renderer, extra, n):
            view = renderer.render(p)
            sha = digest(view.image.tobytes())
            if sha in seen:
                raise ValueError("duplicate frame")
            seen.add(sha)
            plans.append({**p, "checksum": view.checksum()})
            counts[p["group"]] += 1
            if p.get("phase") == "far" and not p["twin"]:
                counts["tracks"] += 1
                counts["rejected_pairs"] += p["rejected_pairs"]
            if "phase" in p and not p["twin"]:
                counts[p["phase"]] += 1
            for i, name in enumerate(CLASSES):
                area = cv.countNonZero(view.visible[i])
                size = "absent" if not area else "tiny" if area < 64 else "larger"
                counts[name + "_" + size] += 1
                counts[name + "_unknown"] += int(view.unknown[i].any())
            if (
                split == "train"
                and p["group"] in ("native", "augmented")
                and counts[p["group"]] == 1
            ):
                name = p["group"] + ".png"
                examples[name] = save(
                    out / name, cv.imencode(".png", view.image)[1].tobytes()
                )
        frames[split] = counts
    if environment() != env or inspect_pack(pack, key) != (rows, summary):
        raise ValueError("changed inputs")
    for split in TARGETS:
        summary[split]["frames"] = frames[split]
    info = dict(
        version=VERSION,
        environment=env,
        pack=str(pack),
        key=key,
        rows=rows,
        recipes=plans,
        summary=summary,
        examples=examples,
    )
    pin = save_manifest(out / "plan.json", info)
    return pin


def open_plan(plan, pin):
    cpu()
    root = directory(plan, True)
    info = json.loads(read(root / "plan.json", pin))
    if info["version"] != VERSION or info["environment"] != environment():
        raise ValueError("incompatible plan")
    for name in ("native.png", "augmented.png"):
        read(root / name, info["examples"][name])
    pack = directory(info["pack"])
    read(pack / "pack.json", info["key"])
    return info, Renderer(pack, info["rows"])


def stream(plan, pin, split, group):
    info, renderer = open_plan(plan, pin)
    if split not in TARGETS or group not in (
        "native",
        "edit",
        "augmented",
        "diagnostic",
    ):
        raise ValueError("unknown stream")
    for p in info["recipes"]:
        if (p["split"], p["group"]) == (split, group):
            view = renderer.render(p)
            if view.checksum() != p["checksum"]:
                raise ValueError("changed rendering")
            yield p, view
    open_plan(plan, pin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    directory(args.plan.parent)
    with run_dir(args.plan) as out:
        pin = build(args.pack, args.sha256, out)
    print(json.dumps(open_plan(out, pin)[0]["summary"]))
    print("Plan SHA-256", pin)
