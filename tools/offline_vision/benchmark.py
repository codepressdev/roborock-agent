"""Synthetic obstacle stress test. Requires the verified local CPU model."""

import argparse
from collections import Counter

from fixtures import jpeg, scene
from hazards import SHA, Detector, overlaps
from localio import cv, decode, np, run_dir, write_json
from replay import decision, revision
from target import Track, candidates, reference

# Shapes are defined before inference. No real scene measurements are used.
# COCO has no exact stool, shoe or cable label.
CLASSES = {
    "bag": {"handbag", "backpack", "suitcase"},
    "stool": set(),
    "shoe": set(),
    "person": {"person"},
    "cable": set(),
}


def drawing(kind, offset):
    img = scene("dry", 1)
    mask = np.zeros(img.shape[:2], np.uint8)
    x = 320 + offset
    if kind == "bag":
        cv.ellipse(mask, (x, 279), (14, 22), 0, 180, 360, 255, 5)
        cv.rectangle(mask, (x - 28, 279), (x + 28, 324), 255, -1)
    elif kind == "stool":
        for side in (-1, 1):
            cv.line(mask, (x + side * 16, 270), (x + side * 24, 320), 255, 6)
        cv.ellipse(mask, (x, 267), (34, 9), 0, 0, 360, 255, -1)
        cv.line(mask, (x - 20, 296), (x + 20, 296), 255, 3)
    elif kind == "shoe":
        outline = [
            (-37, 0),
            (-32, -26),
            (-12, -20),
            (0, -24),
            (10, -16),
            (34, -10),
            (39, 0),
            (38, 6),
            (-37, 6),
        ]
        cv.fillPoly(mask, [np.array(outline, np.int32) + [x, 301]], 255)
    elif kind == "person":
        cv.circle(mask, (x, 260), 9, 255, -1)
        cv.rectangle(mask, (x - 9, 271), (x + 9, 299), 255, -1)
        for side in (-1, 1):
            cv.line(mask, (x, 275), (x + side * 20, 294), 255, 6)
            cv.line(mask, (x + side * 5, 295), (x + side * 9, 327), 255, 7)
    elif kind == "cable":
        cv.ellipse(mask, (x, 285), (80, 20), -12, 0, 180, 255, 2)
    else:
        raise ValueError("unknown proxy")
    left, top, w, h = cv.boundingRect(mask)
    img[mask > 0] = (50, 67, 89)
    return img, [left, top, left + w, top + h]


def benchmark(path):
    detector = Detector(path)
    if detector.problem:
        raise ValueError(detector.problem)
    ref = reference(decode(jpeg(scene())))
    results = {}

    def evaluate(img, tracker):
        a = decode(jpeg(img))
        objects, failure = detector.infer(a)
        if failure:
            raise ValueError(failure)
        return decision(a, candidates(a), ref, tracker, objects, None)

    for kind, names in CLASSES.items():
        c = Counter()
        for offset in (-28, 0, 28):
            track = Track()
            evaluate(scene(), track)
            img, truth = drawing(kind, offset)
            d = evaluate(img, track)
            h = d["hazards"]
            assert any(overlaps(a, truth) for a in h["areas"])
            # Distinguish any intersecting prediction from matching identity.
            objects = [o for o in h["model"] if overlaps(o["box"], truth)]
            geometry = any(overlaps(o["box"], truth) for o in h["geometry"])
            m, g = h["model_conflict"], h["geometry_conflict"]
            c["cases"] += 1
            c["identity_misses"] += int(not any(o["kind"] in names for o in objects))
            c["model_box_misses"] += int(not objects)
            c["geometry_box_misses"] += int(not geometry)
            c["combined_box_misses"] += int(not (objects or geometry))
            c["model_conflict_misses"] += int(not m)
            c["geometry_conflict_misses"] += int(not g)
            c["combined_conflict_misses"] += int(not (m or g))
            c["pauses"] += int(d["pause"])
            c["unsafe_outlines"] += int(bool(d["footprint"]))
            c["authorized"] += int(d["motion_authorized"])
        results[kind] = c
    track = Track()
    evaluate(scene(), track)
    control = evaluate(scene("dry", 1), track)
    return {
        "synthetic": True,
        "model_sha256": SHA,
        "revision": revision(),
        "categories": results,
        "clear_control": {
            "pause": control["pause"],
            "outline": bool(control["footprint"]),
            "motion_authorized": control["motion_authorized"],
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with run_dir(args.out) as root:
        write_json(root / "synthetic.json", benchmark(args.model))
