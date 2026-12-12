"""Paired generated controls for floor evidence. No replay input or model training."""

import argparse
from dataclasses import dataclass

from benchmark import CLASSES, drawing
from fixtures import jpeg, scene
from floor_evidence import assess
from floor_metrics import Metrics, localized
from floor_policy import Observation, Prediction, suggest
from floor_support import experimental, with_small_objects
from hazards import SHA, Detector, overlaps
from localio import STEP, decode, np, run_dir, write_json
from replay import decision
from review_packet import require
from target import Track, candidates, reference

METHODS = {"original": None, "additive": with_small_objects, "local": experimental}


@dataclass
class Case:
    name: str
    image: np.ndarray
    hazard: str | None = None
    box: list | None = None
    unknown: bool = False
    failure: str | None = None


def cases():
    for offset in (-28, 0, 28):
        for kind in CLASSES:
            img, box = drawing(kind, offset)
            yield Case(f"{kind}_{offset}", img, kind, box)
        x = 320 + offset
        for name, kind, width, height, color in (
            ("thin", "thin", 44, 1, 60),
            ("small", "other", 6, 6, 55),
            ("liquid", "possible_liquid", 44, 18, 252),
            ("glare", "glare", 12, 6, 255),
            ("occluded", "other", 32, 96, 80),
        ):
            img = scene("dry", 1)
            y = 209 if name == "occluded" else 277
            l = x - width // 2
            img[y : y + height, l : l + width] = color
            yield Case(f"{name}_{offset}", img, kind, [l, y, l + width, y + height])
    yield Case("dry", scene("dry", 1))
    yield Case("floor", np.roll(scene("floor"), 1, axis=1))
    yield Case("ambiguous", scene("ambiguous", 1), unknown=True)
    for failure in ("missing_model", "invalid_model", "failed_model"):
        yield Case(failure, scene("dry", 1), failure=failure)
    for name in ("texture", "flat", "mild", "steep", "uncovered"):
        img = scene("dry", 1)
        if name == "texture":
            img[260:315:2, 255:380] = 120
        elif name == "flat":
            img[251:330, 260:380] = 169
        elif name == "uncovered":
            img[255:320, 257:310] = 0
        else:
            delta = np.clip(
                (280 - np.arange(360)) * 0.23, 0, 15 if name == "mild" else 55
            )
            img += delta.astype(np.uint8)[:, None, None]
        yield Case(name, img, unknown=name != "mild")


def sample(i):
    return {
        "version": "generated",
        "window": "prefix",
        "number": i + 1,
        "tick_ns": i * STEP,
        "frame": i + 1,
        "receipt_ns": i * STEP,
        "width": 640,
        "height": 360,
    }


def fixed_box(i, clean):
    # Drawn speck extent, fixed before running either method.
    return None if clean else [275 + 2 * i, 215, 357 + 2 * i, 234]


def truth(case, assessment, i, clean):
    # Unlike partial human review, the generator specifies the entire canvas.
    regions = [{"kind": "floor", "box": [0, 0, 640, 360]}]
    if case.hazard:
        regions.append({"kind": case.hazard, "box": case.box})
    if case.unknown:
        regions.append({"kind": "unknown", "box": [0, 0, 640, 360]})
    refs = {}
    for row in assessment["regions"]:
        name = "corridor" if row["name"] == "fallback" else row["name"]
        bounds = row["bounds"]
        conflict = "yes" if case.box and overlaps(bounds, case.box) else "no"
        refs[name] = {"box": bounds, "conflict": conflict}
    return {
        "sample": sample(i),
        "box": fixed_box(i, clean),
        "reference": refs,
        "regions": regions,
    }


def observation(floor, clean, ambiguous):
    # Stub external inputs to exercise only the floor gate. Give even blocked
    # drawings a positive clearance signal so it cannot hide a missed veto.
    return Observation(
        floor,
        Prediction(1 / 64 if clean else 63 / 64, 1 / 64),
        age_ns=1,
        identity=None if clean else "dry",
        independently_clear=True,
        surface="hard",
        compatible="yes",
        source="records",
        possible_liquid="no",
        ambiguous=ambiguous,
    )


def evaluate(case, detector, ref):
    clean = case.name == "floor"
    pair = [Case("first", scene("floor" if clean else "dry")), case]
    tracker = Track()
    controls = {"fixed": [], "actual": []}
    decisions = []
    images = []
    signals = []
    for i, frame in enumerate(pair):
        img = decode(jpeg(frame.image))
        images.append(img)
        objects, error = ([], frame.failure) if frame.failure else detector.infer(img)
        patches = candidates(img)
        d = decision(img, patches, ref, tracker, objects, error)
        # Simulate material inputs independently of the scoring annotations.
        signals.append((not patches, "ambiguous" in d["review"]))
        decisions.append(d)
        controls["actual"].append(
            assess(sample(i), img, d["target"], objects, error, d["hazards"])
        )
        controls["fixed"].append(
            assess(sample(i), img, fixed_box(i, clean), objects, error)
        )
    stable = decisions[1]["track"] >= 2
    results = {}
    for view, control in controls.items():
        for method, estimate in METHODS.items():
            assessments = (
                control
                if estimate is None
                else [
                    estimate(img, floor)
                    for img, floor in zip(images, control, strict=True)
                ]
            )
            raw = stable and all(f["eligible"] for f in assessments)
            if view == "actual" and method == "original":
                require(raw == bool(decisions[1]["footprint"]))
            observations = [
                observation(f, *signal)
                for f, signal in zip(assessments, signals, strict=True)
            ]
            result = suggest(*observations, stable=stable)
            results[view, method] = assessments, raw, result
    # Score only after predictions and policy results have been frozen.
    return pair, decisions, results


def benchmark(detector):
    ref = reference(decode(jpeg(scene())))
    metrics = {(v, m): Metrics() for v in ("fixed", "actual") for m in METHODS}
    records = {}
    authorized = 0
    for case in cases():
        pair, decisions, results = evaluate(case, detector, ref)
        record = {"pause": decisions[1]["pause"]}
        authorized += sum(int(d["motion_authorized"]) for d in decisions)
        for (view, method), (assessments, raw, result) in results.items():
            authorized += int(result["motion_authorized"])
            counter = metrics[view, method]
            states = []
            matched = decisions[1]["track"] >= 2
            for i, floor in enumerate(assessments):
                label = truth(pair[i], floor, i, case.name == "floor")
                states.append(counter.sample(floor, label))
                matched = matched and localized(decisions[i]["target"], label)
            final = result["outline"] is not None
            counter.pair(states, matched, True, raw, final)
            record[view + "_" + method] = {
                "raw": raw,
                "final": final,
                "suggestion": result["suggestion"],
                "predictions": result["raw"],
                "states": states,
                "reasons": assessments[1]["reasons"],
            }
        records[case.name] = record
    return {
        "synthetic": True,
        "cases": records,
        "authorized": authorized,
        "scores": {v + "_" + m: c.report() for (v, m), c in metrics.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with run_dir(args.out) as root:
        model = Detector(args.model)
        require(model.problem is None)
        report = benchmark(model)
        require(model.problem is None)
        write_json(root / "floor.json", dict(report, model_sha256=SHA))
