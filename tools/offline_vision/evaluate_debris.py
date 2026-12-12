"""Single sealed synthetic evaluation, after fitting and freezing both models."""

import argparse
import json
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import fixtures
import target
from debris_model import Score, digest, suggest, verified
from generate_scenes import BANKS, UNCERTAIN, fingerprint, render
from localio import MB, np, run_dir, write_json
from train_debris import (
    ROOT,
    SETTINGS,
    SOURCES,
    cpu,
    metrics,
    peaks,
    plans,
    rss,
    targets,
    verify,
)

HARD = ("knots", "seam", "chips", "shadow", "obstacle")
MODES = ("none", "vacuum", "mop", "hold")


def matcher(patches, reference, scene):
    """Preserve #15's no-match and ambiguity vetoes. Sweep weak scores only for curves."""
    box, score, reason = target.locate(patches, reference)
    ranked = [Score(p.box, target.locate([p], reference)[1], 0.0) for p in patches]
    ranked.sort(key=lambda s: (s.loose, s.box), reverse=True)
    if reason in ("no_match", "ambiguous"):
        score = -1.0
    _, hit, proposal = peaks(ranked, scene)[0]
    if box is not None and ranked[0].box != box:
        raise ValueError("ranking mismatch")
    return [(score, hit, proposal)], reason


def summarize(records, col, threshold):
    summary = metrics(records, col, threshold)

    def errors(t):
        return Counter(
            k
            for k, y, res, _ in records
            if y[col] != UNCERTAIN and res[col][0] >= t and not res[col][1]
        )

    summary["false_by_kind"] = errors(threshold)
    summary["curve"] = []
    summary["at_80"] = None
    for t in sorted(
        {res[col][0] for _, _, res, _ in records if res[col][0] >= 0}, reverse=True
    ):
        m = metrics(records, col, t)
        fp = errors(t)
        point = {
            "score": t,
            "precision": m["precision"],
            "recall": m["recall"],
            "hard_fp": sum(fp[k] for k in HARD),
        }
        summary["curve"].append(point)
        if (
            m["recall"] is not None
            and m["recall"] >= SETTINGS["comparison_recall"]
            and summary["at_80"] is None
        ):
            summary["at_80"] = {**point, "by_kind": {k: fp[k] for k in HARD}}
    return summary


def review(scene, res, thresholds, report):
    labels = scene.labels()
    scores = [s[0] for s in res]
    flags = [s >= t for s, t in zip(scores, thresholds)]
    raw = int(flags[0]) + 2 * int(flags[1])
    if UNCERTAIN not in labels:
        report["raw"][labels[0] + 2 * labels[1]][raw] += 1
    else:
        report["uncertain_raw"][raw] += 1
    expected = (
        3
        if scene.veto or scene.surface != "hard" or UNCERTAIN in labels
        else labels[0] + 2 * labels[1]
    )
    mode, reason = suggest(scores, thresholds, surface=scene.surface, veto=scene.veto)
    if labels == (1, 1) or UNCERTAIN in labels:
        control = "mixed" if labels == (1, 1) else "uncertain"
        report["control_outcomes"][control][mode] += 1
    report["review"][expected][MODES.index(mode)] += 1
    if reason:
        report["holds"][reason] += 1
    if scene.conflict.any():
        report["conflict"][str(labels), raw] += 1
    if labels == (1, 1):
        report["mixed_localized"] += int(
            all(flag and r[1] for flag, r in zip(flags, res))
        )
    return mode


def evaluate(model, rows, seen):
    reference = target.reference(fixtures.scene())
    report = {
        "review": [[0] * 4 for _ in MODES],
        "raw": [[0] * 4 for _ in MODES],
        "uncertain_raw": [0] * 4,
        "holds": Counter(),
        "mixed_localized": 0,
        "conflict": Counter(),
        "labels": Counter(),
        "by_family": defaultdict(Counter),
        "by_control": defaultdict(Counter),
        "no_patches": Counter(),
        "control_outcomes": defaultdict(Counter),
        "crop_confusion": {"matcher": Counter(), "loose": Counter()},
        "baseline_abstentions": Counter(),
        "patches": Counter(),
        "scenes": len(rows),
    }
    full, common, baseline = [], [], []
    costs = defaultdict(list)
    for p in rows:
        scene = render(p)
        fingerprint(scene.image, p.split, seen)
        labels = scene.labels()
        report["labels"][str(labels)] += 1
        report["by_family"][p.texture][str(labels)] += 1
        report["by_family"][p.asset][str(labels)] += 1
        tick = time.perf_counter()
        scored = model.score(scene.image)
        costs["forests"].append(time.perf_counter() - tick)
        res = peaks(scored, scene)
        full.append((p.kind, labels, res, len(scored)))
        mode = review(scene, res, model.thresholds, report)
        report["by_control"][p.kind][mode] += 1
        report["no_patches"]["full"] += int(not scored)
        tick = time.perf_counter()
        patches = target.candidates(scene.image)
        target.locate(patches, reference)
        costs["matcher"].append(time.perf_counter() - tick)
        report["no_patches"]["common"] += int(not patches)
        result, reason = matcher(patches, reference, scene)
        if reason:
            report["baseline_abstentions"][reason] += 1
        baseline.append((p.kind, labels, result, len(patches)))
        boxes = [patch.box for patch in patches]
        shared = model.score(scene.image, boxes)
        # Also compare individual common proposals without scene ranking.
        for patch, row, y in zip(
            patches, shared, targets(scene, boxes)[:, 0], strict=True
        ):
            for name, alert in (
                ("matcher", target.locate([patch], reference)[0] is not None),
                ("loose", row.loose >= model.thresholds[0]),
            ):
                outcome = (
                    "uncertain"
                    if y == UNCERTAIN
                    else ("tn", "fp", "fn", "tp")[2 * int(y) + int(alert)]
                )
                report["crop_confusion"][name][outcome] += 1
        common.append((p.kind, labels, peaks(shared, scene), len(shared)))
        report["patches"]["common"] += len(shared)
        report["patches"]["full"] += len(scored)
    report["conflict"] = {str(k): v for k, v in report["conflict"].items()}
    report["ms"] = {
        name: (np.percentile(times, [50, 95]) * 1000).tolist()
        for name, times in costs.items()
    }
    loose, mark = model.thresholds
    report["matcher"] = summarize(baseline, 0, 0.60)
    report["common"] = summarize(common, 0, loose)
    report["loose"] = summarize(full, 0, loose)
    report["mark"] = summarize(full, 1, mark)
    report["peak_mib"] = rss()
    return report


def sealed(run, key):
    cpu()
    model = verify(run, key)
    info = json.loads(verified(run / "run.json", key, MB))
    groups = plans(False)
    if (
        info["pilot"]
        or info["settings"] != SETTINGS
        or any(
            digest((ROOT / name).read_bytes()) != info["sources"][name]
            for name in SOURCES
        )
    ):
        raise ValueError("training version mismatch")
    split = json.loads(verified(run / "split.json", info["split"], 8 * MB))
    if split != {k: [asdict(p) for p in rows] for k, rows in groups.items()}:
        raise ValueError("split mismatch")
    seen = json.loads(verified(run / "fingerprints.json", info["fingerprints"], 8 * MB))
    # A second fit in this vault cannot reopen the same test families.
    # Even an interrupted evaluation consumes them.
    families = digest(json.dumps(BANKS["test"][1:]).encode())
    with run_dir(run.with_name("test-" + families)) as out:
        for name in ("evaluate_debris.py", "fixtures.py", "simulate.py"):
            (out / name).write_bytes((ROOT / name).read_bytes())
        start = time.monotonic()
        report = evaluate(model, groups["test"], seen)
        report["seconds"] = time.monotonic() - start
        report["run"] = key
        write_json(out / "aggregate.json", report)
        print("Sealed scenes", report["scenes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("sha256")
    args = parser.parse_args()
    sealed(args.run, args.sha256)
