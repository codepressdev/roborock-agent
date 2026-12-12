"""Train, tune and freeze two CPU forests. No test renders in this process."""

import argparse
import json
import platform
import resource
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from debris_model import (
    CLASSES,
    SCHEMA,
    TREES,
    Model,
    Windows,
    digest,
    load,
    verified,
    versions,
    votes,
)
from generate_scenes import KINDS, UNCERTAIN, H, W, fingerprint, manifest, render
from localio import MB, cv, np, run_dir, write_json
from target import center

ROOT = Path(__file__).parent
SOURCES = (
    "debris_model.py",
    "generate_scenes.py",
    "train_debris.py",
    "target.py",
    "localio.py",
)
SETTINGS = {
    "seed": 2117,
    "threads": 1,
    "trees": TREES,
    "depth": 15,
    "min_samples": 4,
    "train": 6000,
    "tune": 1000,
    "test": 1000,
    "comparison_recall": 0.8,
}


def cpu():
    cv.ocl.setUseOpenCL(False)
    cv.setNumThreads(1)


def rss():
    return round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2 if sys.platform == "darwin" else 1024),
        1,
    )


def counts(rows):
    return {
        field: dict(Counter(getattr(p, field) for p in rows))
        for field in ("kind", "texture", "asset", "pose", "obstacle")
    }


def plans(pilot):
    rows = manifest()
    train = [p for p in rows if p.split == "train"]
    tune = [p for p in rows if p.split == "tune"]
    test = [p for p in rows if p.split == "test"]
    if pilot:
        return {"train": train[:1000], "tune": tune[:250], "development": tune[250:500]}
    return {"train": train, "tune": tune, "test": test}


def truth_boxes(scene, rng):
    boxes = []
    for mask in scene.visible:
        y, x = np.nonzero(mask)
        if len(x):
            for i in rng.choice(len(x), 2):
                a, b = int(x[i]), int(y[i])
                u, v = min(a, 24, W - 1 - a), min(b, 12, H - 1 - b)
                boxes.append((a - u, b - v, a + u + 1, b + v + 1))
    return boxes


def targets(scene, boxes):
    labels = []
    for box in boxes:
        x, y = center(box)
        labels.append(
            [
                UNCERTAIN if label == UNCERTAIN or scene.unknown[y, x] else int(m[y, x])
                for m, label in zip(scene.visible, scene.labels(box))
            ]
        )
    return np.array(labels, dtype=np.int32).reshape(-1, 2)


def samples(rows, seen, extra=()):
    stats = Counter()
    features = []
    labels = []
    for idx, p in enumerate(rows):
        variants = ["base"]
        if p.kind in ("cluster", "scatter", "over", "footprint", "smudge", "behind"):
            variants.append("pair")
        if idx % 7 == 0 or p.kind in extra:
            variants.append("motion")
        for variant in variants:
            scene = render(p, variant)
            fingerprint(scene.image, p.split, seen)
            stats[variant] += 1
            if variant == "base":
                stats[str(scene.labels())] += 1
            w = Windows(scene.image)
            boxes = w.proposals()
            truth = truth_boxes(scene, np.random.default_rng(p.seed))
            stats["truth"] += len(truth)
            stats["proposals"] += len(boxes)
            if boxes or truth:
                features.append(w.features(boxes + truth))
                labels.append(targets(scene, boxes + truth))
    return np.vstack(features), np.vstack(labels), stats


def fit(x, y, seed):
    if not np.isin(y, [-1, 0, 1]).all() or set(y[y >= 0]) != {0, 1}:
        raise ValueError("binary labels required")
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    rng.shuffle(neg)
    rng.shuffle(pos)
    pos = pos[:14000]
    n = min(len(neg), max(500, len(pos) * 3))

    def build(indices):
        cv.setRNGSeed(seed)
        f = cv.ml.RTrees_create()
        f.setMaxDepth(SETTINGS["depth"])
        f.setMinSampleCount(SETTINGS["min_samples"])
        f.setTermCriteria((cv.TERM_CRITERIA_MAX_ITER, TREES, 0))
        if not f.train(x[indices], cv.ml.ROW_SAMPLE, y[indices]):
            raise ValueError("fit failed")
        return f

    indices = np.r_[pos, neg[:n]]
    provisional = build(indices)
    scores = votes(provisional, x[neg[n:]])
    mined = neg[n:][np.argsort(-scores, kind="stable")[: len(pos)]]
    return build(np.r_[indices, mined]), {
        "positive": len(pos),
        "negative": n,
        "mined": len(mined),
        "excluded": int(sum(y < 0)),
    }


def peaks(scored, scene):
    result = []
    for col, mask in enumerate(scene.visible, 1):
        top = max(scored, key=lambda row: row[col], default=None)

        def hit(row, mask=mask):
            x, y = center(row.box)
            return bool(mask[y, x])

        result.append(
            (
                top[col] if top else -1,
                bool(top and hit(top)),
                any(hit(s) for s in scored),
            )
        )
    return result


def tuning(model, rows, seen):
    records = []
    for p in rows:
        scene = render(p)
        fingerprint(scene.image, p.split, seen)
        scored = model.score(scene.image)
        records.append((p.kind, scene.labels(), peaks(scored, scene), len(scored)))
    return records


def metrics(records, col, t):
    tp = fp = fn = tn = missing = uncertain = wrong = 0
    errors = Counter()
    for kind, labels, results, _ in records:
        score, hit, proposal = results[col]
        if labels[col] == UNCERTAIN:
            uncertain += 1
            continue
        pos = labels[col] == 1
        alert = score >= t
        tp += alert and hit
        fp += alert and not hit
        fn += pos and not (alert and hit)
        tn += not pos and not alert
        wrong += pos and alert and not hit
        missing += pos and not proposal
        if (pos or alert) and not (alert and hit):
            errors[kind] += 1
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "wrong": wrong,
        "missing": missing,
        "uncertain": uncertain,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "errors": dict(errors),
    }


def choose(records, col):
    def objective(t):
        m = metrics(records, col, t)
        p, r = m["precision"], m["recall"]
        if p is None or r is None:
            return (False, -1, 0, t)
        return (p >= 0.94 and r >= 0.82, 2 * p * r / max(0.001, p + r), p, t)

    return max([i / TREES for i in range(1, TREES + 1)], key=objective)


def fixtures(model):
    return [
        [[list(s.box), s.loose, s.mark] for s in model.score(render(p).image)]
        for p in manifest()[:13]
    ]


def train(out, pilot, extra):
    start = time.monotonic()
    groups = plans(pilot)
    split = {k: [asdict(p) for p in rows] for k, rows in groups.items()}
    write_json(out / "split.json", split)
    info = {
        "settings": SETTINGS,
        "versions": versions(),
        "python": platform.python_version(),
        "classes": CLASSES,
        "schema": SCHEMA,
        "pilot": pilot,
        "extra": extra,
        "counts": {k: counts(v) for k, v in groups.items()},
        "split": digest((out / "split.json").read_bytes()),
        "weights": {},
    }
    for file in SOURCES:
        (out / file).write_bytes((ROOT / file).read_bytes())
    info["sources"] = {name: digest((out / name).read_bytes()) for name in SOURCES}
    info["scorer"] = digest((out / "debris_model.py").read_bytes())
    seen = {}
    x, y, stats = samples(groups["train"], seen, extra)
    info["sample_seconds"] = time.monotonic() - start
    info["samples"] = stats
    print(stats, flush=True)
    forests = []
    info["fits"] = {}
    for col, name in enumerate(CLASSES):
        tick = time.monotonic()
        forest, details = fit(x, y[:, col], SETTINGS["seed"] + col)
        details["seconds"] = time.monotonic() - tick
        forests.append(forest)
        info["fits"][name] = details
        file = out / (name + ".json")
        forest.save(str(file))
        info["weights"][name] = digest(file.read_bytes())
        print(name, details, flush=True)
    model = Model(forests, ())
    tune = tuning(model, groups["tune"], seen)
    model.thresholds = tuple(choose(tune, i) for i in range(2))
    info["thresholds"] = model.thresholds
    for group in ["tune", "development"] if pilot else ["tune"]:
        records = tune if group == "tune" else tuning(model, groups[group], seen)
        info[group] = [metrics(records, i, t) for i, t in enumerate(model.thresholds)]
        info[group + "_labels"] = Counter(str(r[1]) for r in records)
        info[group + "_patches"] = sum(r[3] for r in records)
        print(group, model.thresholds, info[group], flush=True)
    write_json(out / "fingerprints.json", seen)
    info["fingerprints"] = digest((out / "fingerprints.json").read_bytes())
    info["fixtures"] = fixtures(model)
    info["fixture_digest"] = digest(json.dumps(info["fixtures"]).encode())
    info["seconds"] = time.monotonic() - start
    info["peak_mib"] = rss()
    write_json(out / "run.json", info)
    return digest((out / "run.json").read_bytes())


def verify(run, key):
    model = load(run, key)
    info = json.loads(verified(Path(run) / "run.json", key, MB))
    if fixtures(model) != info["fixtures"]:
        raise ValueError("fixture mismatch")
    print("Exact reload on 13 fixtures", model.thresholds)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--extra-motion", nargs="+", choices=KINDS, default=[])
    parser.add_argument("--verify")
    args = parser.parse_args()
    cpu()
    if args.verify:
        verify(args.run, args.verify)
    else:
        with run_dir(args.run) as out:
            key = train(out, args.pilot, args.extra_motion)
        print("Manifest SHA-256", key)
