"""Fit and reload nested loose and mark forests from a pinned family plan."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from debris_model import CLASSES, SCHEMA, TREES, Model, Windows, digest, votes
from family_pack import directory, environment, read, save, save_manifest
from generate_family import SEED, SIZES, open_plan, stream
from localio import MB, cv, np, run_dir
from target import center
from train_debris import (
    SETTINGS,
    choose,
    cpu,
    fixtures,
    metrics,
    peaks,
    rss,
    truth_boxes,
)

VERSION = "family-forests-2"


def targets(view, boxes):
    result = []
    for box in boxes:
        x, y = center(box)
        result.append(
            [
                -1 if u[y, x] else int(m[y, x])
                for m, u in zip(view.visible, view.unknown)
            ]
        )
    return np.asarray(result, np.int32).reshape(-1, 2)


def samples(plan, pin, info):
    owners = {
        r["id"]: r["sheet"]
        for r in info["rows"]
        if r["split"] == "train" and not r.get("parents")
    }
    x = []
    y = []
    provenance = []
    ends = {}
    for group in ("native", "augmented"):
        fields = {"split", "group", "source", "checksum"}
        if group == "augmented":
            fields.add("seed")
        for i, (p, view) in enumerate(stream(plan, pin, "train", group), 1):
            # Check the common input before either prefix is sampled or mined.
            # Even track=0 and twin=False identify diagnostic recipes.
            if (
                set(p) != fields
                or p["split"] != "train"
                or p["group"] != group
                or p["source"] not in owners
            ):
                raise ValueError("training requires single-source original views")
            windows = Windows(view.image)
            boxes = windows.proposals() + truth_boxes(
                view, np.random.default_rng(SEED + i)
            )
            x.append(windows.features(boxes))
            y.append(targets(view, boxes))
            provenance.extend([(group, owners[p["source"]])] * len(boxes))
            if group == "augmented":
                ends[i] = len(provenance)
    return np.vstack(x), np.vstack(y), provenance, ends


def fit(x, y, provenance, count, col):
    seed = SEED + col
    rng = np.random.default_rng(seed)
    cap = round(14000 * count / SETTINGS["train"])
    neg = rng.permutation(np.flatnonzero(y == 0))
    pos = rng.permutation(np.flatnonzero(y == 1))[:cap]
    if not len(pos) or not len(neg):
        raise ValueError("missing binary evidence")
    n = min(len(neg), max(500, 3 * len(pos)))

    def build(indices):
        cv.setRNGSeed(seed)
        forest = cv.ml.RTrees_create()
        forest.setMaxDepth(SETTINGS["depth"])
        forest.setMinSampleCount(SETTINGS["min_samples"])
        forest.setTermCriteria((cv.TERM_CRITERIA_MAX_ITER, TREES, 0))
        if not forest.train(x[indices], cv.ml.ROW_SAMPLE, y[indices]):
            raise ValueError("fit failed")
        return forest

    initial = np.r_[pos, neg[:n]]
    provisional = build(initial)
    scores = (
        np.concatenate(
            [votes(provisional, x[neg[i : i + 1024]]) for i in range(n, len(neg), 1024)]
        )
        if n < len(neg)
        else np.empty(0)
    )
    mined = neg[n:][np.argsort(-scores, kind="stable")[: len(pos)]]
    retained = np.r_[initial, mined]
    families = Counter()
    groups = Counter()
    for i in retained:
        group, sheet = provenance[i]
        families[sheet] += 1
        groups[group + "_" + str(y[i])] += 1
    stats = dict(
        cap=cap,
        positive=len(pos),
        negative=n,
        mined=len(mined),
        excluded=int((y < 0).sum()),
        retained_by_sheet=families,
        retained_by_group=groups,
        indices=digest(retained.astype("<i8").tobytes()),
    )
    return build(retained), stats


def tune(model, plan, pin, info):
    kinds = {r["id"]: r["kind"] for r in info["rows"]}
    records = []
    for p, v in stream(plan, pin, "tune", "native"):
        scores = model.score(v.image)
        records.append((kinds[p["source"]], v.labels(), peaks(scores, v), len(scores)))
    if not records or any(
        {r[1][i] for r in records if r[1][i] >= 0} != {0, 1} for i in range(2)
    ):
        raise ValueError("need both tuning classes and controls")
    model.thresholds = tuple(choose(records, i) for i in range(2))
    return [metrics(records, i, t) for i, t in enumerate(model.thresholds)]


def fixture_digest(model):
    return digest(json.dumps(fixtures(model)).encode())


def train(plan, pin, out, sizes=SIZES):
    start = time.monotonic()
    info, _ = open_plan(plan, pin)
    env = environment()
    x, y, owners, ends = samples(plan, pin, info)
    if len(ends) != sizes[-1]:
        raise ValueError("sampling plan size")
    runs = {}
    for count in sizes:
        tick = time.monotonic()
        end = ends[count]
        forests = []
        stats = {}
        weights = {}
        for col, name in enumerate(CLASSES):
            forest, stats[name] = fit(x[:end], y[:end, col], owners, count, col)
            forests.append(forest)
            # Serialize in memory to preserve exclusive creation.
            storage = cv.FileStorage(
                "forest.json", cv.FILE_STORAGE_WRITE | cv.FILE_STORAGE_MEMORY
            )
            forest.write(storage, "forest")
            weights[name] = save(
                out / f"{count}-{name}.json", storage.releaseAndGetString().encode()
            )
        model = Model(forests, ())
        tuning = tune(model, plan, pin, info)
        runs[str(count)] = dict(
            weights=weights,
            fits=stats,
            thresholds=model.thresholds,
            tune=tuning,
            fixture_digest=fixture_digest(model),
            seconds=time.monotonic() - tick,
        )
        print(
            count,
            json.dumps({k: v["retained_by_group"] for k, v in stats.items()}),
            flush=True,
        )
    # Recheck only development PNGs. Sealed pixels are never decoded here.
    for row in info["rows"]:
        if row["split"] in ("train", "tune"):
            read(Path(info["pack"]) / (row["id"] + ".png"), row["sha256"], 64 * MB)
    open_plan(plan, pin)
    if environment() != env:
        raise ValueError("source changed")
    for size, entry in runs.items():
        for name, key in entry["weights"].items():
            read(out / f"{size}-{name}.json", key, 96 * MB)
    result = dict(
        version=VERSION,
        environment=env,
        plan=pin,
        runs=runs,
        classes=CLASSES,
        schema=SCHEMA,
        seconds=time.monotonic() - start,
        peak_mib=rss(),
        seed=SEED,
    )
    return save_manifest(out / "run.json", result)


def load(run, pin, count):
    cpu()
    root = directory(run, True)
    info = json.loads(read(root / "run.json", pin))
    if (
        info["version"] != VERSION
        or info["environment"] != environment()
        or info["schema"] != SCHEMA
        or info["classes"] != list(CLASSES)
        or set(info["runs"]) != set(map(str, SIZES))
        or count not in SIZES
    ):
        raise ValueError("incompatible model")
    entry = info["runs"][str(count)]
    thresholds = entry["thresholds"]
    if len(thresholds) != 2 or not all(0 < t <= 1 for t in thresholds):
        raise ValueError("invalid thresholds")
    forests = []
    for name in CLASSES:
        data = read(root / f"{count}-{name}.json", entry["weights"][name], 96 * MB)
        storage = cv.FileStorage(
            data.decode(), cv.FILE_STORAGE_READ | cv.FILE_STORAGE_MEMORY
        )
        forest = cv.ml.RTrees_create()
        forest.read(storage.getFirstTopLevelNode())
        storage.release()
        if (
            not forest.isTrained()
            or not forest.isClassifier()
            or forest.getVarCount() != len(SCHEMA)
        ):
            raise ValueError("invalid checkpoint")
        forests.append(forest)
    model = Model(forests, thresholds)
    if fixture_digest(model) != entry["fixture_digest"]:
        raise ValueError("fixture mismatch")
    for size, item in info["runs"].items():
        for name in CLASSES:
            read(root / f"{size}-{name}.json", item["weights"][name], 96 * MB)
    read(root / "run.json", pin)
    directory(root, True)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("run", type=Path, nargs="?")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.verify and args.run is None:
        for size in SIZES:
            load(args.path, args.sha256, size)
        print("Both fits reloaded on 13 fixtures")
    elif args.run and not args.verify:
        directory(args.run.parent)
        with run_dir(args.run) as out:
            key = train(args.path, args.sha256, out)
        print("Run SHA-256", key)
    else:
        parser.error("provide PLAN RUN or --verify RUN")
