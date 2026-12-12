"""Opt-in development comparison on two audited, local replay windows."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import debris_model
import review_labels
import review_packet as audit
import score
import target_metrics
import train_debris
from localio import MB, NS, STEP, cv, decode, index, np, regular, samples, write_json
from replay import MAX_AGE
from review_packet import WINDOWS, checked, read, require
from target_tracking import METHODS, SEED, InvalidModel, Matcher, Reference

VERSION = "target-1"
SAVED = ("history", "photo", "ablated")
KEY = ("tick_ns", "latest", "frame", "receipt_ns")
CLOCK = time.perf_counter_ns


def checkpoint(run, pin):
    if not run or not pin:
        return None
    try:
        root = checked(run)
        audit.complete(root)
        for name in ("run", "split", "fingerprints", *debris_model.CLASSES):
            require(checked(root / (name + ".json")).lstat().st_nlink == 1)
        model = debris_model.load(root, pin)
        info = read(root / "run.json")
        require(info["pilot"] is False and info["settings"] == train_debris.SETTINGS)
        require(train_debris.fixtures(model) == info["fixtures"])
        return model
    except (OSError, cv.error, ValueError, KeyError, TypeError, IndexError):
        return None


def frame_rows(paths, excluded, window, selected):
    start, stop = WINDOWS[window]
    with (
        regular(paths["movie"], 64 * 1024 * MB) as movie,
        regular(paths["index"], 64 * MB) as idx,
    ):
        rows = index(idx, os.fstat(movie.fileno()).st_size)
        for tick, latest, frame, gap in samples(rows, excluded):
            if tick < start * STEP:
                continue
            if tick >= stop * STEP:
                break
            binding = {
                "tick_ns": tick,
                "latest": latest.id,
                "frame": frame.id,
                "receipt_ns": frame.ns,
            }
            require(binding == selected[tick // STEP])
            yield binding, frame, gap, movie


def replay(rows, window, matcher):
    """Charge reads, decoding, freshness checks and matching to this method alone."""
    start = WINDOWS[window][0] * STEP
    ready = start
    previous = pixels = shape = None
    for key, frame, gap, movie in rows:
        begin = CLOCK()
        tick, receipt = key["tick_ns"], key["receipt_ns"]
        backlog = max(0, ready - tick)
        invalid = None
        result = {
            "target": None,
            "track": 0,
            "pause": False,
            "reason": None,
            "rank": None,
            "proposals": None,
            "raw": None,
            "flow": None,
            "displacement": None,
        }
        if not frame or receipt < start:
            invalid = "no_frame"
        elif gap:
            invalid = "gap"
        elif tick - receipt > MAX_AGE:
            invalid = "stale"
        elif frame.id == previous:
            invalid = "duplicate"
        else:
            movie.seek(frame.offset)
            image = decode(movie.read(frame.length))
            require(image.size <= 3 * 2073600 and shape in (None, image.shape))
            shape = image.shape
            digest = hashlib.sha256(image).digest()
            if digest == pixels:
                invalid = "frozen"
            else:
                result = matcher.match(image)
            pixels = digest
        previous = frame.id if frame else None
        elapsed = CLOCK() - begin
        ready = tick + backlog + elapsed
        age = ready - receipt if frame else None
        if not invalid and age > MAX_AGE:
            invalid = "expired"
        if invalid:
            matcher.reset()
            result.update(target=None, track=0, pause=False, rank=None)
        yield dict(
            **key,
            **result,
            invalid=invalid,
            processing_ns=elapsed,
            backlog_ns=backlog,
            decision_ns=ready,
            age_ns=age,
            height=shape[0] if shape else None,
            width=shape[1] if shape else None,
        )


def comparators(paths, window, selected):
    start, stop = WINDOWS[window]
    history = {
        round(float(r["decision_s"]) * NS): r for r in audit.csv_rows(paths["history"])
    }
    streams = {name: [] for name in SAVED}
    log = audit.events(paths[window + ".events"])
    for i in range(start, stop):
        key = selected[i]
        t = key["tick_ns"]
        event = next(log)
        require(all(key[k] == event[k] for k in KEY))
        row = history[t]
        onset, stable, peak = score.prior(row, key)
        boundary = i == 600
        streams["history"].append(
            dict(
                **key,
                decision_ns=t,
                processing_ns=None,
                backlog_ns=None,
                age_ns=None,
                point=peak if stable and not boundary else None,
                target=None,
                pause=onset and not boundary,
                track=0 if boundary else int(row["consecutive_hits"]),
                invalid="no_frame" if boundary else None,
            )
        )
        for name in ("photo", "ablated"):
            saved = event[name]
            decision = event["decision_ns"]
            require(decision >= t + event["processing_ns"])
            streams[name].append(
                dict(
                    **key,
                    decision_ns=decision,
                    processing_ns=event["processing_ns"],
                    backlog_ns=decision - t - event["processing_ns"],
                    age_ns=decision - key["receipt_ns"],
                    target=saved["target"],
                    pause=saved["pause"],
                    track=saved["track"],
                    invalid=event["invalid"],
                )
            )
    return streams


def write_stream(root, window, name, stream, selected):
    start, stop = WINDOWS[window]
    seen = False
    with (root / (name + ".jsonl")).open("x") as out:
        for event, key in zip(stream, selected[start:stop], strict=True):
            require(all(event[k] == key[k] for k in KEY))
            require(not event["pause"] or event["track"] == 2 and not event["invalid"])
            record = dict(
                event,
                version=VERSION,
                window=window,
                method=name,
                first_onset=event["pause"] and not seen,
                rank=event.get("rank"),
                reason=event.get("reason"),
            )
            seen |= event["pause"]
            print(json.dumps(record, allow_nan=False), file=out)


def run_window(root, paths, selected, excluded, window, ref, model):
    """New decoder, clock, tracker and exclusive output for each pass."""
    with audit.output(root / window) as dest:
        status = {}
        for name in METHODS:
            trained = name.startswith("trained_")
            if trained and model is None:
                status[name] = "invalid_model"
                continue
            cv.setRNGSeed(SEED)
            matcher = Matcher(name, ref, model if trained else None)
            rows = frame_rows(paths, set(excluded), window, selected)
            begin = CLOCK()
            try:
                stream = list(replay(rows, window, matcher))
            except InvalidModel:
                status[name] = "invalid_model"
                continue
            finally:
                rows.close()
            status[name] = CLOCK() - begin
            write_stream(dest, window, name, stream, selected)
        for name, stream in comparators(paths, window, selected).items():
            write_stream(dest, window, name, stream, selected)
        write_json(dest / "status.json", status)
        audit.seal(dest)


def read_stream(root, window, method, selected):
    start, stop = WINDOWS[window]
    rows = audit.events(checked(root) / (method + ".jsonl"))
    first = True
    for row, key in zip(rows, selected[start:stop], strict=True):
        require(row["window"] == window and row["method"] == method)
        require(row["version"] == VERSION and all(row[k] == key[k] for k in KEY))
        require(row["first_onset"] == (first and row["pause"]))
        first &= not row["pause"]
        if row["tick_ns"] == 600 * STEP:
            require(row["invalid"] == "no_frame" and not row["pause"])
            continue
        yield row


def frozen(stamp, model, pin, crop, review, labels):
    return {
        "version": VERSION,
        "inputs": stamp,
        "model": pin if model else None,
        "crop": crop,
        "python": sys.version.split()[0],
        "opencv": cv.__version__,
        "numpy": np.__version__,
        "threads": cv.getNumThreads(),
        "windows": WINDOWS,
        "step_ns": STEP,
        "max_age_ns": MAX_AGE,
        "code": {p.name: audit.digest(p) for p in Path(__file__).parent.glob("*.py")},
        "audit": audit.verify_run(checked(review), review_labels.AUDIT_FILES)
        if review
        else None,
        "labels": {
            k: audit.verify_run(checked(v), review_labels.RESULT_FILES)
            for k, v in labels.items()
            if v
        },
    }


def load_stream(root, window, method, selected, pin):
    """Read eligible rows only after verifying the pinned run and #22 selection."""
    root = checked(root)
    require(window in WINDOWS and method in METHODS and len(selected) == 979)
    files = (
        "settings.json",
        "streams.json",
        "aggregate.json",
        "prefix-diagnostics.jsonl",
        "return-diagnostics.jsonl",
    )
    require(audit.verify_run(root, files) == pin)
    directory = root / window
    status = read(directory / "status.json")
    require(type(status[method]) is int)
    names = [*SAVED, *(k for k in METHODS if type(status[k]) is int)]
    names = ["status.json", *(n + ".jsonl" for n in names)]
    key = read(root / "streams.json")[window]
    require(audit.verify_run(directory, names) == key)
    records = list(read_stream(directory, window, method, selected))
    require(audit.verify_run(directory, names) == key)
    require(audit.verify_run(root, files) == pin)
    return records


def exact_labels(window, directory, review, selected, dimensions):
    if not directory:
        return {}
    key = audit.verify_run(checked(review), review_labels.AUDIT_FILES)
    plan = read(checked(review) / "plan.json")
    require(plan["selected"] == selected and plan["version"] == audit.VERSION)
    numbers = {
        i * STEP: n
        for n, i in enumerate(
            (i for clip in plan["windows"][window]["clips"] for i in clip), 1
        )
    }
    labels = review_labels.read_labels(directory, window)
    result = {}
    for binding, label in labels.items():
        sample = label["sample"]
        t = sample["tick_ns"]
        row = selected[t // STEP]
        require(
            binding
            == (
                audit.VERSION + "-" + key,
                window,
                numbers[t],
                t,
                row["frame"],
                row["receipt_ns"],
                *dimensions,
            )
        )
        result[t] = label
    return result


def summarize(root, window, paths, selected, labs, review, labels):
    directory = root / window
    status = read(directory / "status.json")
    names = [*SAVED, *(k for k in METHODS if type(status[k]) is int)]
    files = ["status.json", *(n + ".jsonl" for n in names)]
    stamp = audit.verify_run(directory, files)
    proxy = read(paths[window + ".report"])
    report = {}
    with (root / (window + "-diagnostics.jsonl")).open("x") as details:
        first = next(read_stream(directory, window, "original", selected))
        exact = exact_labels(
            window, labels, review, selected, (first["width"], first["height"])
        )
        for name in (*SAVED, *METHODS):
            if name not in names:
                report[name] = {"status": "invalid_model"}
                continue
            events = list(read_stream(directory, window, name, selected))
            report[name] = target_metrics.summarize(
                events,
                window,
                name,
                labs,
                proxy["last_visible_s"],
                exact,
                status.get(name),
                details,
            )
    require(audit.verify_run(directory, files) == stamp)
    return report


def compare(
    inputs,
    out,
    model=None,
    pin=None,
    audit_dir=None,
    prefix_labels=None,
    return_labels=None,
    audit_inputs=None,
):
    train_debris.cpu()
    labels = {"prefix": prefix_labels, "return": return_labels}
    require(audit_dir or not any(labels.values()))
    with audit.output(out) as root, audit.sources(inputs) as (paths, stamp):
        if audit_dir:
            # Earlier blind packets may have been made before adding photo.
            original = checked(audit_inputs or inputs)
            plan = read(checked(audit_dir) / "plan.json")
            require(plan["inputs"] == audit.digest(original, MB))
            binding = read(checked(inputs))
            prior = read(original)
            require(all(prior.get(k) == v for k, v in binding.items() if k != "photo"))
            require("photo" not in prior or prior["photo"] == binding["photo"])
        labs, excluded, selected = audit.selection(paths)
        settings = [read(paths[w + ".settings"]) for w in WINDOWS]
        crop = settings[0]["crop"]
        for window, cfg in zip(WINDOWS, settings):
            require(cfg["crop"] == crop and cfg["max_age_ns"] == MAX_AGE)
            audit.check_window(paths, window, selected, excluded)
        with regular(paths["photo"], 16 * MB) as f:
            ref = Reference.build(decode(f.read(), 16 * MB), crop)
        classifier = checkpoint(model, pin)

        def freeze():
            return frozen(stamp, classifier, pin, crop, audit_dir, labels)

        lock = freeze()
        write_json(root / "settings.json", lock)
        for window in WINDOWS:
            require(freeze() == lock)
            run_window(root, paths, selected, excluded, window, ref, classifier)
        tables = {
            w: summarize(root, w, paths, selected, labs, audit_dir, labels[w])
            for w in WINDOWS
        }
        aggregate = {
            "version": VERSION,
            "development": True,
            "validation": "unverified",
            "selections": 979,
            "substitutions": 5,
            "buffer": 100,
            "boundary": 1,
            "evaluated": 878,
            "windows": tables,
            "gates": target_metrics.gates(tables),
        }
        require(freeze() == lock)
        write_json(root / "aggregate.json", aggregate)
        write_json(
            root / "streams.json",
            {w: audit.digest(root / w / "checksums.json") for w in WINDOWS},
        )
        write_json(
            root / "checksums.json",
            {
                p.name: audit.digest(p)
                for p in root.iterdir()
                if p.is_file() and p.name != "INCOMPLETE"
            },
        )
    return aggregate


def main():
    parser = audit.Parser(description=__doc__)
    for key in (
        "inputs",
        "out",
        "model",
        "pin",
        "audit-inputs",
        "prefix-labels",
        "return-labels",
    ):
        parser.add_argument("--" + key, required=key in ("inputs", "out"))
    parser.add_argument("--audit", dest="audit_dir")
    result = compare(**vars(parser.parse_args()))
    return {k: result[k] for k in ("version", "evaluated", "gates")}


if __name__ == "__main__":
    audit.cli(main)
