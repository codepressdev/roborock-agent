"""Audit saved replay tables or make one private, blind review window."""

import argparse
import csv
import hashlib
import json
import math
import os
import stat
import sys
from contextlib import contextmanager
from pathlib import Path

import score
from localio import (
    MB,
    NS,
    STEP,
    cv,
    decode,
    index,
    local,
    np,
    regular,
    run_dir,
    samples,
    write_json,
)

WINDOWS = {"prefix": (0, 500), "return": (600, 979)}
BATCH = 12
VERSION = "review-1"
FILES = {"settings": "settings.json", "timing": "timing.json", "events": "events.jsonl"}
BINDING = [
    "version",
    "window",
    "number",
    "tick_ns",
    "frame",
    "receipt_ns",
    "width",
    "height",
]
FIELDS = BINDING + [
    "object",
    "kind",
    "box",
    "target",
    "dry",
    "first",
    "last",
    "loose",
    "mark",
    "surface",
    "compatible",
    "source",
    "possible_liquid",
    "hazards",
    "area_conflict",
    "corridor_conflict",
]


def require(ok):
    if not ok:
        raise ValueError("invalid review input")


def checked(name):
    path = local(name)
    require(".." not in path.parts)
    path = path.absolute()
    require(path.resolve(strict=False) == path)
    return path


def digest(path, limit=64 * 1024 * MB):
    h = hashlib.sha256()
    with regular(checked(path), limit) as f:
        info = os.fstat(f.fileno())
        require(info.st_nlink == 1)
        remaining = info.st_size
        while remaining:
            data = f.read(min(MB, remaining))
            require(data)
            h.update(data)
            remaining -= len(data)
        require(not f.read(1) and os.path.samestat(info, path.lstat()))
    return h.hexdigest()


def unique(pairs):
    result = dict(pairs)
    require(len(pairs) == len(result))
    return result


def parse(data):
    return json.loads(
        data, object_pairs_hook=unique, parse_constant=lambda _: require(False)
    )


def read(path, limit=MB):
    with regular(checked(path), limit) as f:
        require(os.fstat(f.fileno()).st_nlink == 1)
        data = f.read(limit + 1)
        require(len(data) <= limit)
        return parse(data)


def complete(root):
    checked(root)
    marker = (root / "COMPLETE").lstat()
    require(
        stat.S_ISREG(marker.st_mode) and marker.st_size == 0 and marker.st_nlink == 1
    )
    require(not os.path.lexists(root / "INCOMPLETE"))


@contextmanager
def output(path):
    with run_dir(checked(path)) as root:
        original = root.lstat()
        marker = (root / "INCOMPLETE").lstat()
        yield root
        require(os.path.samestat(original, checked(root).lstat()))
        require(os.path.samestat(marker, (root / "INCOMPLETE").lstat()))
        require(not os.path.lexists(root / "COMPLETE"))


def csv_rows(path, limit=4 * MB):
    with regular(checked(path), limit) as f:
        require(os.fstat(f.fileno()).st_nlink == 1)

        def lines():
            total = 0
            while line := f.readline(16385):
                total += len(line)
                require(total <= limit and len(line) <= 16384)
                yield line.decode("utf8")

        reader = csv.reader(lines(), strict=True)
        header = next(reader)
        require(all(header) and len(header) == len(set(header)))
        for row in reader:
            require(len(row) == len(header))
            yield dict(zip(header, row))


@contextmanager
def sources(name):
    binding = checked(name)
    stamp = digest(binding, MB)
    spec = read(binding)
    paths = {}
    seen = set()
    for role, (value, _) in spec.items():
        require(Path(value).is_absolute())
        path = checked(value)
        info = path.lstat()
        key = info.st_dev, info.st_ino
        require(key not in seen)
        seen.add(key)
        paths[role] = path
    runs = []
    for window in WINDOWS:
        root = paths[window + ".events"].parent
        for role, filename in FILES.items():
            require(paths[window + "." + role] == root / filename)
        report = paths[window + ".report"]
        require(report.name == "report.json")
        runs.extend([root, report.parent])
    require(len(set(runs)) == 4)

    def verify():
        require(digest(binding, MB) == stamp)
        for root in runs:
            complete(root)
        for role, path in paths.items():
            require(digest(path) == spec[role][1])

    verify()
    yield paths, stamp
    verify()


def selection(paths):
    labels = list(csv_rows(paths["labels"]))
    require(0 < len(labels) <= 979)
    labs = list(score.labels(paths["labels"]))
    ids = {lab.id for lab in labs}
    require(len(ids) == len(labs) and min(ids) > 0)
    excluded = sorted(l.id for l in labs if l.role != "check")
    saved = {}
    for row in csv_rows(paths["history"]):
        tick = round(float(row["decision_s"]) * NS)
        require(tick not in saved and 0 <= tick < 979 * STEP and tick % STEP == 0)
        require(math.isfinite(float(row["received_s"])))
        saved[tick] = row

    selected = []
    with (
        regular(paths["movie"], 64 * 1024 * MB) as movie,
        regular(paths["index"], 64 * MB) as idx,
    ):
        rows = index(idx, os.fstat(movie.fileno()).st_size)

        def tracked():
            for frame in rows:
                ids.discard(frame.id)
                yield frame

        for tick, raw, frame, gap in samples(tracked(), set(excluded)):
            require(frame and tick in saved and not gap)
            row = {
                "tick_ns": tick,
                "latest": raw.id,
                "frame": frame.id,
                "receipt_ns": frame.ns,
            }
            score.prior(saved[tick], row)
            selected.append(row)
    require(not ids and len(selected) == len(saved) == 979)
    require(sum(r["latest"] != r["frame"] for r in selected) == 5)
    return labs, excluded, selected


def events(path):
    # Bound physical lines before score.py consumes the immutable log.
    with regular(path, 1024 * MB) as f:
        for line in iter(lambda: f.readline(MB + 1), b""):
            require(len(line) <= MB)
            yield parse(line)


def check_window(paths, window, selected, excluded):
    start, stop = WINDOWS[window]
    root = paths[window + ".events"].parent
    settings = read(root / "settings.json")
    require(settings["start_ns"] == start * STEP and settings["step_ns"] == STEP)
    require(
        settings["end_ns"] == stop * STEP
        if not start
        else settings["end_ns"] is None or settings["end_ns"] >= stop * STEP
    )
    require(settings["excluded"] == excluded)
    log = events(root / "events.jsonl")
    onsets = []
    for i in range(start, stop):
        event = next(log)
        require(all(event[k] == v for k, v in selected[i].items()))
        boundary = event["receipt_ns"] < start * STEP
        require(boundary == (i == 600))
        require(event["invalid"] == ("no_frame" if boundary else None))
        require(bool(event["photo"]["hazards"]) != boundary)
        if event["photo"]["pause"]:
            require(not boundary)
            onsets.append(i)
    terminal = next(log)
    require(terminal["end"] == ("window_end" if not start else "interruption"))
    require(terminal["later_states"] == "unknown" and next(log, None) is None)
    saved = read(paths[window + ".report"])
    result = score.score(
        root, paths["labels"], paths["history"], saved["last_visible_s"]
    )
    require(result == saved)
    photo = result["targets"]["photo"]
    require(photo["events"] == len(onsets) == (30 if not start else 22))
    require(photo["unscored_events"] == (29 if not start else 22))
    require(photo["matched_events"] == (1 if not start else 0))
    require(photo["positives"] == (8 if not start else 3))
    require(photo["misses"] == (5 if not start else 3))
    require(result["unlabeled_ticks"] == (484 if not start else 374))
    require(
        not result["obstacles"]["authorized"] and not result["obstacles"]["outlines"]
    )
    return onsets, photo


def batches(window, labs, onsets):
    # Whole, contiguous clips. Never center the flagged tick on a tile.
    start, stop = WINDOWS[window]
    first = start + int(window == "return")
    clips = [list(range(i, min(i + BATCH, stop))) for i in range(first, stop, BATCH)]
    positive, background = set(), set()
    for label in labs:
        if start * STEP <= label.ns < stop * STEP:
            tick = (label.ns + STEP // 2) // STEP
            group = background if label.role == "background" else positive
            group.update(range(tick - BATCH, tick + BATCH + 1))
    # Review the start of the return even if sparse labels come much later.
    if start:
        positive.update(clips[0])
    priority, rest = [], []
    for clip in clips:
        (
            priority
            if any(i in positive or i in background or i in onsets for i in clip)
            else rest
        ).append(clip)
    # Mix complete clips deterministically without exposing strata in the packet.
    priority.sort(key=lambda c: hashlib.sha256(str(c[0]).encode()).digest())
    return {
        "clips": priority + rest,
        "onsets": onsets,
        "background": sorted(background.intersection(range(first, stop))),
    }


def audit(inputs, out):
    with output(out) as root, sources(inputs) as (paths, stamp):
        labs, excluded, selected = selection(paths)
        windows = {}
        totals = []
        for window in WINDOWS:
            onsets, photo = check_window(paths, window, selected, excluded)
            windows[window] = batches(window, labs, onsets)
            totals.append(photo)
        counts = dict(
            selections=len(selected),
            substitutions=sum(r["latest"] != r["frame"] for r in selected),
            buffer=100,
            prefix=500,
            **{"return": 379},
            boundary=1,
            evaluated=878,
            photo_onsets=sum(t["events"] for t in totals),
            unscored=sum(t["unscored_events"] for t in totals),
            return_positives=totals[1]["positives"],
            return_misses=totals[1]["misses"],
            integrity_checks=2,
        )
        write_json(root / "exclusions.json", excluded)
        write_json(
            root / "plan.json",
            {
                "version": VERSION,
                "inputs": stamp,
                "selected": selected,
                "windows": windows,
            },
        )
        write_json(root / "proxy_counts.json", counts)
        seal(root)
    return counts


def seal(root):
    write_json(
        root / "checksums.json",
        {
            p.name: digest(p)
            for p in root.iterdir()
            if p.name not in ("INCOMPLETE", "review.csv")
        },
    )


def verify_run(root, names):
    complete(root)
    hashes = read(root / "checksums.json")
    require(set(hashes) == set(names))
    for name in names:
        require(digest(root / name) == hashes[name])
    return digest(root / "checksums.json")


def ruled(img, number, box=None):
    height, width = img.shape[:2]
    x, y, r, b = box or (0, 0, width, height)
    require(0 <= x < r <= width and 0 <= y < b <= height)
    scale = 1 if box else min(320 / width, 200 / height)
    w, h = round((r - x) * scale), round((b - y) * scale)
    require(w and h)
    panel = np.full(
        ((h if box else 200) + 40, (w if box else 320) + 52, 3), 255, np.uint8
    )
    view = panel[30 : 30 + h, 36 : 36 + w]
    view[:] = (
        img[y:b, x:r] if box else cv.resize(img, (w, h), interpolation=cv.INTER_AREA)
    )

    def text(value, a, c):
        cv.putText(
            panel,
            str(value),
            (a, c),
            cv.FONT_HERSHEY_SIMPLEX,
            0.36,
            (0, 0, 0),
            1,
            cv.LINE_AA,
        )

    text(f"#{number}", 1, 11)
    for length, origin, pixels, horizontal in (
        (r - x, x, w, True),
        (b - y, y, h, False),
    ):
        step = 50 if box else max(1, (length + 4) // 5)
        for i in range(0, length, step):
            pos = round(i * pixels / length)
            a, c = (36 + pos, 30) if horizontal else (36, 30 + pos)
            text(origin + i, a - 5 if horizontal else 1, c - 5 if horizontal else c + 4)
            cv.line(panel, (a, c - 4) if horizontal else (a - 4, c), (a, c), (0, 0, 0))
            if box:
                if horizontal:
                    view[::5, pos] ^= 255
                else:
                    view[pos, ::5] ^= 255
    return panel


def png(path, img):
    ok, data = cv.imencode(".png", img)
    require(ok)
    with path.open("xb") as f:
        f.write(data)


def packet(inputs, audit, window, out, grid=None):
    audit = checked(audit)
    files = ["exclusions.json", "plan.json", "proxy_counts.json"]
    with output(out) as root, sources(inputs) as (paths, stamp):
        key = verify_run(audit, files)
        plan = read(audit / "plan.json")
        require(plan["inputs"] == stamp and plan["version"] == VERSION)
        clips = plan["windows"][window]["clips"]
        start, stop = WINDOWS[window]
        require(
            sorted(i for clip in clips for i in clip)
            == list(range(max(start, 601 if start else 0), stop))
        )
        selected = {}
        with regular(paths["index"], 64 * MB) as idx:
            rows = index(idx, paths["movie"].stat().st_size)
            for tick, raw, frame, _ in samples(rows, read(audit / "exclusions.json")):
                i = tick // STEP
                require(
                    plan["selected"][i]
                    == {
                        "tick_ns": tick,
                        "latest": raw.id,
                        "frame": frame.id,
                        "receipt_ns": frame.ns,
                    }
                )
                if start <= i < stop and frame.ns >= start * STEP:
                    selected[i] = frame
        records = []
        shape = None
        with (
            regular(paths["movie"], 64 * 1024 * MB) as movie,
            (root / "review.csv").open("x", newline="") as table,
        ):
            writer = csv.DictWriter(table, FIELDS)
            writer.writeheader()
            for batch, clip in enumerate(clips, 1):
                sheet = np.full((3 * 240, 4 * 372, 3), 255, np.uint8)
                for j, i in enumerate(clip):
                    frame = selected[i]
                    movie.seek(frame.offset)
                    img = decode(movie.read(frame.length))
                    require(img.size <= 3 * 1920 * 1080 and shape in (None, img.shape))
                    shape = img.shape
                    h, w = shape[:2]
                    number = len(records) + 1
                    sample = {
                        "version": VERSION + "-" + key,
                        "window": window,
                        "number": number,
                        "tick_ns": i * STEP,
                        "frame": frame.id,
                        "receipt_ns": frame.ns,
                        "width": w,
                        "height": h,
                    }
                    records.append(sample)
                    writer.writerow(dict(sample, object="0", kind="frame"))
                    y, x = j // 4 * 240, j % 4 * 372
                    sheet[y : y + 240, x : x + 372] = ruled(img, number)
                    if grid:
                        png(root / f"grid-{number:04}.png", ruled(img, number, grid))
                png(root / f"sheet-{batch:03}.png", sheet)
        write_json(
            root / "manifest.json", {"window": window, "samples": records, "grid": grid}
        )
        require(verify_run(audit, files) == key)
        seal(root)
    return {
        "eligible": len(records),
        "batches": len(clips),
        "labeled": 0,
        "unsupported": len(records),
    }


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError("invalid arguments")


def cli(main):
    # Native image decoders and argparse may echo details to stderr.
    with open(os.devnull, "w") as sink:
        os.dup2(sink.fileno(), 2)
    try:
        print(json.dumps(main(), allow_nan=False))
    except (Exception, KeyboardInterrupt):  # noqa: BLE001 - never expose private exception text
        print("Review failed. Check local inputs and use a new output.")
        sys.exit(1)


def main():
    parser = Parser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("audit", "packet"):
        sub = commands.add_parser(command)
        sub.add_argument("--inputs", required=True)
        sub.add_argument("--out", required=True)
    sub.add_argument("--audit", required=True)
    sub.add_argument("--window", required=True, choices=WINDOWS)
    sub.add_argument("--grid", type=int, nargs=4)
    args = vars(parser.parse_args())
    return {"audit": audit, "packet": packet}[args.pop("command")](**args)


if __name__ == "__main__":
    cli(main)
