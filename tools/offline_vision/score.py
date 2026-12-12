"""Score frozen event logs separately from timed inference."""

import argparse
import csv
import json
from collections import Counter
from typing import NamedTuple

from hazards import overlaps
from localio import MB, NS, STEP, np, regular, run_dir, write_json
from target import center


class Label(NamedTuple):
    id: int
    ns: int
    role: str
    box: tuple | None


def table(path):
    with regular(path, 4 * MB) as f:
        yield from csv.DictReader(line.decode("utf8") for line in f)


def rect(row):
    x, y, r, b = [int(row[k]) for k in ("x_min", "y_min", "x_max", "y_max")]
    if not (0 <= x < r and 0 <= y < b):
        raise ValueError("annotation")
    return x, y, r, b


def labels(path):
    for row in table(path):
        role = row["role"]
        if role not in ("background", "check", "train"):
            raise ValueError("label role")
        yield Label(
            int(row["frame_1based"]),
            round(float(row["seconds"]) * NS),
            role,
            None if role == "background" else rect(row),
        )


def matches(point, label):
    if not point or not label or not label.box:
        return False
    x, y, r, b = label.box
    return x <= point[0] <= r and y <= point[1] <= b


def prior(row, event):
    if (
        int(row["frame_1based"]) != event["frame"]
        or abs(float(row["received_s"]) * NS - event["receipt_ns"]) > 100_000
    ):
        raise ValueError("baseline frame or time mismatch")
    hits = int(row["consecutive_hits"])
    return hits == 2, hits >= 2, (int(row["peak_x"]), int(row["peak_y"]))


class Targets:
    def __init__(self):
        self.counts = Counter(
            events=0,
            matched_events=0,
            unscored_events=0,
            mislocalized_events=0,
            misses=0,
            check_misses=0,
        )
        self.first = None
        self.stable = None

    def add(self, decision, pause, stable, point, label, near):
        c = self.counts
        if pause:
            c["events"] += 1
            if near is None:
                c["unscored_events"] += 1
            elif not near.box:
                c["negative_events"] += 1
            elif matches(point, near):
                c["matched_events"] += 1
                if self.first is None:
                    self.first = decision
            else:
                c["mislocalized_events"] += 1
        if not label:
            return
        if not label.box:
            c["negative_ticks"] += 1
            c["false_stable"] += int(stable)
            c["false_events"] += int(pause)
        else:
            c["positives"] += 1
            c["check_positives"] += int(label.role == "check")
            if not stable or not matches(point, label):
                c["misses"] += 1
                c["check_misses"] += int(label.role == "check")
            elif self.stable is None:
                self.stable = decision

    def result(self, last):
        c = self.counts
        exposure = c["negative_ticks"] * STEP / NS
        return dict(
            **c,
            negative_seconds=exposure,
            false_events_per_minute=60 * c["false_events"] / exposure
            if exposure
            else None,
            first_matched_s=self.first,
            first_stable_label_s=self.stable,
            lead_s=last - self.first
            if last is not None and self.first is not None
            else None,
            alert="none"
            if self.first is None
            else "visibility_unknown"
            if last is None
            else "early"
            if self.first < last
            else "late",
        )


class Obstacles:
    """Optional independent boxes and explicit conflict judgments per sampled frame."""

    def __init__(self, path):
        self.annotations = {}
        self.counts = Counter()
        self.classes = {}
        if path:
            for row in table(path):
                self.annotations.setdefault(int(row["frame_1based"]), []).append(row)

    def add(self, event):
        d = event["photo"]
        h = d["hazards"]
        c = self.counts
        c["outlines"] += int(bool(d["footprint"]))
        c["holds"] += int(bool(d["review"]))
        c["authorized"] += int(
            event["motion_authorized"]
            or d["motion_authorized"]
            or event["ablated"]["motion_authorized"]
        )
        if h:
            m, g = h["model_conflict"], h["geometry_conflict"]
            c["model_ok"] += int(not h["model_problem"])
            c["model_conflicts"] += int(m)
            c["geometry_conflicts"] += int(g)
            c["combined_conflicts"] += int(g or m)
            c["hazard_only"] += int((g or m) and d["track"] < 2)
            c["stable_vetoes"] += int(d["track"] >= 2 and bool(d["review"]))
            for name in {v["kind"] for v in h["model"]}:
                c["ticks_" + name] += 1
        rows = self.annotations.get(event["frame"], [])
        conflict = any(r["conflict"] == "yes" for r in rows)
        if conflict:
            c["known_conflicts"] += 1
            c["unsafe_outlines"] += int(bool(d["footprint"]))
            for kind in ("model", "geometry", "combined"):
                detected = h and (
                    h["model_conflict"] or h["geometry_conflict"]
                    if kind == "combined"
                    else h[kind + "_conflict"]
                )
                c[kind + "_conflict_misses"] += int(not detected)
        elif not rows or any(r["conflict"] != "no" for r in rows):
            c["unknown_conflict"] += 1
            c["unverified_outlines"] += int(bool(d["footprint"]))
        for row in rows:
            if not row["kind"] or not row["x_min"]:
                c["unscorable_boxes"] += 1
                continue
            box = rect(row)
            k = self.classes.setdefault(row["kind"], Counter())
            k["boxes"] += 1
            m = h and any(
                v["kind"] == row["kind"] and overlaps(box, v["box"]) for v in h["model"]
            )
            g = h and any(overlaps(box, v["box"]) for v in h["geometry"])
            k["model_misses"] += int(not m)
            k["geometry_misses"] += int(not g)
            k["combined_misses"] += int(not (m or g))


def read_json(path):
    with regular(path, MB) as f:
        return json.load(f)


def score(root, truth, history, last=None, obstacles=None):
    if not (root / "COMPLETE").is_file():
        raise ValueError("incomplete replay")
    settings = read_json(root / "settings.json")
    times = read_json(root / "timing.json")
    start, end = settings["start_ns"], settings["end_ns"]
    labs = list(labels(truth))
    if settings["excluded"] != sorted({l.id for l in labs if l.role != "check"}):
        raise ValueError("exclusions")
    labs = [l for l in labs if l.ns >= start and (end is None or l.ns < end)]
    ticks = {((l.ns + STEP // 2) // STEP) * STEP: l for l in labs}
    if len(ticks) != len(labs):
        raise ValueError("multiple annotations per tick")
    saved = {round(float(r["decision_s"]) * NS): r for r in table(history)}
    methods = {k: Targets() for k in ("baseline", "photo", "ablated")}
    obs = Obstacles(obstacles)
    latency = []
    exceptions = []
    invalid = Counter()
    unknown = 0
    terminal = None
    with regular(root / "events.jsonl", 1024 * MB) as f:
        for line in f:
            event = json.loads(line)
            if "end" in event:
                terminal = event["end"]
                break
            t = event["tick_ns"]
            if t != start + STEP * len(latency):
                raise ValueError("tick sequence")
            latency.append(event["processing_ns"] / 1e6)
            if event["invalid"]:
                invalid[event["invalid"]] += 1
            if event["latest"] != event["frame"]:
                if event["latest"] not in settings["excluded"]:
                    raise ValueError("unexpected sample")
                exceptions.append(t / NS)
            label = ticks.get(t)
            unknown += label is None
            near = min(labs, key=lambda l: abs(l.ns - t), default=None)
            if near and abs(near.ns - t) > 0.35 * NS:
                near = None
            methods["baseline"].add(t / NS, *prior(saved[t], event), label, near)
            for key in ("photo", "ablated"):
                d = event[key]
                point = center(d["target"]) if d["target"] else None
                methods[key].add(
                    event["decision_ns"] / NS,
                    d["pause"],
                    d["track"] >= 2,
                    point,
                    label,
                    near,
                )
            obs.add(event)
    if not terminal or len(latency) != times["samples"]:
        raise ValueError("missing results")
    warm = latency[1:]
    return {
        "settings": settings,
        "ticks": len(latency),
        "end": terminal,
        "unlabeled_ticks": unknown,
        "invalid": invalid,
        "substitutions_s": exceptions,
        "last_visible_s": last,
        "targets": {k: v.result(last) for k, v in methods.items()},
        "obstacles": obs.counts,
        "annotated_classes": obs.classes,
        "startup_ms": times["startup_ns"] / 1e6,
        "cold_ms": latency[0],
        "warm_n": len(warm),
        "median_ms": float(np.median(warm)) if warm else None,
        "p95_ms": float(np.percentile(warm, 95)) if warm else None,
        "wall_s": times["total_ns"] / NS,
        "ticks_per_s": len(latency) * NS / times["total_ns"],
    }


if __name__ == "__main__":
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "labels", "history", "out"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--last-visible", type=float)
    p.add_argument("--obstacles")
    a = p.parse_args()
    with run_dir(a.out) as dest:
        write_json(
            dest / "report.json",
            score(Path(a.run), a.labels, a.history, a.last_visible, a.obstacles),
        )
