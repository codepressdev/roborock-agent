"""Offline receipt-clock replay. No live or installed-package imports."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from hazards import SHA, Detector, review
from localio import (
    MB,
    NS,
    STEP,
    cv,
    decode,
    index,
    np,
    regular,
    run_dir,
    samples,
    write_json,
)
from target import Track, candidates, locate, reference

CLOCK = time.perf_counter_ns
MAX_AGE = 400_000_000


def revision():
    digest = hashlib.sha256()
    for name in ("replay", "localio", "target", "hazards", "score", "simulate"):
        digest.update(Path(__file__).with_name(name + ".py").read_bytes())
    return digest.hexdigest()


def hold(reason):
    return {
        "target": None,
        "score": None,
        "track": 0,
        "pause": False,
        "hazards": None,
        "review": [reason],
        "footprint": None,
        "motion_authorized": False,
    }


def decision(img, patches, signature, tracker, detections, problem):
    box, score, why = locate(patches, signature)
    n, pause, lost = tracker.update(box, img.shape)
    hazards = review(img, box, detections, problem)
    reasons = list(hazards["reasons"])
    if why or lost:
        reasons.append(why or lost)
    if n < 2:
        reasons.append("unstable")
    # Even the ablation cannot propose an outline without reference support.
    if not hazards["reasons"] and not tracker.clear:
        reasons.append("await_clear_recheck")
    tracker.clear = not hazards["reasons"] and box is not None and not lost
    if signature is None:
        reasons.append("no_reference")
    return {
        "target": box,
        "score": score,
        "track": n,
        "pause": pause,
        "hazards": hazards,
        "review": reasons,
        "footprint": box if not reasons else None,
        "motion_authorized": False,
    }


def replay(movie, rows, signature, detector, start, end, excluded):
    tracks = [Track(), Track()]
    prev_id = prev_digest = shape = None
    ready = start
    for tick, raw, frame, gap in samples(rows, excluded):
        if tick < start or (end is not None and tick >= end):
            continue
        begin = CLOCK()
        reason = None
        if not frame or frame.ns < start:
            reason = "no_frame"
        elif gap:
            reason = "gap"
        elif tick - frame.ns > MAX_AGE:
            reason = "stale"
        elif frame.id == prev_id:
            reason = "duplicate"
        else:
            movie.seek(frame.offset)
            img = decode(movie.read(frame.length))
            if img.size > 3 * 1920 * 1080 or shape and shape != img.shape:
                raise ValueError("frame size changed or too large")
            shape = img.shape
            digest = hashlib.sha256(img).digest()
            if digest == prev_digest:
                reason = "frozen"
            prev_digest = digest
        prev_id = frame.id if frame else None
        if reason:
            variants = [hold(reason), hold(reason)]
        else:
            detections, problem = detector.infer(img)
            patches = candidates(img)
            variants = [
                decision(img, patches, s, t, detections, problem)
                for s, t in zip((signature, None), tracks)
            ]
        elapsed = CLOCK() - begin
        ready = max(ready, tick) + elapsed
        age = ready - frame.ns if frame else None
        if age is not None and age > MAX_AGE and not reason:
            reason = "expired"
            for d in variants:
                d.update(track=0, pause=False, footprint=None)
                d["review"].append(reason)
        if reason:
            tracks = [Track(), Track()]
        yield {
            "tick_ns": tick,
            "latest": raw.id,
            "frame": prev_id,
            "receipt_ns": frame.ns if frame else None,
            "decision_ns": ready,
            "age_ns": age,
            "processing_ns": elapsed,
            "invalid": reason,
            "photo": variants[0],
            "ablated": variants[1],
            "motion_authorized": False,
        }


def finish(f, reason):
    print(
        json.dumps(dict(end=reason, later_states="unknown", **hold(reason))),
        file=f,
        flush=True,
    )


def run(args):
    launch = CLOCK()
    start = args.start * NS
    end = args.end * NS if args.end is not None else None
    if start < 0 or end is not None and start >= end:
        raise ValueError("window")
    with run_dir(args.out) as root, (root / "events.jsonl").open("x") as out:
        try:
            excluded = set()
            if args.labels:
                from score import labels

                excluded = {l.id for l in labels(args.labels) if l.role != "check"}
            with regular(args.photo, 16 * MB) as photo:
                sig = reference(decode(photo.read(16 * MB), 16 * MB), args.crop)
            detector = Detector(args.model)
            cfg = {
                "start_ns": start,
                "end_ns": end,
                "step_ns": STEP,
                "max_age_ns": MAX_AGE,
                "crop": args.crop,
                "revision": revision(),
                "python": sys.version.split()[0],
                "opencv": cv.__version__,
                "numpy": np.__version__,
                "cpu_threads": cv.getNumThreads(),
                "model_sha256": SHA if not detector.problem else None,
                "model_problem": detector.problem,
                "excluded": sorted(excluded),
            }
            write_json(root / "settings.json", cfg)
            with (
                regular(args.movie, 64 * 1024 * MB) as movie,
                regular(args.index, 64 * MB) as idx,
            ):
                rows = index(idx, os.fstat(movie.fileno()).st_size)
                startup = CLOCK() - launch
                count = 0
                for event in replay(movie, rows, sig, detector, start, end, excluded):
                    print(json.dumps(event, allow_nan=False), file=out, flush=True)
                    count += 1
                if not count:
                    raise ValueError("empty window")
            finish(
                out,
                "window_end"
                if end and event["tick_ns"] + STEP >= end
                else "interruption",
            )
            write_json(
                root / "timing.json",
                {"startup_ns": startup, "total_ns": CLOCK() - launch, "samples": count},
            )
        except (Exception, KeyboardInterrupt):
            finish(out, "invalid_or_incomplete")
            raise


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("movie", "index", "photo", "out"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--model")
    p.add_argument("--crop", nargs=4, type=int)
    p.add_argument(
        "--labels", help="exclude prior train and background IDs for comparison"
    )
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int)
    try:
        run(p.parse_args())
    except (OSError, ValueError, cv.error, KeyboardInterrupt):
        sys.exit("Invalid or interrupted run. Hold. Use a new output directory.")


if __name__ == "__main__":
    cli()
