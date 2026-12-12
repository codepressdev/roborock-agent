"""Reconcile one sealed review window against the unchanged photo floor rules."""

import json
from contextlib import nullcontext

import review_labels as labels
import review_packet as packet
from floor_evidence import assess, key
from floor_metrics import Metrics, localized
from hazards import SHA
from localio import MB, STEP, decode, index, regular, samples, write_json
from review_packet import WINDOWS, read, require


def frames(paths, plan, excluded, window, version):
    """Index everything, decode only evaluated images of the selected window."""
    start, stop = WINDOWS[window]
    ticks = [i for clip in plan["windows"][window]["clips"] for i in clip]
    require(sorted(ticks) == list(range(start + int(start > 0), stop)))
    numbers = {i: n for n, i in enumerate(ticks, 1)}
    log = packet.events(paths[window + ".events"])
    shape = None
    with (
        regular(paths["movie"], 64 * 1024 * MB) as movie,
        regular(paths["index"], 64 * MB) as idx,
    ):
        rows = index(idx, paths["movie"].stat().st_size)
        for tick, raw, frame, gap in samples(rows, excluded):
            i = tick // STEP
            if not start <= i < stop:
                continue
            event = next(log)
            selection = {
                "tick_ns": tick,
                "latest": raw.id,
                "frame": frame.id,
                "receipt_ns": frame.ns,
            }
            require(not gap and selection == plan["selected"][i])
            require(all(event[k] == v for k, v in selection.items()))
            photo = event["photo"]
            require(not event["motion_authorized"] and not photo["motion_authorized"])
            require(photo["footprint"] is None)
            if i == 600:
                require(frame.ns < start * STEP and event["invalid"] == "no_frame")
                require(photo["hazards"] is None)
                continue
            require(frame.ns >= start * STEP and event["invalid"] is None)
            movie.seek(frame.offset)
            img = decode(movie.read(frame.length))
            require(img.size <= 3 * 1920 * 1080 and shape in (None, img.shape))
            shape = img.shape
            sample = {
                "version": version,
                "window": window,
                "number": numbers[i],
                "tick_ns": tick,
                "frame": frame.id,
                "receipt_ns": frame.ns,
                "width": shape[1],
                "height": shape[0],
            }
            yield sample, img, photo
    require(next(log)["end"] == ("interruption" if start else "window_end"))
    require(next(log, None) is None)


def reconcile(stream, settings, counts, file):
    for sample, img, photo in stream:
        saved = photo["hazards"]
        problem = saved["model_problem"]
        require(problem or settings["model_sha256"] == SHA)
        result = assess(sample, img, photo["target"], saved["model"], problem, saved)
        require(set(saved["reasons"]).issubset(photo["review"]))
        counts["evaluated"] += 1
        counts["parity"] += 1
        counts["geometry_vetoes"] += int(saved["geometry_conflict"])
        counts["model_problems"] += int(bool(problem))
        print(json.dumps(result, allow_nan=False), file=file)
    expected = counts["ticks"] - counts["boundary"]
    require(counts["evaluated"] == counts["geometry_vetoes"] == expected)


def score_window(stream, rows, truth, fixed_file):
    # Only after full parity. Fixed bounds define a separate scoring probe.
    # No class, material, coverage or conflict judgment enters assess().
    actual, fixed = Metrics(), Metrics()
    previous = None
    for (sample, img, photo), result in zip(stream, rows, strict=True):
        require(sample == result["sample"])
        label = truth[key(sample)] if truth else None
        probes = {"actual": (actual, result)}
        if label:
            h = photo["hazards"]
            probe = assess(sample, img, label["box"], h["model"], h["model_problem"])
            print(json.dumps(probe, allow_nan=False), file=fixed_file)
            probes["fixed"] = fixed, probe
        states = {k: metrics.sample(p, label) for k, (metrics, p) in probes.items()}
        hit = localized(photo["target"], label)
        dry = bool(label and label["dry"] == "yes" and label["possible_liquid"] == "no")
        if previous:
            last, old_states, old_hit, old_dry, old_probes = previous
            stable = photo["track"] >= 2 and last["track"] >= 1
            for k, (metrics, p) in probes.items():
                raw = stable and old_probes[k][1]["eligible"] and p["eligible"]
                metrics.pair(
                    [old_states[k], states[k]],
                    stable and hit and old_hit,
                    dry and old_dry,
                    raw,
                    bool(photo["footprint"]),
                )
        previous = photo, states, hit, dry, probes
    return {"actual": actual.report(), "fixed": fixed.report()}


def audit(inputs, audit, window, out, labels_dir=None):
    folder = packet.checked(audit)
    with packet.output(out) as root, packet.sources(inputs) as (paths, stamp):
        token = packet.verify_run(folder, labels.AUDIT_FILES)
        plan = read(folder / "plan.json")
        require(plan["version"] == packet.VERSION and plan["inputs"] == stamp)
        _, excluded, selected = packet.selection(paths)
        require(plan["selected"] == selected)
        require(read(folder / "exclusions.json") == excluded)
        version = packet.VERSION + "-" + token

        def stream():
            return frames(paths, plan, excluded, window, version)

        start, stop = WINDOWS[window]
        counts = {
            "selections": len(selected),
            "substitutions": sum(s["frame"] != s["latest"] for s in selected),
            "buffer": WINDOWS["return"][0] - WINDOWS["prefix"][1],
            "ticks": stop - start,
            "boundary": int(start > 0),
            "evaluated": 0,
            "parity": 0,
            "geometry_vetoes": 0,
            "model_problems": 0,
            "outlines": 0,
            "authorized": 0,
        }
        saved = root / "actual.jsonl"
        with saved.open("x") as f:
            reconcile(stream(), read(paths[window + ".settings"]), counts, f)
        truth = labels.read_labels(labels_dir, window) if labels_dir else None
        with (root / "fixed.jsonl").open("x") if truth else nullcontext() as f:
            scores = score_window(stream(), packet.events(saved), truth, f)
        require(packet.verify_run(folder, labels.AUDIT_FILES) == token)
        write_json(root / "counts.json", counts)
        write_json(root / "scores.json", scores)
        packet.seal(root)
    return counts


def main():
    parser = packet.Parser(description=__doc__)
    for name in ("inputs", "audit", "out"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--window", choices=WINDOWS, required=True)
    parser.add_argument("--labels", dest="labels_dir")
    return audit(**vars(parser.parse_args()))


if __name__ == "__main__":
    packet.cli(main)
