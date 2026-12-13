"""Opt-in, source-local development replay. Only the aggregate is shareable."""

import hashlib
import json

import floor_evidence
import floor_policy as policy
import floor_support
import guidance_score
import hazards
import replay
import review_labels
import review_packet as audit
import target_compare as compare
import train_debris
from localio import MB, STEP, cv, decode, regular, write_json
from review_packet import WINDOWS, checked, read, require
from target import center
from target_tracking import SEED, Matcher, Reference

VERSION = guidance_score.VERSION
METHOD = guidance_score.PRIMARY
CLOCK = replay.CLOCK


def bounded(box, sample):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return False
    x, y, r, b = box
    return (
        all(type(v) is int for v in box)
        and 4 <= x < r <= sample["width"] - 4
        and 4 <= y < b <= sample["height"] - 4
    )


def candidate(result):
    """Score isolation before review, without assuming any floor compatibility."""
    raw = result["raw"]
    if not raw or not raw["regions"]:
        return None
    # Use the maximum of each class across the entire image to veto mixtures.
    peaks = policy.Prediction(*(raw["peaks"][k]["score"] for k in ("loose", "mark")))
    # This is a confidence test only. Compatibility is checked separately.
    mode = peaks.candidate("hard")
    if not result["target"]:
        return "none" if mode == "none" and result["reason"] == "no_match" else None
    if mode in ("vacuum", "mop"):
        matched = next(p for p in result["proposals"] if p["rank"] == result["rank"])
        require(matched["box"] == result["target"])
        local = policy.Prediction(matched["loose"], matched["mark"])
        if local.candidate("hard") == mode:
            return mode
    return None


def _has_candidate(result):
    if result["target"] is not None:
        return True
    raw = result.get("raw")
    if not raw:
        return False
    if raw.get("hold"):
        return True
    peaks = raw.get("peaks") or {}
    return any(p.get("positive") for p in peaks.values())


def _skipped_floor(sample):
    return {
        "sample": sample,
        "target": None,
        "regions": [],
        "model_problem": None,
        "supported": True,
        "conflict": False,
        "reasons": ["no_match", "hazard_skipped"],
        "eligible": False,
        "hazard_skipped": True,
    }


def observe(
    image,
    sample,
    matcher,
    detector,
    prior,
    watch=None,
    lazy_hazard=False,
    floor_v2=False,
):
    """`watch`, if given, has mark() and lap(stage) for an optional stage profile.

    When `lazy_hazard=True`, the candidate mess detector runs first; if no
    candidate slot fires and no liquid hold triggers, the obstacle detector and
    floor checks are skipped (`hazard_skipped=True`, `hazard_model` = 0 ms).
    When `floor_v2=True`, floor checks use `floor_support.assess_v2`.
    """
    result = matcher.match(image)
    box = result["target"]
    if box is not None and (not result["track"] or not bounded(box, sample)):
        matcher.reset()
        result.update(target=None, track=0, pause=False, reason="partial")
    if watch:
        watch.mark()
    skip_hazard = bool(lazy_hazard) and not _has_candidate(result)
    if skip_hazard:
        if watch:
            watch.costs["hazard_model"] += 0
            watch.costs["floor"] += 0
        floor = _skipped_floor(sample)
    else:
        objects, problem = detector.infer(image)
        if watch:
            watch.lap("hazard_model")
        if floor_v2:
            floor = floor_support.assess_v2(
                sample, image, result["target"], objects, problem
            )
        else:
            initial = floor_evidence.assess(
                sample, image, result["target"], objects, problem
            )
            floor = floor_support.with_small_objects(image, initial)
        if watch:
            watch.lap("floor")
    if result["raw"]:
        for row in result["raw"]["regions"]:
            prediction = policy.Prediction(row["loose"], row["mark"]).raw()
            row["labels"] = {k: value["label"] for k, value in prediction.items()}
    mode = candidate(result)
    clear = floor["eligible"] or (mode == "none" and floor["reasons"] == ["no_match"])
    # A fresh track may start a new streak, never extend the previous one.
    pair = bool(
        prior
        and clear
        and mode
        and mode == prior["candidate"]
        and (mode == "none" or result["track"] == prior["track"] + 1 >= 2)
    )
    decision = dict(
        **result,
        floor=floor,
        candidate=mode if clear else None,
        raw_mode=mode if pair else None,
        raw_box=result["target"] if pair else None,
    )
    if lazy_hazard:
        decision["hazard_skipped"] = skip_hazard
    if watch:
        watch.lap("decision")
    return decision


def sequence(rows, window, numbers, version, matcher, detector):
    """One uninterrupted diagnostic pass. Only first_onset suggests a pause."""
    start = ready = WINDOWS[window][0] * STEP
    previous_tick = None
    previous = pixels = shape = prior = None
    seen = False
    matcher.reset()
    for key, frame, gap, movie in rows:
        begin = CLOCK()
        tick, receipt = key["tick_ns"], key["receipt_ns"]
        backlog = max(0, ready - tick)
        invalid = None
        result = {
            "target": None,
            "track": 0,
            "pause": False,
            "rank": None,
            "proposals": None,
            "raw": None,
            "reason": None,
            "floor": None,
            "displacement": None,
        }
        if not frame or receipt < start:
            invalid = "no_frame"
        elif gap or (previous_tick is not None and tick - previous_tick != STEP):
            invalid = "gap"
        elif not 0 <= tick - receipt <= replay.MAX_AGE:
            invalid = "stale"
        elif previous is not None and frame.id <= previous:
            invalid = "duplicate"
        else:
            require(frame.ns == receipt and frame.id == key["frame"])
            movie.seek(frame.offset)
            try:
                image = decode(movie.read(frame.length))
            except (ValueError, cv.error):
                invalid = "decode"
            else:
                require(image.size <= 3 * 2073600 and shape in (None, image.shape))
                shape = image.shape
                digest = hashlib.sha256(image).digest()
                if digest == pixels:
                    invalid = "frozen"
                else:
                    sample = {
                        "version": version,
                        "window": window,
                        "number": numbers[tick],
                        "tick_ns": tick,
                        "receipt_ns": receipt,
                        "frame": frame.id,
                        "width": shape[1],
                        "height": shape[0],
                    }
                    result = observe(image, sample, matcher, detector, prior)
                pixels = digest
        previous_tick = tick
        previous = frame.id if frame else None
        elapsed = CLOCK() - begin
        ready = tick + backlog + elapsed
        age = ready - receipt if frame else None
        if not invalid and age > replay.MAX_AGE:
            invalid = "expired"
        if invalid:
            matcher.reset()
            result.update(
                target=None,
                track=0,
                pause=False,
                rank=None,
                candidate=None,
                raw_box=None,
                raw_mode=None,
                floor=None,
            )
        prior = result if result["candidate"] else None
        first = result["pause"] and not seen
        seen |= first
        box = result["target"]
        yield dict(
            **key,
            **result,
            version=VERSION,
            method=METHOD,
            window=window,
            first_onset=first,
            motion_authorized=False,
            invalid=invalid,
            processing_ns=elapsed,
            backlog_ns=backlog,
            decision_ns=ready,
            age_ns=age,
            width=shape[1] if shape else None,
            height=shape[0] if shape else None,
            position=center(box) if box else None,
            uncertainty_box=box,
        )


def run_window(
    root, paths, selected, excluded, plan, version, window, ref, model, detector
):
    numbers = {
        i * STEP: n
        for n, i in enumerate(
            (i for clip in plan["windows"][window]["clips"] for i in clip), 1
        )
    }
    cv.setRNGSeed(SEED)
    matcher = Matcher(METHOD, ref, model)
    rows = compare.frame_rows(paths, set(excluded), window, selected)
    begin = CLOCK()
    try:
        events = list(sequence(rows, window, numbers, version, matcher, detector))
    finally:
        rows.close()
    elapsed = CLOCK() - begin
    start, stop = WINDOWS[window]
    first = None
    with (root / (window + ".jsonl")).open("x") as out:
        for e, key in zip(events, selected[start:stop], strict=True):
            require(all(e[k] == v for k, v in key.items()))
            require((e["invalid"] == "no_frame") == (e["tick_ns"] == 600 * STEP))
            if e["first_onset"]:
                require(first is None and e["track"] == 2)
                first = e
            print(json.dumps(e, allow_nan=False), file=out)
        end = "window_end" if window == "prefix" else "interruption"
        replay.finish(out, end)
    # A stopped view is the causal prefix of this same immutable trace.
    with (root / (window + "-first.jsonl")).open("x") as out:
        if first:
            print(json.dumps(first, allow_nan=False), file=out)
        replay.finish(out, "interruption" if first else end)
    return events[int(start > 0) :], elapsed


def run(
    inputs,
    audit_dir,
    model,
    pin,
    detector,
    out,
    audit_inputs=None,
    prefix_labels=None,
    return_labels=None,
):
    train_debris.cpu()
    labels = {"prefix": prefix_labels, "return": return_labels}
    original = checked(audit_inputs or inputs)
    audit_dir = checked(audit_dir)
    detector = checked(detector)
    with audit.output(out) as root, audit.sources(inputs) as (paths, stamp):
        spec = read(checked(inputs))
        roles = {"movie", "index", "labels", "history", "photo"} | {
            w + "." + k for w in WINDOWS for k in (*audit.FILES, "report")
        }
        require(set(spec) == roles)
        require(
            read(original) in (spec, {k: v for k, v in spec.items() if k != "photo"})
        )
        audit_pin = audit.verify_run(audit_dir, review_labels.AUDIT_FILES)
        plan = read(audit_dir / "plan.json")
        labs, excluded, selected = audit.selection(paths)
        require(plan["inputs"] == audit.digest(original, MB))
        require(plan["version"] == audit.VERSION and plan["selected"] == selected)
        require(read(audit_dir / "exclusions.json") == excluded)
        crop = read(paths["prefix.settings"])["crop"]
        for w in WINDOWS:
            cfg = read(paths[w + ".settings"])
            require(cfg["crop"] == crop and cfg["max_age_ns"] == replay.MAX_AGE)
            onsets, _ = audit.check_window(paths, w, selected, excluded)
            require(plan["windows"][w] == audit.batches(w, labs, onsets))

        begin = CLOCK()
        with regular(paths["photo"], 16 * MB) as f:
            ref = Reference.build(decode(f.read(), 16 * MB), crop)
        classifier = compare.checkpoint(model, pin)
        require(classifier and classifier.thresholds == policy.THRESHOLDS)
        startup = (CLOCK() - begin) / 1e6

        def freeze():
            require(audit.digest(original, MB) == plan["inputs"])
            require(audit.digest(detector, 40 * MB) == hazards.SHA)
            settings = compare.frozen(stamp, classifier, pin, crop, audit_dir, labels)
            require(settings["audit"] == audit_pin)
            return dict(
                settings, experiment=VERSION, method=METHOD, detector=hazards.SHA
            )

        lock = freeze()
        write_json(root / "settings.json", lock)
        streams = {}
        for w in WINDOWS:
            require(freeze() == lock)
            begin = CLOCK()
            network = hazards.Detector(detector)
            require(network.problem is None)
            startup += (CLOCK() - begin) / 1e6
            streams[w] = run_window(
                root,
                paths,
                selected,
                excluded,
                plan,
                audit.VERSION + "-" + audit_pin,
                w,
                ref,
                classifier,
                network,
            )
        tables = {}
        for w, (events, elapsed) in streams.items():
            dimensions = next((e["width"], e["height"]) for e in events if e["width"])
            exact = compare.exact_labels(w, labels[w], audit_dir, selected, dimensions)
            saved = compare.comparators(paths, w, selected)
            with (root / (w + "-review.jsonl")).open("x") as log:
                tables[w] = guidance_score.window_report(
                    w,
                    events,
                    elapsed,
                    saved,
                    labs,
                    read(paths[w + ".report"])["last_visible_s"],
                    exact,
                    log,
                )
                replay.finish(log, "window_end" if w == "prefix" else "interruption")
        require(freeze() == lock and compare.checkpoint(model, pin) is not None)
        result = guidance_score.aggregate(tables, startup, train_debris.rss())
        write_json(root / "aggregate.json", result)
        audit.seal(root)
    return result


def main():
    parser = audit.Parser(description=__doc__)
    for key in ("inputs", "model", "pin", "detector", "out"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--audit", dest="audit_dir", required=True)
    for key in ("audit-inputs", "prefix-labels", "return-labels"):
        parser.add_argument("--" + key)
    report = run(**vars(parser.parse_args()))
    return {k: report[k] for k in ("version", "evaluated", "gates")}


if __name__ == "__main__":
    audit.cli(main)
