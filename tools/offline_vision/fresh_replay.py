"""Receipt-clock replay. No labels or saved predictions enter inference."""

import hashlib
import time
from collections import Counter

import family_pack
import fresh_real
import guidance_replay
import guidance_score as score
import hazards
import replay
import review_labels
import review_packet as audit
import target_compare as compare
import target_metrics
import train_debris
from fresh_match import TimedMatcher
from localio import MB, NS, STEP, cv, decode, np, regular
from review_packet import WINDOWS, checked, read, require
from target_tracking import SEED, Reference

CLOCK = time.perf_counter_ns
STAGES = ("decode", "proposal", "scoring", "tracking", "hazard", "total")


def sequence(
    rows,
    window,
    numbers,
    version,
    matcher,
    detector,
    skip,
    lazy_hazard=False,
    floor_v2=False,
):
    start = ready = WINDOWS[window][0] * STEP
    previous = pixels = shape = prior = last_tick = last_receipt = None
    matcher.reset()
    for key, frame, gap, movie in rows:
        begin = CLOCK()
        tick, receipt = key["tick_ns"], key["receipt_ns"]
        backlog = max(0, ready - tick)
        invalid = None
        costs = Counter()
        result = dict(
            target=None,
            track=0,
            pause=False,
            rank=None,
            reason=None,
            proposals=None,
            raw=None,
            floor=None,
            displacement=None,
        )
        if lazy_hazard:
            result["hazard_skipped"] = False
        if not frame or receipt < start:
            invalid = "no_frame"
        elif gap or (last_tick is not None and tick - last_tick != STEP):
            invalid = "gap"
        elif not 0 <= tick - receipt <= replay.MAX_AGE:
            invalid = "stale"
        elif previous is not None and (frame.id <= previous or receipt <= last_receipt):
            invalid = "duplicate"
        elif skip and tick + backlog - receipt > replay.MAX_AGE:
            invalid = "skip"
        else:
            require(frame.ns == receipt and frame.id == key["frame"])
            try:
                movie.seek(frame.offset)
                image = decode(movie.read(frame.length))
                require(image.size <= 3 * 2073600 and shape in (None, image.shape))
                shape = image.shape
                digest = hashlib.sha256(image).digest()
                if pixels == digest:
                    invalid = "frozen"
                pixels = digest
            except (cv.error, ValueError, OSError):
                invalid = "decode"
            decoded = CLOCK()
            costs["decode"] = decoded - begin
            if not invalid:
                sample = dict(
                    version=version,
                    window=window,
                    number=numbers[tick],
                    tick_ns=tick,
                    receipt_ns=receipt,
                    frame=frame.id,
                    width=shape[1],
                    height=shape[0],
                )
                watch = fresh_real.Watch(costs, CLOCK)
                try:
                    result = guidance_replay.observe(
                        image,
                        sample,
                        matcher,
                        detector,
                        prior,
                        watch,
                        lazy_hazard=lazy_hazard,
                        floor_v2=floor_v2,
                    )
                    if result["floor"]["model_problem"]:
                        invalid = "failure"
                except (cv.error, ValueError, ArithmeticError):
                    invalid = "failure"
                costs.update(matcher.costs)
                spent = sum(
                    matcher.costs.get(k, 0) for k in ("proposal", "scoring", "tracking")
                )
                costs["hazard"] = CLOCK() - decoded - spent
        last_tick, last_receipt = tick, receipt
        previous = frame.id if frame else None
        elapsed = CLOCK() - begin
        costs["total"] = elapsed
        ready = tick + backlog + elapsed
        age = ready - receipt if frame else None
        if not invalid and age > replay.MAX_AGE:
            invalid = "expired"
        # Diagnostic only: the decision computed before expiry was applied.
        pre = (
            dict(target=result["target"], track=result["track"])
            if invalid == "expired"
            else None
        )
        if invalid:
            matcher.reset()
            result.update(
                target=None,
                track=0,
                pause=False,
                rank=None,
                floor=None,
                candidate=None,
                raw_mode=None,
                raw_box=None,
            )
        prior = result if result["candidate"] else None
        yield dict(
            **key,
            **result,
            window=window,
            version=score.VERSION,
            method=score.PRIMARY,
            motion_authorized=False,
            invalid=invalid,
            pre_expiry=pre,
            processing_ns=elapsed,
            backlog_ns=backlog,
            decision_ns=ready,
            age_ns=age,
            costs=costs,
            width=shape[1] if shape else None,
            height=shape[0] if shape else None,
        )


def timing(events, elapsed):
    def percentiles(values):
        a, b = np.percentile(values, [50, 95]) / 1e6
        return dict(p50=float(a), p95=float(b))

    return dict(
        ticks=len(events),
        throughput=len(events) * NS / elapsed,
        stages_ms={k: percentiles([e["costs"][k] for e in events]) for k in STAGES},
        backlog_ms=percentiles([e["backlog_ns"] for e in events]),
        backlog_ticks=sum(e["backlog_ns"] > 0 for e in events),
        max_backlog_ms=max(e["backlog_ns"] for e in events) / 1e6,
        invalid=Counter(e["invalid"] for e in events if e["invalid"]),
    )


def summarize(events, window, labs, last, exact, elapsed, saved):
    table = {}
    for name, stream in {**saved, score.PRIMARY: events}.items():
        rows = (
            stream
            if name == score.PRIMARY
            else [
                dict(e, window=window, method=name, reason=None)
                for e in stream[int(window == "return") :]
            ]
        )
        for e, ref in zip(rows, events, strict=True):
            require(all(e[k] == ref[k] for k in compare.KEY))
        report = target_metrics.summarize(
            rows,
            window,
            name,
            labs,
            last,
            exact,
            elapsed if name == score.PRIMARY else None,
            score.Discard(),
        )
        table[name] = {}
        for kind in ("proxy", "exact"):
            data = report[kind]
            first = data["first"]
            table[name][kind] = dict(
                score.identity(data),
                losses=data["losses"],
                unscored=int(bool(first and first["outcome"] == "unknown"))
                + data["later"]["unknown"],
            )
        if name == score.PRIMARY:
            material = report["materials"]
            clearance, modes = score.clearance(events, exact, score.Discard())
            require(clearance["authorized"] == 0)
            modes.update({k: material[k] for k in ("classes", "raw", "confusion")})
            modes["timely_mark"] = sum(
                bool(e["raw"] and e["raw"]["peaks"]["mark"]["positive"])
                for e in events
                if not e["invalid"]
            )
            table.update(clearance=clearance, modes=modes, evaluated=len(events))
            # Attribute the sparse checks separately from other visible labels.
            checks = [l for l in labs if l.role == "check"]
            detail = target_metrics.summarize(
                rows, window, name, checks, last, {}, elapsed, score.Discard()
            )["proxy"]
            require(
                detail["positives"] == detail["checks"] == report["proxy"]["checks"]
            )
            table["check_losses"] = detail["losses"]
    return table


def run_window(
    paths,
    selected,
    excluded,
    plan,
    version,
    window,
    ref,
    detector,
    arm,
    model,
    skip,
    labs,
    audit_dir,
    labels,
    probe=None,
    lazy_hazard=False,
    floor_v2=False,
    hazard_spec=None,
):
    numbers = {
        i * STEP: n
        for n, i in enumerate(
            (i for clip in plan["windows"][window]["clips"] for i in clip), 1
        )
    }
    setup = CLOCK()
    cv.setRNGSeed(SEED)
    if fresh_real.is_detector(model):
        matcher = fresh_real.DetectorMatcher(model, ref)
    else:
        matcher = TimedMatcher(arm, model, ref)
    if hazard_spec is not None:
        h_model, h_path, h_pin = hazard_spec
        network = hazards.fast_detector(h_path, pin=h_pin, model=h_model)
    else:
        network = hazards.Detector(detector)
    require(network.problem is None)
    if probe is not None:
        threads = fresh_real.single_thread()
    startup = CLOCK() - setup
    rows = compare.frame_rows(paths, set(excluded), window, selected)
    begin = CLOCK()
    try:
        events = list(
            sequence(
                rows,
                window,
                numbers,
                version,
                matcher,
                network,
                skip,
                lazy_hazard=lazy_hazard,
                floor_v2=floor_v2,
            )
        )
    finally:
        rows.close()
    elapsed = CLOCK() - begin
    start, stop = WINDOWS[window]
    require(len(events) == stop - start)
    require(
        all(
            (e["invalid"] == "no_frame") == (e["tick_ns"] == 600 * STEP) for e in events
        )
    )
    dims = next((e["width"], e["height"]) for e in events if e["width"])
    exact = compare.exact_labels(window, labels, audit_dir, selected, dims)
    table = summarize(
        events[int(start > 0) :],
        window,
        labs,
        read(paths[window + ".report"])["last_visible_s"],
        exact,
        elapsed,
        compare.comparators(paths, window, selected),
    )
    table["timing"] = timing(events, elapsed)
    if probe is not None:
        keys = (
            "tick_ns",
            "invalid",
            "reason",
            "target",
            "track",
            "floor",
            "pre_expiry",
            "age_ns",
            "costs",
            "motion_authorized",
        )
        if lazy_hazard:
            keys = (*keys, "hazard_skipped")
        probe.update(
            startup_ns=startup,
            threads=threads,
            labs=labs,
            events=[
                {k: e[k] for k in keys}
                for e in events[int(start > 0) :]
            ],
        )
    return (
        table,
        [{k: e[k] for k in ("costs", "invalid", "backlog_ns")} for e in events],
        elapsed,
    )


def run(root, args, arms, real=None):
    """`real` is the real-1 arm status. Then every run also gets a real-1 entry."""
    if real is not None:
        fresh_real.single_thread()
    original = checked(args.audit_inputs or args.inputs)
    audit_dir = checked(args.audit)
    labels = {w: getattr(args, w + "_labels") for w in WINDOWS}
    with audit.sources(args.inputs) as (paths, stamp):
        spec = read(checked(args.inputs))
        roles = {"movie", "index", "labels", "history", "photo"} | {
            w + "." + k for w in WINDOWS for k in (*audit.FILES, "report")
        }
        require(set(spec) == roles)
        require(
            read(original) in (spec, {k: v for k, v in spec.items() if k != "photo"})
        )
        pin = audit.verify_run(audit_dir, review_labels.AUDIT_FILES)
        plan = read(audit_dir / "plan.json")
        labs, excluded, selected = audit.selection(paths)
        require(plan["version"] == audit.VERSION and plan["selected"] == selected)
        require(
            len(selected) == 979 and read(audit_dir / "exclusions.json") == excluded
        )
        crop = read(paths["prefix.settings"])["crop"]
        for w in WINDOWS:
            cfg = read(paths[w + ".settings"])
            require(cfg["crop"] == crop and cfg["max_age_ns"] == replay.MAX_AGE)
            onsets, _ = audit.check_window(paths, w, selected, excluded)
            require(plan["windows"][w] == audit.batches(w, labs, onsets))

        def freeze():
            require(audit.digest(original, MB) == plan["inputs"])
            lock = compare.frozen(
                stamp, arms["fixed23"], args.pin, crop, audit_dir, labels
            )
            require(lock["audit"] == pin)
            return lock

        lock = freeze()
        audit.write_json(root / "bindings.json", lock)
        with regular(paths["photo"], 16 * MB) as f:
            ref = Reference.build(decode(f.read(), 16 * MB), crop)
        runs = []
        entries = []
        partials = {}
        order = [(k, skip) for k in arms for skip in (False, True)]
        lazy_hazard = bool(getattr(args, "lazy_hazard", False))
        floor_v2 = bool(getattr(args, "floor_v2", False))
        hazard_spec = getattr(args, "fast_hazard", None)
        for repeat, pairs in enumerate((order, reversed(order)), 1):
            for arm, skip in pairs:
                probes = {w: {} for w in WINDOWS} if real is not None else {}
                extra = {w: {"probe": probes[w]} for w in probes}
                measurements = {
                    w: run_window(
                        paths,
                        selected,
                        excluded,
                        plan,
                        audit.VERSION + "-" + pin,
                        w,
                        ref,
                        args.detector,
                        arm,
                        arms[arm],
                        skip,
                        labs,
                        audit_dir,
                        labels[w],
                        lazy_hazard=lazy_hazard,
                        floor_v2=floor_v2,
                        hazard_spec=hazard_spec,
                        **extra.get(w, {}),
                    )
                    for w in WINDOWS
                }
                tables = {w: v[0] for w, v in measurements.items()}
                total = timing(
                    [e for _, rows, _ in measurements.values() for e in rows],
                    sum(t for _, _, t in measurements.values()),
                )
                require(sum(t["evaluated"] for t in tables.values()) == 878)
                require(tables["return"][score.PRIMARY]["proxy"]["checks"] == 3)
                runs.append(
                    dict(
                        arm=arm,
                        schedule="skip" if skip else "sequential",
                        repeat=repeat,
                        windows=tables,
                        timing=total,
                        gates=score.gates(tables),
                    )
                )
                if fresh_real.is_detector(arms[arm]):
                    runs[-1]["version"] = fresh_real.VERSION
                path = root / f"partial-{len(runs):02}.json"
                partials[path] = family_pack.save_manifest(path, runs[-1])
                if real is not None:
                    entries.append(
                        fresh_real.summarize(runs[-1], probes, train_debris.rss())
                    )
                    path = root / f"partial-{len(runs):02}-real.json"
                    partials[path] = family_pack.save_manifest(path, entries[-1])
        for path, digest in partials.items():
            family_pack.read(path, digest)
        require(lock == freeze())
    for item in runs:
        baseline = next(
            r
            for r in runs
            if r["arm"] == "fixed23"
            and r["schedule"] == "sequential"
            and r["repeat"] == item["repeat"]
        )
        item["vs_sequential23"] = improvement(item, baseline)
    result = dict(
        selections=len(selected),
        eligible=878,
        substitutions=5,
        buffer=100,
        pre_window=1,
        runs=runs,
    )
    if real is not None:
        for item, entry in zip(runs, entries, strict=True):
            entry["vs_sequential23"] = item["vs_sequential23"]
        result["real"] = dict(
            version=fresh_real.VERSION,
            limit_ms=replay.MAX_AGE / 1e6,
            threads=dict(setting=fresh_real.THREADS, opencl=False),
            arms=real,
            outcomes=list(fresh_real.OUTCOMES),
            stages=[*fresh_real.STAGES, "total"],
            caveats=fresh_real.CAVEATS,
            motion_authorized=False,
            runs=entries,
        )
    return result


def improvement(item, baseline):
    tables, control = item["windows"], baseline["windows"]

    def hits(t, w):
        return t[w][score.PRIMARY]["proxy"]["check_hits"]

    checks = dict(
        more_return_hits=hits(tables, "return") > hits(control, "return"),
        prefix_preserved=hits(tables, "prefix") >= hits(control, "prefix"),
    )
    for w, t in tables.items():
        proposed = t[score.PRIMARY]
        saved = control[w][score.PRIMARY]
        checks[w + "_first_preserved"] = (
            not saved["proxy"]["localized"] or proposed["proxy"]["localized"]
        )
        exact = proposed["exact"]
        checks[w + "_false_onsets"] = (
            exact["false_onsets"] <= saved["exact"]["false_onsets"]
            if exact["negative_s"]
            else None
        )
    for k in ("target", "clearance"):
        status = item["gates"][k]["status"]
        checks[k] = None if status == "unverified" else status == "met"
    return score.gate(checks)
