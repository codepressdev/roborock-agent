"""Post-replay accounting. Never feed judgments or previous decisions to a matcher."""

import json
import math
from collections import Counter

import debris_model
import review_labels
import score
from localio import NS, STEP, np
from review_packet import WINDOWS, require
from target import center
from target_tracking import METHODS, overlap


def inside(point, box):
    return bool(
        point and box and box[0] <= point[0] < box[2] and box[1] <= point[1] < box[3]
    )


def median(values):
    return float(np.median(values)) if values else None


def timing(events, name, elapsed):
    if name == "history":
        return {"clock": "saved_tick_only", "compute": None}
    measured = (
        [e["processing_ns"] / 1e6 for e in events if e["proposals"] is not None]
        if name in METHODS
        else [e["processing_ns"] / 1e6 for e in events]
    )
    warm = measured[1:]
    queue = [e["backlog_ns"] / 1e6 for e in events]
    return {
        "clock": "separate_cpu" if elapsed else "shared_saved_replay",
        "cold_ms": measured[0] if measured else None,
        "warm_n": len(warm),
        "median_ms": median(warm),
        "p95_ms": float(np.percentile(warm, 95)) if warm else None,
        "evaluated_per_s": len(events) * NS / elapsed if elapsed else None,
        "backlog_ticks": sum(v > 0 for v in queue),
        "max_backlog_ms": max(queue),
        "expired": sum(e["invalid"] == "expired" for e in events),
    }


def diagnose(event, box, hit):
    """Only post-join. Keep overlapping proposals even when suppressed or rejected."""
    rows = event.get("proposals")
    if rows is None:
        return {"loss": event["invalid"] or ("hit" if hit else "unavailable")}
    candidates = [(p, overlap(p["box"], box)) for p in rows]
    covered = [p for p, amount in candidates if amount > 0]
    visible = box[3] > int(event["height"] * 0.45)
    reason = event["reason"]
    if event["invalid"]:
        loss = event["invalid"]
    elif hit:
        loss = "hit"
    elif not visible:
        loss = "outside_search"
    elif not covered:
        loss = "no_proposal"
    elif not any(p["signature_ok"] for p in covered):
        loss = "signature"
    elif not any(p["eligible"] for p in covered):
        loss = "class_rejection"
    elif reason in (
        "partial",
        "discontinuity",
        "registration",
        "ambiguous",
        "class_change",
        "liquid_hold",
    ):
        loss = reason
    elif not event["target"] or not overlap(event["target"], box):
        loss = "ranking"
    elif event["track"] < 2:
        loss = "persistence"
    else:
        loss = "center_outside"
    return {
        "loss": loss,
        "in_search": visible,
        "overlap": max((o for _, o in candidates), default=0),
        "best_rank": covered[0]["rank"] if covered else None,
        "signature_rejections": sum(not p["signature_ok"] for p in covered),
        "suppressed": sum(p["suppressed"] for p in covered),
        "competition": reason == "ambiguous",
        "displacement": event["displacement"],
        "persistence": event["track"],
        "expired": event["invalid"] == "expired",
    }


def lookalike(point, label):
    if not label:
        return "unknown"
    found = [
        k
        for k in debris_model.CLASSES
        if any(r["kind"] == k and inside(point, r["box"]) for r in label["regions"])
    ]
    if found:
        return "+".join(found)
    if label["loose"] == label["mark"] == "absent":
        return "neither"
    return "unknown"


def details(out, event, **fields):
    data = {k: event[k] for k in ("window", "method", "frame", "tick_ns", "receipt_ns")}
    print(json.dumps(dict(data, **fields), allow_nan=False), file=out)


def identity(events, labels, near, last, first, out, *, exact):
    """Keep the literal first onset even when another onset is localized later."""
    counts = Counter(
        positives=0,
        misses=0,
        checks=0,
        check_hits=0,
        negative_ticks=0,
        false_onsets=0,
        false_stable=0,
        unknown=0,
        stable_hits=0,
    )
    onset = None
    later, losses, impostors = Counter(), Counter(), Counter()
    errors = []
    reacquire = None
    for e in events:
        tick = e["tick_ns"]
        point = e.get("point") or (center(e["target"]) if e["target"] else None)
        stable = e["track"] >= 2 and not e["invalid"]
        label = labels.get(tick)
        table = "exact" if exact else "proxy"
        if e["pause"]:
            truth = near.get(tick)
            if not truth or truth["target"] not in ("present", "absent"):
                outcome = "unknown"
            elif truth["target"] == "absent":
                outcome = "negative"
            else:
                matched = (
                    inside(point, truth["box"])
                    if exact
                    else score.matches(point, truth["label"])
                )
                outcome = "localized" if matched else "mislocalized"
            lead = (
                (last - e["decision_ns"]) / NS
                if outcome == "localized" and last is not None
                else None
            )
            result = {"outcome": outcome, "lead_s": lead}
            if e["method"] == "history":
                result["tick_lead_s"] = result["lead_s"]
                result["lead_s"] = None
            if exact and outcome in ("negative", "mislocalized"):
                result["lookalike"] = lookalike(point, truth)
                impostors[result["lookalike"]] += 1
            details(out, e, table=table, first=onset is None, **result)
            if onset is None:
                onset = result
            else:
                later[outcome] += 1
        if not label or label["target"] not in ("present", "absent"):
            counts["unknown"] += 1
            continue
        if label["target"] == "absent":
            counts["negative_ticks"] += 1
            counts["false_onsets"] += int(e["pause"])
            counts["false_stable"] += int(stable)
            continue
        box = label["box"]
        hit = stable and (
            inside(point, box) if exact else score.matches(point, label["label"])
        )
        check = not exact and label["label"].role == "check"
        counts["checks"] += int(check)
        counts["check_hits"] += int(check and hit)
        counts["positives"] += 1
        counts["stable_hits"] += int(hit)
        counts["misses"] += int(not hit)
        error = math.dist(point, center(box)) if stable else None
        if error is not None:
            errors.append(error)
        if hit and first is not None and reacquire is None and e["receipt_ns"] >= first:
            reacquire = (e["decision_ns"] - first) / NS
        diag = diagnose(e, box, hit)
        losses[diag["loss"]] += 1
        details(out, e, table=table, center_error_px=error, **diag)
    seconds = counts["negative_ticks"] * STEP / NS
    return dict(
        **counts,
        first=onset,
        later=later,
        wrong_onset_regions=impostors,
        losses=losses,
        negative_s=seconds,
        false_per_minute=60 * counts["false_onsets"] / seconds if seconds else None,
        median_center_error_px=median(errors),
        center_errors=len(errors),
        reacquire_s=reacquire,
        known_end=last is not None,
    )


def suggestion(event, label):
    """Compare modes after inference. No footprint, clearance or authorization here."""
    raw = event.get("raw")
    if not raw or event["invalid"] or not label:
        return "hold", "unsupported"
    if (
        label["surface"] != "hard"
        or label["compatible"] != "yes"
        or label["source"] not in ("owner", "records", "manufacturer")
    ):
        return "hold", "surface"
    if (
        label["hazards"] != "absent"
        or label["possible_liquid"] != "no"
        or label["target"] in ("occluded", "unknown")
        or label["area_conflict"] == "yes"
        or label["corridor_conflict"] == "yes"
        or any(
            r["kind"] in review_labels.HAZARDS | {"unknown"} for r in label["regions"]
        )
    ):
        return "hold", "veto"
    if (
        "unknown" in (label["loose"], label["mark"])
        or label["loose"] == label["mark"] == "present"
    ):
        return "hold", "material"
    peaks = [raw["peaks"][k] for k in debris_model.CLASSES]
    mode, reason = debris_model.suggest(
        [p["score"] if p["box"] else -1 for p in peaks],
        raw["thresholds"],
        surface="hard",
    )
    if mode == "hold":
        return mode, reason
    if mode == "none":
        if (
            label["loose"] != "absent"
            or label["mark"] != "absent"
            or label["target"] != "absent"
        ):
            return "hold", "material"
        sample = label["sample"]
        area = [0, int(0.32 * sample["height"]), sample["width"], sample["height"]]
    else:
        if label["dry"] != "yes" or event["track"] < 2 or not event["target"]:
            return "hold", "unconfirmed"
        material = "mark" if mode == "mop" else "loose"
        area = raw["peaks"][material]["box"]
        if label[material] != "present" or not inside(
            center(event["target"]), label["box"]
        ):
            return "hold", "disagreement"
        if not overlap(area, event["target"]):
            return "hold", "unrelated"
    if review_labels.coverage(label, area) != "floor":
        return "hold", "support"
    return mode, reason


def materials(events, exact, out):
    classes = {
        k: Counter(
            positive=0,
            labeled=0,
            localized=0,
            missed=0,
            false_positive=0,
            reported=0,
            unavailable=0,
        )
        for k in debris_model.CLASSES
    }
    raw_modes, filtered, confusion = Counter(), Counter(), Counter()
    for e in events:
        label = exact.get(e["tick_ns"])
        raw = e["raw"]
        active = []
        for name, stats in classes.items():
            peak = raw["peaks"][name] if raw else None
            if not peak:
                stats["unavailable"] += 1
            if peak and peak["positive"]:
                stats["reported"] += 1
                active.append(name)
            if not label or label[name] == "unknown":
                continue
            stats["labeled"] += 1
            positive = label[name] == "present"
            stats["positive"] += int(positive)
            found = name in active
            stats["false_positive"] += int(found and not positive)
            if positive:
                hit = found and any(
                    r["kind"] == name and inside(center(peak["box"]), r["box"])
                    for r in label["regions"]
                )
                stats["localized"] += int(hit)
                stats["missed"] += int(not hit)
        prediction = "+".join(active) or (
            "none" if raw and raw["regions"] else "unavailable"
        )
        raw_modes[prediction] += 1
        if label and "unknown" not in (label["loose"], label["mark"]):
            actual = "+".join(k for k in classes if label[k] == "present") or "none"
            confusion[actual + "/" + prediction] += 1
        mode, reason = suggestion(e, label)
        filtered[mode] += 1
        details(out, e, raw_mode=prediction, suggestion=mode, reason=reason)
    return {
        "classes": classes,
        "raw": raw_modes,
        "filtered": filtered,
        "confusion": confusion,
        "mop_accuracy": "unverified",
    }


def summarize(events, window, name, labs, last, exact, elapsed, out):
    start, stop = WINDOWS[window]
    local = [l for l in labs if start * STEP <= l.ns < stop * STEP]
    proxy, near = {}, {}
    for lab in local:
        row = {
            "target": "present" if lab.box else "absent",
            "label": lab,
            "box": lab.box,
        }
        tick = ((lab.ns + STEP // 2) // STEP) * STEP
        require(tick not in proxy)
        proxy[tick] = row
    for e in events:
        tick = e["tick_ns"]
        closest = min(proxy.values(), key=lambda r: abs(r["label"].ns - tick))
        if abs(closest["label"].ns - tick) <= 0.35 * NS:
            near[tick] = closest
    bounds = {
        k: next(
            (v["sample"]["receipt_ns"] for v in exact.values() if v[k] == "yes"), None
        )
        for k in ("first", "last")
    }
    return {
        "status": "ok",
        "evaluated": len(events),
        "timing": timing(events, name, elapsed),
        "invalid": Counter(e["invalid"] for e in events if e["invalid"]),
        "resets": Counter(e["reason"] for e in events if e["reason"]),
        "proxy": identity(
            events,
            proxy,
            near,
            None if last is None else round(last * NS),
            None,
            out,
            exact=False,
        ),
        "exact": identity(
            events, exact, exact, bounds["last"], bounds["first"], out, exact=True
        ),
        "materials": materials(events, exact, out)
        if name.startswith("trained_")
        else None,
    }


def verdict(values):
    if False in values:
        return "failed"
    return "unverified" if None in values else "passed"


def first_pass(table):
    first = table["first"]
    if not first:
        return False if table["positives"] else None
    if first["outcome"] == "unknown":
        return None
    if first["outcome"] != "localized":
        return False
    return None if first["lead_s"] is None else first["lead_s"] > 0


def gates(tables):
    results = {}
    for name in METHODS:
        windows = [tables["prefix"], tables["return"]]
        if any(w[name]["status"] != "ok" for w in windows):
            results[name] = {"status": "unverified", "reason": "invalid_model"}
            continue
        prefix, ret = [w[name]["proxy"] for w in windows]
        baseline = max(
            tables["prefix"][k]["proxy"]["check_hits"] for k in ("photo", "history")
        )
        checks = {
            "prefix": prefix["check_hits"] >= baseline if prefix["checks"] else None,
            "return": ret["check_hits"] >= 2 if ret["checks"] == 3 else None,
        }
        exposure = 0
        for window, w in tables.items():
            exact = w[name]["exact"]
            checks[window + "_first"] = first_pass(exact)
            exposure += exact["negative_s"]
            for other in ("history", "photo"):
                saved = w[other]["exact"]
                require(saved["negative_s"] == exact["negative_s"])
                checks[window + "_vs_" + other] = (
                    exact["false_onsets"] <= saved["false_onsets"]
                    if exact["negative_s"]
                    else None
                )
        checks["minimum_exposure"] = True if exposure >= 60 else None
        results[name] = {
            "status": verdict(checks.values()),
            "checks": checks,
            "verified_negative_s": exposure,
        }
    return results
