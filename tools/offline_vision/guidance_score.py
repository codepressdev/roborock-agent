"""Post-replay scoring and removal-only local review. No inference entry point."""

import json
from collections import Counter

import floor_metrics
import floor_policy as policy
import review_labels
import target_metrics
from floor_evidence import CONFLICT, MODEL_ERRORS, SUPPORT, key
from review_packet import WINDOWS, require
from target import center
from target_compare import SAVED

VERSION = "guidance-1"
PRIMARY = "trained_both"
MODES = {"none": policy.CLEAN, "vacuum": policy.VACUUM, "mop": policy.MOP}
RAW = ("none", "loose", "mark", "loose+mark", "unavailable")
VETOES = SUPPORT | CONFLICT | MODEL_ERRORS | {"small", "no_match"}
INVALID = ("gap", "duplicate", "no_frame", "decode", "frozen", "stale", "expired")


def counts(source, names):
    """Project counters onto a closed vocabulary. Never forward arbitrary keys."""
    require(set(source) <= set(names))
    return {name: int(source.get(name, 0)) for name in sorted(names)}


def assessment(event, label, stats, vetoes):
    floor = event["floor"]
    if not floor:
        return "unknown"
    sample = floor["sample"]
    require(
        all(
            sample[k] == event[k]
            for k in ("window", "tick_ns", "frame", "receipt_ns", "width", "height")
        )
    )
    require(floor["target"] == event["target"])
    if label:
        require(key(label["sample"]) == key(floor["sample"]))
    stats["assessed"] += 1
    stats["supported"] += int(floor["supported"])
    vetoes.update(floor["reasons"])
    states = []
    for row in floor["regions"]:
        require(row["name"] in ("area", "corridor", "fallback"))
        state = floor_metrics.judgment(label, row)
        states.append(state)
        stats[row["name"] + "_regions"] += 1
        stats[row["name"] + "_supported"] += int(row["supported"])
        stats[state + "_regions"] += 1
        if state == "blocked":
            # A failed support test or an unavailable detector is not a detection.
            old_hit = bool(CONFLICT.intersection(row["reasons"]))
            stats["original_misses"] += int(not old_hit)
            stats["missed_conflicts"] += int(not row["conflict"])
            stats["new_misses"] += int(old_hit and not row["conflict"])
    if "blocked" in states:
        return "blocked"
    return "clear" if all(s == "clear" for s in states) else "unknown"


def independent(event, label, state):
    if not label or state != "clear" or event["invalid"]:
        return False
    if (
        label["hazards"] != "absent"
        or label["possible_liquid"] != "no"
        or label["surface"] != "hard"
        or label["compatible"] != "yes"
        or label["source"] not in ("records", "owner", "manufacturer")
        or any(
            r["kind"] in review_labels.HAZARDS | {"unknown"} for r in label["regions"]
        )
        or "unknown" in (label["loose"], label["mark"])
        or label["loose"] == label["mark"] == "present"
    ):
        return False
    if event["target"]:
        return (
            label["target"] == "present"
            and label["dry"] == "yes"
            and floor_metrics.localized(event["target"], label)
        )
    return label["target"] == label["loose"] == label["mark"] == "absent"


def agrees(event, label, mode):
    if mode == "none":
        return label["loose"] == label["mark"] == "absent"
    kind = "loose" if mode == "vacuum" else "mark"
    return label[kind] == "present" and any(
        r["kind"] == kind and target_metrics.inside(center(r["box"]), event["target"])
        for r in label["regions"]
    )


def review(pair):
    """Only veto an existing fresh proposal. Never derive a box from a label."""
    event = pair[-1][0]
    mode = event["raw_mode"]
    held = {
        "filtered": policy.HOLD,
        "reviewed": policy.HOLD,
        "outline": None,
        "motion_authorized": False,
    }
    if not mode or len(pair) != 2:
        return held
    observations = []
    for e, label, state in pair:
        if e["candidate"] != mode or not independent(e, label, state):
            return held
        peaks = e["raw"]["peaks"]
        observations.append(
            policy.Observation(
                e["floor"],
                policy.Prediction(peaks["loose"]["score"], peaks["mark"]["score"]),
                e["age_ns"],
                identity=PRIMARY if e["target"] else None,
                independently_clear=True,
                surface=label["surface"],
                compatible=label["compatible"],
                source=label["source"],
                possible_liquid=label["possible_liquid"],
                ambiguous=False,
            )
        )
    stable = event["track"] == pair[0][0]["track"] + 1 >= 2
    decision = policy.suggest(*observations, stable=stable)
    if decision["suggestion"] != MODES[mode] or decision["outline"] != event["raw_box"]:
        return held
    held["filtered"] = decision["suggestion"]
    if all(agrees(e, label, mode) for e, label, _ in pair):
        held.update(reviewed=decision["suggestion"], outline=event["raw_box"])
    return held


def clearance(events, labels, log):
    stats = Counter(
        assessed=0,
        supported=0,
        clear_regions=0,
        unknown_regions=0,
        blocked_regions=0,
        original_misses=0,
        missed_conflicts=0,
        new_misses=0,
        pairs=0,
        eligible_clear_pairs=0,
        blocked_pairs=0,
        unknown_pairs=0,
        raw_proposals=0,
        unsafe=0,
        unsupported=0,
        wrong=0,
        shown=0,
        saved_false_holds=0,
        false_holds=0,
        recovered=0,
        authorized=0,
    )
    vetoes, raw, filtered, reviewed = Counter(), Counter(), Counter(), Counter()
    pair = []
    for event in events:
        require(event["version"] == VERSION and event["method"] == PRIMARY)
        require(event["motion_authorized"] is False)
        label = labels.get(event["tick_ns"])
        state = assessment(event, label, stats, vetoes)
        pair = [*pair[-1:], (event, label, state)]
        proposed = event["raw_box"] is not None
        raw[event["raw_mode"] or "hold"] += 1
        stats["raw_proposals"] += int(proposed)
        eligible = False
        if len(pair) == 2:
            stats["pairs"] += 1
            blocked = any(s == "blocked" for _, _, s in pair)
            unknown = any(s == "unknown" for _, _, s in pair)
            stats["blocked_pairs"] += int(blocked)
            stats["unknown_pairs"] += int(unknown)
            supported = all(independent(e, l, s) for e, l, s in pair)
            eligible = bool(
                supported
                and event["track"] >= 2
                and event["track"] == pair[0][0]["track"] + 1
                and all(e["target"] and (l["loose"] != l["mark"]) for e, l, s in pair)
                and pair[0][1]["loose"] == label["loose"]
            )
            stats["eligible_clear_pairs"] += int(eligible)
            # check_window proves that the retained photo review showed zero.
            stats["saved_false_holds"] += int(eligible)
            stats["unsafe"] += int(proposed and blocked)
            stats["unsupported"] += int(proposed and not supported and not blocked)
            if proposed:
                wrong = any(
                    l
                    and (
                        l["target"] == "absent"
                        or (
                            l["target"] == "present"
                            and not floor_metrics.localized(e["target"], l)
                        )
                        or (
                            "unknown" not in (l["loose"], l["mark"])
                            and not agrees(e, l, event["raw_mode"])
                        )
                    )
                    for e, l, _ in pair
                )
                stats["wrong"] += int(bool(wrong))
        decision = review(pair)
        shown = decision["outline"] is not None
        require(not shown or eligible and proposed)
        stats["shown"] += int(shown)
        stats["recovered"] += int(eligible and shown)
        stats["false_holds"] += int(eligible and not shown)
        filtered[decision["filtered"]] += 1
        reviewed[decision["reviewed"]] += 1
        print(json.dumps(dict(tick_ns=event["tick_ns"], **decision)), file=log)
    names = [policy.HOLD, *MODES.values()]
    return dict(stats, vetoes=counts(vetoes, VETOES)), {
        "candidates": counts(raw, ["hold", *MODES]),
        "filtered": counts(filtered, names),
        "reviewed": counts(reviewed, names),
        "mop_accuracy": "unverified",
    }


def identity(table):
    first = table["first"]
    outcome = "unknown"
    if first:
        if first["outcome"] in ("negative", "mislocalized"):
            outcome = "wrong"
        elif first["lead_s"] is not None:
            outcome = "right" if first["lead_s"] > 0 else "late"
    return dict(
        onsets=int(first is not None) + sum(table["later"].values()),
        first=outcome,
        pause=bool(first),
        localized=bool(first and first["outcome"] == "localized"),
        lead_s=first and first["lead_s"],
        tick_lead_s=first and first.get("tick_lead_s"),
        later=counts(
            table["later"], ("localized", "negative", "mislocalized", "unknown")
        ),
        **{
            k: table[k]
            for k in (
                "checks",
                "check_hits",
                "positives",
                "stable_hits",
                "misses",
                "negative_s",
                "false_onsets",
                "false_per_minute",
                "unknown",
                "reacquire_s",
            )
        },
    )


class Discard:
    """Discard #25's per-event explanation and single-frame mode diagnostics."""

    def write(self, text):
        pass


def timing(values):
    clock = values["clock"]
    if clock == "saved_tick_only":
        return {"clock": clock, "compute": None}
    require(clock in ("shared_saved_replay", "separate_cpu"))
    selected = {
        k: values[k]
        for k in (
            "cold_ms",
            "warm_n",
            "median_ms",
            "p95_ms",
            "evaluated_per_s",
            "backlog_ticks",
            "max_backlog_ms",
            "expired",
        )
    }
    require(all(v is None or type(v) in (float, int) for v in selected.values()))
    return dict(selected, clock=clock)


def window_report(window, events, elapsed, saved, labs, last, exact, log):
    report = {}
    for name in (*SAVED, PRIMARY):
        rows = (
            events
            if name == PRIMARY
            else [
                dict(e, method=name, window=window, reason=None)
                for e in saved[name][int(window == "return") :]
            ]
        )
        for e, ref in zip(rows, events, strict=True):
            require(
                all(
                    e[k] == ref[k] for k in ("frame", "tick_ns", "latest", "receipt_ns")
                )
            )
            require(e["window"] == window and e["method"] == name)
        summary = target_metrics.summarize(
            rows,
            window,
            name,
            labs,
            last,
            exact,
            elapsed if name == PRIMARY else None,
            Discard(),
        )
        report[name] = {
            "evaluated": len(rows),
            "proxy": identity(summary["proxy"]),
            "exact": identity(summary["exact"]),
            "timing": timing(summary["timing"]),
            "invalid": counts(summary["invalid"], INVALID),
        }
    report["clearance"], modes = clearance(events, exact, log)
    material = summary["materials"]
    modes["raw"] = counts(material["raw"], RAW)
    modes["confusion"] = counts(
        material["confusion"], [a + "/" + b for a in RAW[:-1] for b in RAW]
    )
    modes["classes"] = {
        k: counts(
            material["classes"][k],
            (
                "positive",
                "labeled",
                "localized",
                "missed",
                "false_positive",
                "reported",
                "unavailable",
            ),
        )
        for k in ("loose", "mark")
    }
    report["modes"] = modes
    return report


def gate(checks):
    verdict = target_metrics.verdict(checks.values())
    return {"status": "met" if verdict == "passed" else verdict, "checks": checks}


def gates(tables):
    prefix = tables["prefix"]
    initial = prefix[PRIMARY]["proxy"]
    ret = tables["return"][PRIMARY]["proxy"]
    target = {
        "prefix": initial["check_hits"]
        >= max(prefix[m]["proxy"]["check_hits"] for m in ("history", "photo"))
        if initial["checks"] == 4
        else None,
        "return_checks": ret["check_hits"] >= 2 if ret["checks"] == 3 else None,
    }
    exposure = 0
    total = Counter()
    for w, table in tables.items():
        exact = table[PRIMARY]["exact"]
        exposure += exact["negative_s"]
        target[w + "_first"] = (
            exact["first"] == "right"
            if exact["first"] != "unknown"
            else False
            if not exact["pause"] and exact["positives"]
            else None
        )
        for method in ("history", "photo"):
            other = table[method]["exact"]
            require(other["negative_s"] == exact["negative_s"])
            target[w + "_vs_" + method] = (
                exact["false_onsets"] <= other["false_onsets"]
                if exact["negative_s"]
                else None
            )
        total.update({k: v for k, v in table["clearance"].items() if type(v) is int})
    target["minimum_exposure"] = True if exposure >= 60 else None
    clearance_checks = {
        "recovered": bool(total["recovered"])
        if total["eligible_clear_pairs"]
        else None,
        "fewer_false_holds": total["false_holds"] < total["saved_false_holds"]
        if total["eligible_clear_pairs"]
        else None,
        "no_new_misses": not total["new_misses"] if total["blocked_regions"] else None,
        "safe": not (total["unsafe"] or total["unsupported"] or total["wrong"]),
        "zero_authorizations": not total["authorized"],
    }
    return {
        "target": gate(target),
        "clearance": gate(clearance_checks),
        "validation": "unverified",
        "real_mop": "unverified",
    }


def aggregate(tables, startup, memory):
    require(set(tables) == set(WINDOWS))
    return {
        "version": VERSION,
        "development": True,
        "primary": PRIMARY,
        "selections": 979,
        "substitutions": 5,
        "buffer": 100,
        "boundary": 1,
        "evaluated": 878,
        "startup_ms": startup,
        "peak_mib": memory,
        "windows": tables,
        "gates": gates(tables),
        "motion_authorized": False,
    }
