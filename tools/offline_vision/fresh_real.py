"""Version real-1 detector arms, stage profile and outcome attribution.

Each arm wraps a pinned predictor (onnx_detector.load or zero_shot.load) in
real_eval's PredictorArm and maps its classes through real_eval's
correspondence: litter, loose and class-agnostic boxes go to the loose slot,
mark stays mark and liquid_stain always holds. The best detection per slot
feeds the unchanged two-hit tracker and the motion association rules. Hazard
and floor vetoes run afterwards exactly as for every prior arm. A detection is a
candidate only. Nothing here clears, confirms or authorizes motion.
"""

import argparse
import math
import time
from collections import Counter
from pathlib import Path

import debris_model
import floor_policy
import guidance_score
import onnx_detector
import real_eval
import score
import target_tracking as tracking
import zero_shot
from localio import STEP, cv, np
from replay import MAX_AGE
from review_packet import WINDOWS, require
from target import center

VERSION = "real-1"
CLOCK = time.perf_counter_ns
# Fine-tuned runs load through onnx_detector.load(run, pin). Zero-shot arms load
# official COCO weights through zero_shot.load(model, path, pin).
FINETUNED = ("yolo_real", "yolo_real_fict", "yolo_fict")
ZERO_SHOT = {"nano0": "yolox_nano"}
ZERO_SHOT_SCORE = 0.30
NAMES = FINETUNED + tuple(ZERO_SHOT)
SLOTS = real_eval.CORRESPONDENCE["pack"]
HOLD = real_eval.HOLD
THREADS = "setNumThreads(0)"
# Profile stages, in pipeline order, and the cost keys they are built from.
STAGES = {
    "read_decode": ("decode",),
    "detector": ("proposal",),
    "classify_rank": ("scoring", "ranking"),
    "tracking": ("association",),
    "hazard_model": ("hazard_model",),
    "floor_geometry": ("floor",),
    "decision": ("decision",),
}
OUTCOMES = (
    "detected",
    "missed",
    "vetoed",
    "expired_before_decode",
    "expired_after_decision",
    "invalid_input",
)
CAVEATS = [
    "A slot is present when the run's own tuned per-class threshold passed. It"
    " enters the frozen floor policy as 1.0, and an absent slot as 0.0, so"
    " the policy thresholds and mixture rule are unchanged.",
    "nano0 is a class-agnostic COCO detector. Every box is a loose-slot"
    " candidate. COCO has no crumb, mark or stain class.",
    "Any liquid_stain detection holds the whole frame: no target, no streak and"
    " no candidate.",
    "Detector arms do not use the reference photo signature. Ranking uses"
    " detector confidence, and the existing ambiguity, class-change, motion"
    " and discontinuity rules then apply.",
    "Without any detection a detector arm reports no candidate. It never"
    " suggests no action.",
    "Would-hit-if-not-expired counts are diagnostic. Expiry always applies.",
]


HAZARD_MODELS = ("yolox_nano", "nanodet", "yolox_s")


def fast_hazard_spec(text):
    """MODEL=PATH:PIN for opt-in v2 fast hazard detectors."""
    name, eq, rest = text.partition("=")
    path, colon, pin = rest.rpartition(":")
    if name not in HAZARD_MODELS or not eq or not colon or not path or not pin:
        raise argparse.ArgumentTypeError(
            "expected MODEL=PATH:PIN with MODEL in " + ", ".join(HAZARD_MODELS)
        )
    return name, Path(path), pin


def spec(text):
    """NAME=PATH:PIN for argparse. The path is a run directory or ONNX file."""
    name, eq, rest = text.partition("=")
    path, colon, pin = rest.rpartition(":")
    if name not in NAMES or not eq or not colon or not path or not pin:
        raise argparse.ArgumentTypeError(
            "expected NAME=PATH:PIN with NAME in " + ", ".join(NAMES)
        )
    return name, Path(path), pin


def single_thread():
    """OpenCV runs sequentially at 0. This macOS build's GCD ignores 1."""
    real_eval.single_thread()
    return cv.getNumThreads()


def run_thresholds(path):
    _, info = onnx_detector.read_run(path)
    return dict(info["thresholds"])


def load(specs):
    """All four arms: loaded predictors and a status for each, never skipped."""
    given = {}
    for name, path, pin in specs or ():
        require(name not in given)
        given[name] = path, pin
    arms, status = {}, {}
    for name in NAMES:
        if name not in given:
            status[name] = dict(status="unavailable", reason="not_supplied")
            continue
        path, pin = given[name]
        agnostic = name in ZERO_SHOT
        begin = CLOCK()
        try:
            if agnostic:
                predictor = zero_shot.load(
                    ZERO_SHOT[name], path, pin=pin, score=ZERO_SHOT_SCORE
                )
                limits = {"object": ZERO_SHOT_SCORE}
            else:
                predictor = onnx_detector.load(path, pin)
                limits = run_thresholds(path)
        except (OSError, ValueError, KeyError, cv.error) as exc:
            # Only the exception type: messages may carry private paths.
            status[name] = dict(
                status="unavailable", reason="load_failed", error=type(exc).__name__
            )
            continue
        load_ms = (CLOCK() - begin) / 1e6
        classes = ("object",) if agnostic else tuple(predictor.classes)
        unmapped = sorted(c for c in classes if c not in SLOTS)
        if not classes or unmapped:
            status[name] = dict(
                status="unavailable", reason="unmapped_class", classes=list(classes)
            )
            continue
        kind = "zero_shot" if agnostic else "finetuned"
        arms[name] = real_eval.PredictorArm(name, predictor, kind, agnostic=agnostic)
        status[name] = dict(
            status="ok",
            version=VERSION,
            kind=kind,
            classes=list(classes),
            slots={c: SLOTS[c] for c in classes},
            thresholds=limits,
            load_ms=load_ms,
        )
    return arms, status


def is_detector(model):
    return isinstance(model, real_eval.PredictorArm)


class Slots:
    """The frozen floor-policy thresholds, read by rank() and the raw peaks."""

    thresholds = floor_policy.THRESHOLDS


class DetectorMatcher(tracking.Matcher):
    """Best detection per slot through the unchanged trained_both association."""

    def __init__(self, arm, ref):
        require(is_detector(arm))
        self.arm = arm
        super().__init__("trained_both", ref, Slots())

    def match(self, image):
        self.costs = {}
        begin = CLOCK()
        found, _, _ = self.arm(image)
        now = CLOCK()
        self.costs["proposal"] = now - begin
        h, w = image.shape[:2]
        regions, best, hold = [], {}, False
        for cls, confidence, box in found:
            slot = SLOTS[cls]
            box = [
                max(0, math.floor(box[0])),
                max(0, math.floor(box[1])),
                min(w, math.ceil(box[2])),
                min(h, math.ceil(box[3])),
            ]
            region = {
                "box": box,
                "loose": float(slot == "loose"),
                "mark": float(slot == "mark"),
                "class": cls,
                "slot": slot,
                "confidence": float(confidence),
            }
            regions.append(region)
            if slot == HOLD:
                hold = True
            elif slot not in best or confidence > best[slot]["confidence"]:
                best[slot] = region
        rows = [
            {
                "box": list(best[k]["box"]),
                "strength": best[k]["confidence"],
                "photo": best[k]["confidence"],
                "layout": 1.0,
                "signature_ok": True,
                "patch": None,
                "loose": best[k]["loose"],
                "mark": best[k]["mark"],
                "class": best[k]["class"],
            }
            for k in debris_model.CLASSES
            if k in best
        ]
        peaks = {
            k: {
                "box": best[k]["box"] if k in best else None,
                "score": 1.0 if k in best else 0.0,
                "positive": k in best,
            }
            for k in debris_model.CLASSES
        }
        raw = {
            "regions": regions,
            "peaks": peaks,
            "thresholds": list(Slots.thresholds),
            "hold": "liquid_stain" if hold else None,
        }
        scored = CLOCK()
        self.costs["scoring"] = scored - now
        ranked = tracking.rank(rows, self.scale, self.model, self.ref)
        now = CLOCK()
        self.costs["ranking"] = now - scored
        if hold:
            self.reset()
            result = {
                "target": None,
                "rank": None,
                "track": 0,
                "pause": False,
                "reason": "liquid_hold",
                "displacement": None,
                "flow": None,
                "proposals": rows,
                "raw": raw,
            }
        else:
            result = self.associate(image, rows, raw, ranked)
        self.costs["association"] = CLOCK() - now
        self.costs["tracking"] = self.costs["ranking"] + self.costs["association"]
        return result


class Watch:
    """Laps on the caller's clock, added into one tick's cost counter."""

    def __init__(self, costs, clock):
        self.costs, self.clock, self.last = costs, clock, None

    def mark(self):
        self.last = self.clock()

    def lap(self, stage):
        now = self.clock()
        self.costs[stage] += now - self.last
        self.last = now


def proxy_labels(window, labs):
    """The same tick-rounded proxy labels as target_metrics.summarize."""
    start, stop = WINDOWS[window]
    table = {}
    for lab in labs:
        if start * STEP <= lab.ns < stop * STEP:
            table[((lab.ns + STEP // 2) // STEP) * STEP] = lab
    return table


def hit(target, track, lab):
    return bool(target and track >= 2 and score.matches(center(target), lab))


def outcome(e):
    invalid = e["invalid"]
    if invalid == "skip":
        return "expired_before_decode", None
    if invalid == "expired":
        return "expired_after_decision", None
    if invalid:
        return "invalid_input", None
    if e["reason"] == "liquid_hold":
        return "vetoed", "liquid"
    if e["target"] and e["track"] >= 2:
        floor = e["floor"]
        if floor["eligible"]:
            return "detected", None
        if "object" in floor["reasons"] or floor["model_problem"]:
            return "vetoed", "hazard_model"
        return "vetoed", "floor_geometry"
    return "missed", None


def attribute(events, window, labs):
    """Per-sample outcome of eligible events, split by proxy truth."""
    labels = proxy_labels(window, labs)
    counts = Counter({k: 0 for k in OUTCOMES})
    truth = {
        t: Counter({k: 0 for k in OUTCOMES}) for t in ("present", "absent", "unknown")
    }
    vetoes = Counter()
    invalid = Counter()
    hits = would_hit = 0
    for e in events:
        result, veto = outcome(e)
        lab = labels.get(e["tick_ns"])
        kind = "unknown" if lab is None else "present" if lab.box else "absent"
        counts[result] += 1
        truth[kind][result] += 1
        if veto:
            vetoes[veto] += 1
        if result == "invalid_input":
            invalid[e["invalid"]] += 1
        if kind != "present":
            continue
        if not e["invalid"]:
            hits += hit(e["target"], e["track"], lab)
        pre = e.get("pre_expiry")
        if result == "expired_after_decision" and pre:
            would_hit += hit(pre["target"], pre["track"], lab)
    return dict(
        samples=len(events),
        outcomes=counts,
        by_truth=truth,
        vetoed_by=vetoes,
        invalid=invalid,
        hits=hits,
        would_hit_if_not_expired=would_hit,
        would_hit_granted=False,
    )


def stats(values):
    if not values:
        return dict(median_ms=None, p95_ms=None, max_ms=None, mean_ms=None)
    a = np.asarray(values, dtype=float) / 1e6
    return dict(
        median_ms=float(np.median(a)),
        p95_ms=float(np.percentile(a, 95)),
        max_ms=float(a.max()),
        mean_ms=float(a.mean()),
    )


def stage_values(costs):
    values = {k: sum(costs.get(c, 0) for c in keys) for k, keys in STAGES.items()}
    values["total"] = costs.get("total", 0)
    values["unattributed"] = values["total"] - sum(values[k] for k in STAGES)
    return values


def profile(events):
    """Stage times over eligible ticks that ran inference. Missing stages are 0.

    Ticks that only read a frame (frozen pixels or a corrupt frame) and ticks that
    never read one (skips, gaps, stale or duplicate receipts) are counted apart.
    """
    ran = [stage_values(e["costs"]) for e in events if "hazard" in e["costs"]]
    read = [e["costs"]["decode"] for e in events if "decode" in e["costs"]]
    ages = [e["age_ns"] for e in events if e["age_ns"] is not None]
    over = sum(a > MAX_AGE for a in ages)
    out = dict(
        ticks=len(ran),
        read_only=len(read) - len(ran),
        not_read=len(events) - len(read),
        read_decode_all=stats(read),
        stages={k: stats([v[k] for v in ran]) for k in (*STAGES, "total")},
        unattributed=stats([v["unattributed"] for v in ran]),
        age_ticks=len(ages),
        over_limit=over,
        over_limit_share=over / len(ages) if ages else None,
    )
    if any("hazard_skipped" in e for e in events):
        out["hazard_skipped"] = sum(bool(e.get("hazard_skipped")) for e in events)
    return out


def merge(tables):
    out = {}
    for key in ("outcomes", "vetoed_by", "invalid"):
        out[key] = sum((Counter(t[key]) for t in tables), Counter())
    out["outcomes"] = Counter({k: out["outcomes"][k] for k in OUTCOMES})
    out["by_truth"] = {
        t: Counter({k: sum(x["by_truth"][t][k] for x in tables) for k in OUTCOMES})
        for t in ("present", "absent", "unknown")
    }
    for key in ("samples", "hits", "would_hit_if_not_expired"):
        out[key] = sum(t[key] for t in tables)
    out["would_hit_granted"] = False
    return out


def summarize(item, probes, peak_mib):
    """One real-1 entry for a run: profile and attribution per window and pooled."""
    windows = {}
    for w, probe in probes.items():
        windows[w] = dict(
            startup_ms=probe["startup_ns"] / 1e6,
            profile=profile(probe["events"]),
            attribution=attribute(probe["events"], w, probe["labs"]),
        )
    pooled = [e for p in probes.values() for e in p["events"]]
    prefix = item["windows"]["prefix"][guidance_score.PRIMARY]["proxy"]
    ret = item["windows"]["return"][guidance_score.PRIMARY]["proxy"]
    for probe in probes.values():
        require(all(not e["motion_authorized"] for e in probe["events"]))
    return dict(
        arm=item["arm"],
        schedule=item["schedule"],
        repeat=item["repeat"],
        threads=sorted({p["threads"] for p in probes.values()}),
        startup_ms=sum(p["startup_ns"] for p in probes.values()) / 1e6,
        peak_rss_mib=peak_mib,
        profile=profile(pooled),
        attribution=merge([v["attribution"] for v in windows.values()]),
        windows=windows,
        checks=dict(
            return_checks=dict(hits=ret["check_hits"], of=ret["checks"]),
            initial_checks=dict(hits=prefix["check_hits"], of=prefix["checks"]),
        ),
        authorized=sum(
            item["windows"][w]["clearance"]["authorized"] for w in item["windows"]
        ),
    )
