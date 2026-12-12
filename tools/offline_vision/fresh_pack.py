"""Whole-view stress, blind tuning inspection and sheet-clustered scorecards."""

from collections import Counter, defaultdict

import debris_model as dm
import family_pack
import fixtures
import floor_evidence
import floor_policy
import floor_support
import generate_family as family
import hazards
import target
import target_tracking
from fresh_match import TimedMatcher
from generate_scenes import H, W
from localio import cv, np
from review_packet import require


def scale(view, divisor, shift=0):
    """Shrink the full field. Padded pixels have no ground truth."""
    w, h = W // divisor, H // divisor
    x, y = (W - w) // 2 + shift, (H - h) // 2
    roi = np.s_[y : y + h, x : x + w]
    image = cv.copyMakeBorder(
        cv.resize(view.image, (w, h), interpolation=cv.INTER_AREA),
        y,
        H - h - y,
        x,
        W - w - x,
        cv.BORDER_REPLICATE,
    )
    visible, unknown = [], []
    for mask, ignore, minimum in zip(view.visible, view.unknown, (5, 22)):
        m, u = np.zeros_like(mask), np.ones_like(ignore)
        m[roi] = cv.resize(mask, (w, h), interpolation=cv.INTER_NEAREST)
        u[roi] = (
            cv.resize(ignore.astype(np.float32), (w, h), interpolation=cv.INTER_AREA)
            > 0
        )
        m &= 1 - u
        if m.sum() < minimum:
            u |= m
            m.fill(0)
        visible.append(m)
        unknown.append(u)
    return family.View(image, tuple(visible), tuple(unknown), view.surface, view.hazard)


def qa(root, plan, pin):
    count = 0
    for p, native in family.stream(plan, pin, "tune", "native"):
        count += 1
        rows = []
        for v in (native, scale(native, 2), scale(native, 4)):
            overlay = v.image.copy()
            for m, color in zip(
                (*v.visible, *v.unknown),
                ((0, 255, 0), (255, 0, 255), (0, 180, 255), (0, 180, 255)),
            ):
                overlay[m != 0] = color
            rows.append(
                np.hstack((v.image, cv.addWeighted(v.image, 0.5, overlay, 0.5, 0)))
            )
        family_pack.save(
            root / f"{count:04d}.png", cv.imencode(".png", np.vstack(rows))[1].tobytes()
        )
    require(count)
    return dict(tune=count, related=2 * count)


def predict(arm, model, image, matcher, reference):
    if arm.startswith("grid"):
        result = matcher.match(image)
        return result["raw"]["peaks"], result["target"], result["track"]
    if model is None:
        box, score, _ = target.locate(target.candidates(image), reference.signature)
        peaks = {"loose": dict(box=box, positive=box is not None, score=score)}
    else:
        scores = model.score(image)
        peaks = {}
        for k, cutoff in zip(dm.CLASSES, model.thresholds, strict=True):
            top = max(scores, key=lambda s: getattr(s, k), default=None)
            value = getattr(top, k) if top else None
            peaks[k] = dict(
                box=top.box if top else None,
                score=value,
                positive=bool(top and value >= cutoff),
            )
        box = max(
            (p for p in peaks.values() if p["positive"]),
            key=lambda p: p["score"],
            default={},
        ).get("box")
    count, _, _ = matcher.update(box, image.shape)
    return peaks, box, count


def component(mask, point):
    _, ids, stats, _ = cv.connectedComponentsWithStats(mask)
    label = ids[point[1], point[0]] if point else 0
    return int(label), stats[1:, cv.CC_STAT_AREA].tolist()


def record(c, view, native, prediction, objects, previous, projection, returned):
    peaks, box, streak = prediction
    c["views"] += 1
    # Projection padding does not obscure any part of the source.
    labels = tuple(
        0 if orig == 0 else label
        for orig, label in zip(native.labels(), view.labels(), strict=True)
    )
    truth = "+".join(k for k, l in zip(dm.CLASSES, labels) if l == 1) or "none"
    if -1 in labels:
        truth = "unknown"
    active = "+".join(k for k, p in peaks.items() if p["positive"])
    raw = active or ("none" if any(p["box"] for p in peaks.values()) else "abstain")
    c["confusion/" + truth + "/" + raw] += 1
    if native.decision() == "none":
        c["clean"] += 1
        c["alerts"] += bool(active)
    point = target.center(box) if box else None
    identity = None
    for i, k in enumerate(dm.CLASSES):
        if k not in peaks:
            continue
        p = peaks[k]
        alert = p["positive"]
        m, u = view.visible[i], view.unknown[i]
        xy = target.center(p["box"]) if alert else None
        hit, areas = component(m, xy)
        tracked, _ = component(m, point)
        if tracked:
            divisor, shift = projection
            x = (point[0] - (W - W // divisor) // 2 - shift) * divisor
            y = (point[1] - (H - H // divisor) // 2) * divisor
            source_id, _ = component(native.visible[i], (x, y))
            require(source_id)
            identity = (k, source_id)
        pos = labels[i] == 1
        # Padding is unknown locally, not a reason to discard the clean interior.
        known = pos or native.labels()[i] == 0
        c[k + "_visibility_loss"] += native.labels()[i] == 1 and not pos
        if not known or (xy and u[xy[1], xy[0]]):
            c[k + "_unknown"] += 1
            if not pos:
                continue
            alert = False
        c[k + "_tp"] += int(bool(hit))
        c[k + "_fp"] += int(alert and not hit)
        c[k + "_fn"] += int(pos and not hit)
        c[k + "_tn"] += int(not pos and not alert)
        confirmed = bool(
            tracked
            and streak >= 2
            and alert
            and hit == tracked
            and identity == previous
        )
        c[k + "_confirmed"] += int(confirmed)
        if returned and pos:
            c[k + "_returns"] += 1
            c[k + "_reacquired"] += int(confirmed)
        for j, area in enumerate(areas, 1):
            bucket = k + (
                "_tiny" if area < 64 else "_small" if area < 256 else "_large"
            )
            c[bucket] += 1
            c[bucket + "_hit"] += int(hit == j)
    if streak >= 2 and previous and identity:
        c["links"] += 1
        c["swaps"] += int(identity != previous)
    sample = dict(width=W, height=H, tick_ns=0, receipt_ns=0)
    base = floor_evidence.assess(
        sample, view.image, list(box) if box else None, objects, None
    )
    floor = floor_support.with_small_objects(view.image, base)
    pred = floor_policy.Prediction(*(peaks.get(k, {}).get("score") for k in dm.CLASSES))
    # Synthetic boxes never establish independent clearance or compatibility.
    require(floor_policy.Observation(floor, pred, 0).mode() == floor_policy.HOLD)
    c["holds"] += 1
    c["conflicts"] += int(floor["conflict"])
    if view.hazard:
        c["hazards"] += 1
        c["hazard_misses"] += int(not floor["conflict"])
    elif native.decision() == "none":
        c["clean_conflicts"] += int(floor["conflict"])
    return identity


def ratio(n, d):
    return n / d if d else None


def card(sheets, arm):
    c = Counter()
    for counts in sheets.values():
        c.update(counts)
    report = {
        k: c[k]
        for k in (
            "views",
            "holds",
            "conflicts",
            "clean",
            "alerts",
            "hazards",
            "hazard_misses",
            "clean_conflicts",
            "links",
            "swaps",
        )
    }
    report.update(
        sheets=len(sheets),
        alerts_per_clean=ratio(c["alerts"], c["clean"]),
        swap_rate=ratio(c["swaps"], c["links"]),
        hazard_miss_rate=ratio(c["hazard_misses"], c["hazards"]),
        confusion={k[10:]: v for k, v in c.items() if k.startswith("confusion/")},
    )
    weights = np.random.default_rng(418).multinomial(
        len(sheets), np.full(len(sheets), 1 / len(sheets)), size=1000
    )
    for k in dm.CLASSES:
        if k == "mark" and arm == "fixed15":
            report[k] = None
            continue
        stats = {
            s: c[k + "_" + s]
            for s in (
                "tp",
                "fp",
                "fn",
                "tn",
                "unknown",
                "visibility_loss",
                "confirmed",
                "returns",
                "reacquired",
            )
        }
        stats["return_recall"] = ratio(stats["reacquired"], stats["returns"])
        tp = stats["tp"]
        stats["confirmed_recall"] = ratio(stats["confirmed"], tp + stats["fn"])
        for metric, other in (("precision", "fp"), ("recall", "fn")):
            stats[metric] = ratio(tp, tp + stats[other])
            hits, misses = (
                weights @ np.array([s[k + "_" + name] for s in sheets.values()])
                for name in ("tp", other)
            )
            valid = hits + misses > 0
            stats[metric + "_95"] = (
                np.percentile(
                    hits[valid] / (hits + misses)[valid], [2.5, 97.5]
                ).tolist()
                if len(sheets) > 1 and valid.any()
                else None
            )
        for size in ("tiny", "small", "large"):
            n = c[k + "_" + size]
            hit = c[k + "_" + size + "_hit"]
            stats[size] = dict(regions=n, hits=hit, recall=ratio(hit, n))
        report[k] = stats
    return report


def run(args, info, arms):
    sheets = {r["id"]: r["sheet"] for r in info["rows"]}
    cards = {
        g: {k: defaultdict(Counter) for k in arms}
        for g in ("native", "scaled", "return")
    }
    detector = hazards.Detector(args.detector)
    require(detector.problem is None)
    ref = target_tracking.Reference.build(fixtures.scene(), None)
    for p, native in family.stream(args.plan, args.plan_pin, "test", "native"):
        sheet = sheets[p["source"]]
        trackers = {
            k: TimedMatcher(k, m, ref) if k.startswith("grid") else target.Track()
            for k, m in arms.items()
        }
        previous = {}
        for group, view, divisor, shift in (
            ("native", native, 1, 0),
            ("scaled", scale(native, 2), 2, 0),
            ("scaled", scale(native, 4), 4, 0),
            ("loss", None, 0, 0),
            ("return", scale(native, 2, 5), 2, 5),
            ("return", scale(native, 2, 7), 2, 7),
        ):
            if view is None:
                for tracker in trackers.values():
                    if isinstance(tracker, TimedMatcher):
                        tracker.reset()
                    else:
                        tracker.update(None, native.image.shape)
                previous.clear()
                continue
            objects, problem = detector.infer(view.image)
            require(problem is None)
            for arm, model in arms.items():
                result = predict(arm, model, view.image, trackers[arm], ref)
                previous[arm] = record(
                    cards[group][arm][sheet],
                    view,
                    native,
                    result,
                    objects,
                    previous.get(arm),
                    (divisor, shift),
                    shift == 7,
                )
    require(cards["native"]["fixed15"])

    def summarize(groups):
        return {k: card(v, k) for k, v in groups.items()}

    # Group cards by source sheet across all arms. Never export a source key
    # or a singleton sheet that would reveal one example's predictions.
    counts = Counter(
        sheets[p["source"]]
        for p in info["recipes"]
        if p["split"] == "test" and p["group"] == "native"
    )
    return dict(
        cards={g: summarize(groups) for g, groups in cards.items()},
        singleton_sheets_withheld=sum(n == 1 for n in counts.values()),
        families=[
            {
                g: summarize(
                    {arm: {sheet: values[sheet]} for arm, values in groups.items()}
                )
                for g, groups in cards.items()
            }
            for sheet, n in counts.items()
            if n > 1
        ],
    )
