"""Post-replay scoring only. No label or counterfactual feeds an estimate."""

from collections import Counter, defaultdict

from benchmark import CLASSES
from hazards import overlaps
from review_labels import HAZARDS, coverage
from target import center

IDENTITIES = {**CLASSES, "chair": {"chair"}}


def judgment(label, row):
    if not label:
        return "unknown"
    bounds = row["bounds"]
    seen = coverage(label, bounds)
    if seen == "hazard":
        return "blocked"
    name = "corridor" if row["name"] == "fallback" else row["name"]
    ref = label["reference"].get(name)
    if ref and ref["box"] == bounds:
        if ref["conflict"] == "yes":
            return "blocked"
        if ref["conflict"] == "no" and seen == "floor":
            return "clear"
    return "unknown"


def rate(n, d):
    return {"count": n, "opportunities": d, "rate": n / d if d else None}


class Metrics:
    def __init__(self):
        self.groups = defaultdict(Counter)
        self.objects = defaultdict(Counter)
        self.pairs = Counter()

    def region(self, row, label):
        state = judgment(label, row)
        reasons = row["reasons"]
        c = self.groups[row["name"], state]
        c["regions"] += 1
        c["unsupported"] += int(not row["supported"])
        c["conflicts"] += int(row["conflict"])
        c["both"] += int(row["conflict"] and not row["supported"])
        c["model_unavailable"] += int(bool(row["model_problem"]))
        c["eligible"] += int(row["eligible"])
        c["+".join(reasons) or "none"] += 1
        if label:
            for obj in label["regions"]:
                if obj["kind"] in HAZARDS and overlaps(row["bounds"], obj["box"]):
                    self.object(row, obj)
        return state

    def object(self, row, obj):
        kind = obj["kind"]
        c = self.objects[kind]
        c["cases"] += 1
        model = [d for d in row["detections"] if overlaps(d["box"], obj["box"])]
        shape = any(overlaps(d["box"], obj["box"]) for d in row["shapes"])
        c["shape_hits"] += int(shape)
        c["combined_hits"] += int(bool(model or shape))
        if not row["model_problem"]:
            c["available"] += 1
            c["model_hits"] += int(bool(model))
            names = IDENTITIES.get(kind)
            if names:
                c["supported"] += 1
                c["identity_hits"] += int(any(d["kind"] in names for d in model))

    def sample(self, assessment, label):
        states = [self.region(row, label) for row in assessment["regions"]]
        return (
            "blocked"
            if "blocked" in states
            else ("clear" if all(s == "clear" for s in states) else "unknown")
        )

    def pair(self, states, matched, dry, raw, final):
        c = self.pairs
        c["pairs"] += 1
        c["matched"] += int(matched)
        blocked = "blocked" in states
        unknown = "unknown" in states
        clear = matched and dry and all(s == "clear" for s in states)
        c["clear_matched"] += int(clear)
        c["blocked"] += int(blocked)
        c["unknown"] += int(unknown)
        for name, proposed in (("raw", raw), ("final", final)):
            c[name] += int(proposed)
            c[name + "_false_holds"] += int(clear and not proposed)
            c[name + "_unsafe"] += int(blocked and proposed)
            c[name + "_unsupported"] += int(unknown and proposed)

    def report(self):
        groups = {}
        total = known = 0
        for name in ("area", "corridor", "fallback"):
            groups[name] = {}
            for state in ("clear", "blocked", "unknown"):
                c = self.groups[name, state].copy()
                n = c["regions"]
                total += n
                known += n if state != "unknown" else 0
                counts = {
                    k: c.pop(k, 0)
                    for k in (
                        "regions",
                        "unsupported",
                        "conflicts",
                        "both",
                        "model_unavailable",
                        "eligible",
                    )
                }
                singles = {k: v for k, v in c.items() if k != "none" and "+" not in k}
                counts.update(
                    combinations=dict(c),
                    sole_veto=singles,
                    cleared_if_removed={
                        reason: singles.get(reason, 0)
                        for reason in sorted(
                            {r for k in c if k != "none" for r in k.split("+")}
                        )
                    },
                )
                if state == "blocked":
                    counts["missed_conflicts"] = rate(n - counts["conflicts"], n)
                    counts["unsafe_passes"] = rate(counts["eligible"], n)
                if state == "clear":
                    counts["false_holds"] = rate(n - counts["eligible"], n)
                groups[name][state] = counts
        objects = {}
        for name in sorted(HAZARDS | set(self.objects)):
            c = self.objects[name]
            objects[name] = {
                "model_box": rate(c["model_hits"], c["available"]),
                "shape_box": rate(c["shape_hits"], c["cases"]),
                "combined_box": rate(c["combined_hits"], c["cases"]),
                "identity": rate(c["identity_hits"], c["supported"]),
            }
        c = self.pairs
        proposals = {}
        for stage in ("raw", "final"):
            proposals[stage] = {
                "proposed": rate(c[stage], c["pairs"]),
                "false_holds": rate(c[stage + "_false_holds"], c["clear_matched"]),
                "unsafe": rate(c[stage + "_unsafe"], c["blocked"]),
                "unsupported": rate(c[stage + "_unsupported"], c["unknown"]),
            }
        return {
            "regions": groups,
            "coverage": rate(known, total),
            "objects": objects,
            "matched_pairs": c["matched"],
            "proposals": proposals,
        }


def localized(target, label):
    if not target or not label or not label["box"]:
        return False
    x, y = center(target)
    l, t, r, b = label["box"]
    return l <= x < r and t <= y < b
