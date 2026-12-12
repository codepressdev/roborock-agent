"""Freeze independent annotations for one completed blind packet."""

import itertools
import json
import re
from collections import Counter, defaultdict

from hazards import overlaps, regions
from localio import MB, STEP, write_json
from review_packet import (
    BINDING,
    FIELDS,
    VERSION,
    WINDOWS,
    Parser,
    checked,
    cli,
    csv_rows,
    digest,
    output,
    read,
    require,
    seal,
    verify_run,
)

UNKNOWN = "unknown"
YES_NO = {"yes", "no"}
PRESENCE = {"present", "absent"}
HAZARDS = {
    "cable",
    "thin",
    "shoe",
    "person",
    "stool",
    "chair",
    "bag",
    "glare",
    "possible_liquid",
    "other",
}
REGIONS = HAZARDS | {"loose", "mark", "floor", "unknown"}
OPTIONS = {
    "target": PRESENCE | {"occluded"},
    "dry": YES_NO,
    "first": YES_NO,
    "last": YES_NO,
    "loose": PRESENCE,
    "mark": PRESENCE,
    "surface": {"hard", "rug", "carpet", "mixed", "other"},
    "compatible": YES_NO,
    "source": {"owner", "manufacturer", "records"},
    "possible_liquid": YES_NO,
    "hazards": PRESENCE,
    "area_conflict": YES_NO,
    "corridor_conflict": YES_NO,
}
AUDIT_FILES = ("plan.json", "exclusions.json", "proxy_counts.json")
RESULT_FILES = ("labels.json", "counts.json")


def box(value, sample):
    require(len(value) == 4 and all(type(v) is int for v in value))
    x, y, r, b = value
    require(0 <= x < r <= sample["width"] and 0 <= y < b <= sample["height"])
    return list(value)


def parse_box(text, sample):
    require(re.fullmatch(r"[0-9]{1,4}( [0-9]{1,4}){3}", text))
    return box(list(map(int, text.split())), sample)


def covered(area, floor):
    """Exact rectangle union test without allocating masks at image resolution."""
    x, y, r, b = area
    clips = [
        (max(x, l), max(y, t), min(r, u), min(b, v))
        for l, t, u, v in floor
        if overlaps(area, (l, t, u, v))
    ]
    cuts = sorted({x, r} | {a for rect in clips for a in rect[::2]})
    for left, right in itertools.pairwise(cuts):
        bottom = y
        for top, end in sorted(
            (t, v) for l, t, u, v in clips if l <= left and right <= u
        ):
            if top > bottom:
                return False
            bottom = max(bottom, end)
        if bottom < b:
            return False
    return True


def coverage(label, area):
    """Geometric evidence only. A covered region is not a clearance judgment."""
    area = box(area, label["sample"])
    floor = []
    uncertain = False
    for region in label["regions"]:
        if not overlaps(region["box"], area):
            continue
        kind = region["kind"]
        if kind in HAZARDS:
            return "hazard"
        if kind == "unknown":
            uncertain = True
        if kind == "floor":
            floor.append(region["box"])
    return "floor" if not uncertain and covered(area, floor) else UNKNOWN


def reference(label):
    sample = label["sample"]
    areas = regions((sample["height"], sample["width"]), label["box"])
    names = ("area", "corridor") if label["box"] else ("corridor",)
    return dict(zip(names, areas, strict=True))


def annotation(sample, rows):
    frame = rows["0"]
    require(frame["kind"] == "frame")
    result = {"sample": sample, "regions": [], "box": None}
    for field, options in OPTIONS.items():
        value = frame[field] or UNKNOWN
        require(value == UNKNOWN or value in options)
        result[field] = value

    if result["target"] == "present":
        result["box"] = parse_box(frame["box"], sample)
    else:
        require(not frame["box"])
        require(
            all(result[k] == UNKNOWN for k in ("dry", "first", "last", "area_conflict"))
        )
    require((result["compatible"] == UNKNOWN) == (result["source"] == UNKNOWN))
    require(
        result["compatible"] != "yes"
        or result["surface"] not in {"rug", "carpet", "mixed"}
    )
    for key, row in rows.items():
        if key == "0":
            continue
        require(row["kind"] in REGIONS and not any(row[k] for k in OPTIONS))
        result["regions"].append(
            {"object": key, "kind": row["kind"], "box": parse_box(row["box"], sample)}
        )
    kinds = {r["kind"] for r in result["regions"]}
    for field in ("loose", "mark"):
        require((field in kinds) == (result[field] == "present"))
    require(bool(kinds & HAZARDS) == (result["hazards"] == "present"))
    require(("possible_liquid" in kinds) == (result["possible_liquid"] == "yes"))
    result["reference"] = {}
    for name, area in reference(result).items():
        status = coverage(result, area)
        conflict = result[name + "_conflict"]
        require(conflict != "no" or status != "hazard")
        require(conflict != "yes" or result["hazards"] != "absent")
        if status == UNKNOWN and conflict == "no":
            conflict = UNKNOWN
            result[name + "_conflict"] = UNKNOWN
        result["reference"][name] = {
            "box": area,
            "coverage": status,
            "conflict": conflict,
        }
    return result


def tasks(label):
    for field in OPTIONS:
        value = label[field]
        yield field, value if value != "occluded" else UNKNOWN
    yield (
        "floor",
        "annotated" if any(r["kind"] == "floor" for r in label["regions"]) else UNKNOWN,
    )
    for kind in sorted(HAZARDS):
        present = any(r["kind"] == kind for r in label["regions"])
        absent = (
            label["possible_liquid"] == "no"
            if kind == "possible_liquid"
            else label["hazards"] == "absent"
        )
        yield (
            "hazard." + kind,
            "present" if present else "absent" if absent else UNKNOWN,
        )
    for name in ("area", "corridor"):
        yield (
            "reference." + name,
            label["reference"].get(name, {}).get("coverage", UNKNOWN),
        )


class InvalidRows(ValueError):
    def __init__(self, summary):
        self.summary = summary
        super().__init__("invalid annotations")


def counts(labels, invalid=0):
    result = {}
    totals = defaultdict(Counter)
    for label in labels:
        for name, value in tasks(label):
            totals[name][value] += 1
    if not labels:
        empty = dict.fromkeys(OPTIONS, UNKNOWN)
        for name, _ in tasks(dict(empty, regions=[], reference={})):
            totals[name] = Counter()
    for name, values in totals.items():
        unsupported = values.pop(UNKNOWN, 0)
        n = sum(values.values())
        result[name] = {
            "eligible": n + unsupported + invalid,
            "labeled": n,
            "unsupported": unsupported,
            "invalid": invalid,
            "classes": dict(values) if n else None,
        }
    return result


def manifest(packet, audit):
    key = verify_run(audit, AUDIT_FILES)
    plan = read(audit / "plan.json")
    data = read(packet / "manifest.json")
    window = data["window"]
    clips = plan["windows"][window]["clips"]
    ticks = [i for clip in clips for i in clip]
    start, stop = WINDOWS[window]
    require(sorted(ticks) == list(range(start + int(start > 0), stop)))
    names = ["manifest.json", *(f"sheet-{i + 1:03}.png" for i in range(len(clips)))]
    if data["grid"]:
        names.extend(f"grid-{i + 1:04}.png" for i in range(len(ticks)))
    stamp = verify_run(packet, names)
    samples = {}
    for number, (sample, i) in enumerate(zip(data["samples"], ticks, strict=True), 1):
        require(set(sample) == set(BINDING))
        require(sample["version"] == VERSION + "-" + key and sample["window"] == window)
        require(sample["number"] == number and sample["tick_ns"] == i * STEP)
        require(
            all(
                sample[k] == plan["selected"][i][k]
                for k in ("tick_ns", "frame", "receipt_ns")
            )
        )
        samples[str(number)] = sample
    return samples, plan["windows"][window], (key, stamp)


def validate(packet, audit, out):
    packet, audit = checked(packet), checked(audit)
    with output(out) as root:
        samples, groups, stamps = manifest(packet, audit)
        path = packet / "review.csv"
        stamp = digest(path, 16 * MB)
        rows = defaultdict(dict)
        invalid = set()
        for row in csv_rows(path, 16 * MB):
            require(list(row) == FIELDS)
            number = row["number"]
            require(number in samples)
            key = row["object"]
            if (
                any(row[k] != str(samples[number][k]) for k in BINDING)
                or not re.fullmatch(r"0|[1-9][0-9]{0,2}", key)
                or key in rows[number]
                or len(rows[number]) >= 129
            ):
                invalid.add(number)
            else:
                rows[number][key] = row
        labels = []
        for n, sample in samples.items():
            if n in invalid:
                continue
            try:
                require("0" in rows[n])
                labels.append(annotation(sample, rows[n]))
            except ValueError:
                invalid.add(n)
        window = samples["1"]["window"]
        if invalid:
            raise InvalidRows({"window": window, "exact": counts(labels, len(invalid))})
        labels.sort(key=lambda label: label["sample"]["tick_ns"])
        visible = [i for i, label in enumerate(labels) if label["target"] == "present"]
        for key, extreme in (("first", min), ("last", max)):
            marked = [i for i, label in enumerate(labels) if label[key] == "yes"]
            if marked:
                require(marked == [extreme(visible)])
        enriched = {
            i
            for clip in groups["clips"]
            if set(clip).intersection(groups["onsets"])
            for i in clip
        }
        background = set(groups["background"])
        summary = {"window": window, "exact": counts(labels)}
        for name, group in (("enriched", enriched), ("fixed_background", background)):
            summary[name] = counts(
                [l for l in labels if l["sample"]["tick_ns"] // STEP in group]
            )
        require(stamp == digest(path, 16 * MB) and stamps == manifest(packet, audit)[2])
        write_json(root / "labels.json", labels)
        write_json(root / "counts.json", summary)
        seal(root)
    return summary


def read_labels(root, window):
    """Post-replay only. Exact join keys include the version and receipt."""
    root = checked(root)
    stamp = verify_run(root, RESULT_FILES)
    labels = read(root / "labels.json", 64 * MB)
    start, stop = WINDOWS[window]
    result = {}
    for i, label in zip(range(start + int(start > 0), stop), labels, strict=True):
        sample = label["sample"]
        require(sample["window"] == window and sample["tick_ns"] == i * STEP)
        result[tuple(sample[k] for k in BINDING)] = label
    require(stamp == verify_run(root, RESULT_FILES))
    return result


def main():
    parser = Parser(description=__doc__)
    for name in ("packet", "audit", "out"):
        parser.add_argument("--" + name, required=True)
    try:
        return validate(**vars(parser.parse_args()))
    except InvalidRows as error:
        print(json.dumps(error.summary))
        raise SystemExit(1) from None


if __name__ == "__main__":
    cli(main)
