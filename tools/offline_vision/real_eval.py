"""Score every arm on real test sequences or the sealed fictional natives.

Only aggregate.json holds shareable counts and rates. detail.jsonl keeps
per-example rows in the private run directory and is never shared.

    python real_eval.py real --manifest DIR --pin-manifest SHA --split test \
        --out PARENT/NAME [arms]
    python real_eval.py pack --plan DIR --plan-pin SHA --detector YOLOX_S \
        --out PARENT/NAME [arms]

Arms: --fixed15, --model RUN --pin SHA (fixed23), --fit RUN --fit-pin SHA
(family tune and common fits), --finetuned NAME RUN PIN (onnx_detector.load)
and --zero-shot NAME MODEL PATH [PIN] (zero_shot.load). The test split is
scored once per parent directory: a second attempt is refused and the first
result and its sealed marker are kept.
"""

import importlib
import json
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import fixtures
import floor_policy
import fresh_pack
import generate_family
import hazards
import review_packet as audit
import target
import target_compare
import target_tracking
import train_family
from debris_model import CLASSES as PRIOR_CLASSES
from debris_model import Model, versions
from family_pack import directory, save_manifest
from localio import MB, cv, np
from review_packet import require

VERSION = "real-eval-1"
SEED = 418
DRAWS = 1000
HOLD = "hold"
LIQUID = "liquid_stain"
RETURN_GAP_S = 1.0
LINK_IOU = 0.1
BINS = ("<64", "64-255", ">=256")
CLOCK = time.perf_counter_ns
# Truth classes per dataset. Real data has no crumb or mark class.
TRUTH = {"real": ("litter", LIQUID), "pack": PRIOR_CLASSES}
SCALES = {"real": ("416", "640"), "pack": ("native",)}
# Predictor class -> scored class. A class missing here is refused, never merged.
# "object" is a class-agnostic zero-shot box.
CORRESPONDENCE = {
    "real": {
        "litter": "litter",
        "loose": "litter",
        "object": "litter",
        "mark": "mark",
        LIQUID: HOLD,
    },
    "pack": {
        "loose": "loose",
        "litter": "loose",
        "object": "loose",
        "mark": "mark",
        LIQUID: HOLD,
    },
}
CAVEATS = {
    "real": [
        (
            "Real litter is scored against prior loose predictions and zero-shot boxes."
            " Prior loose was fitted to fictional crumbs and transfers poorly."
        ),
        (
            "Real liquid_stain truth expects a hold. Any non-hold positive centred on"
            " it is an unsafe call. Only a liquid_stain hold centred on it is a hit."
        ),
        (
            "Prior mark predictions centred on liquid count as a confusion and as"
            " unsafe calls, never as a hit."
        ),
        "Hits are centre-in-box because the real manifest carries no mask pixels.",
        (
            "Calls centred in an ignore box around a soft liquid mask edge, and on"
            " no labelled object, are don't-care for every class: neither a hit"
            " nor a false alert. A labelled liquid core inside a soft ring still"
            " scores."
        ),
        (
            "Returns and track leads use only sequences where that class is"
            " labelled on every frame. Other classes keep the sequence."
        ),
        (
            "The return proxy links objects by class and box IoU of at least 0.1"
            " because the real data has no track ids."
        ),
        (
            "A return is an object absent from labels for at least 1 s, from its"
            " first absent frame to the frame where it is visible again. The"
            " tracker restarts there and is scored on the next frame."
        ),
    ],
    "pack": [
        "Fictional natives keep the loose and mark classes. Hits are centre-in-mask.",
        "Fine-tuned litter predictions are scored as loose on the fictional pack.",
        "Size bins use native mask component areas, as fresh_pack does.",
    ],
}
LABEL = {LIQUID: "liquid"}
# The public aggregate never carries these keys.
PRIVATE_KEYS = {
    "id",
    "ids",
    "key",
    "path",
    "paths",
    "file",
    "files",
    "sha256",
    "hash",
    "hashes",
    "digest",
    "pin",
    "image",
    "images_list",
    "row",
    "rows",
    "example",
    "examples",
    "detail",
    "details",
    "box",
    "boxes",
    "sequence",
    "sequence_id",
    "scene",
    "group_id",
    "frame",
    "frame_id",
    "source_path",
    "license",
}
PUBLIC_TOP = {
    "version",
    "dataset",
    "split",
    "arms",
    "cards",
    "native_card",
    "correspondence",
    "caveats",
    "settings",
    "motion_authorized",
}
SAFE_TEXT = re.compile(r"[A-Za-z0-9 _.,;:()+<>=%'-]*")
# fresh_pack's confusion keys hold one slash between truth and prediction.
SAFE_KEY = re.compile(r"[A-Za-z0-9_<>=+.-]+(/[A-Za-z0-9_+-]+)?")
FILE = re.compile(r"(?i)\.(png|jpe?g|json|jsonl|txt|zip|onnx|pth|csv)\b")
HEX = re.compile(r"[0-9a-fA-F]{16,}")


def center(box):
    x, y = target.center(box)
    return int(x), int(y)


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / (
        (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    )


def size_bin(area):
    return BINS[0] if area < 64 else BINS[1] if area < 256 else BINS[2]


@dataclass
class Region:
    cls: str
    box: tuple | None
    area: dict = field(default_factory=dict)
    mask: np.ndarray | None = None

    def contains(self, xy):
        x, y = xy
        if self.mask is not None:
            h, w = self.mask.shape[:2]
            return bool(0 <= x < w and 0 <= y < h and self.mask[y, x])
        left, top, right, bottom = self.box
        return left <= x < right and top <= y < bottom


@dataclass
class Frame:
    """One labelled image. ``unknown`` lists classes that were not annotated."""

    key: str
    source: str
    group: str
    shape: tuple
    objects: list
    unknown: set
    ignore: list = field(default_factory=list)
    sequence: str | None = None
    order: int | None = None
    time: float | None = None

    def ignored(self, row):
        """Don't-care: centred in an ignore region and on no labelled object.

        A soft liquid ring's ignore box can enclose its liquid core, so a
        labelled object takes precedence over the ignore box.
        """
        xy = center(row[2])
        return any(
            (r.cls is None or r.cls == row[0]) and r.contains(xy) for r in self.ignore
        ) and not any(o.contains(xy) for o in self.objects)

    def truth(self):
        present = sorted({o.cls for o in self.objects})
        if present:
            return "+".join(LABEL.get(k, k) for k in present)
        return "unknown" if self.unknown else "clean"


def real_frame(row):
    """Convert one realdata.load row (manifest real-1) without reading pixels."""
    require(row["source"] in ("hd10k", "taco"))
    classes = TRUTH["real"]
    present = row["present"]
    require(set(present) == set(classes))
    objects = []
    for o in row["objects"]:
        require(o["class"] in classes and present[o["class"]] is True)
        box = tuple(float(v) for v in o["box"])
        require(len(box) == 4 and box[0] < box[2] and box[1] < box[3])
        objects.append(
            Region(o["class"], box, {s: float(o["area"][s]) for s in SCALES["real"]})
        )
    for k in classes:
        value = present[k]
        require(value is True or value is False or value == "unknown")
        require((value is True) == any(o.cls == k for o in objects))
    unknown = {k for k in classes if present[k] == "unknown"}
    clean = row["clean"]
    expected = False if objects else "unknown" if unknown else True
    require(clean == expected and type(clean) is type(expected))
    # Soft mask edges are don't-care for every call: neither a hit nor an alert.
    ignore = []
    for entry in row.get("ignore") or ():
        box = tuple(float(v) for v in entry["box"])
        require(entry["class"] in classes and len(box) == 4)
        require(box[0] < box[2] and box[1] < box[3])
        ignore.append(Region(None, box))
    sequence = row.get("sequence")
    if sequence is not None:
        require(isinstance(row["frame"], int) and isinstance(row["time_s"], float))
    return Frame(
        row["id"],
        row["source"],
        sequence or row["group"],
        (int(row["height"]), int(row["width"])),
        objects,
        unknown,
        ignore,
        sequence=sequence,
        order=row.get("frame"),
        time=row.get("time_s"),
    )


def pack_frame(key, sheet, view):
    """A rendered native view with fresh_pack's centre-in-mask convention."""
    objects, ignore, unknown = [], [], set()
    for k, mask, hidden, label in zip(
        PRIOR_CLASSES, view.visible, view.unknown, view.labels(), strict=True
    ):
        _, ids, stats, _ = cv.connectedComponentsWithStats(mask)
        for j in range(1, len(stats)):
            x, y, w, h, area = stats[j].tolist()
            objects.append(
                Region(k, (x, y, x + w, y + h), {"native": float(area)}, ids == j)
            )
        if hidden.any():
            ignore.append(Region(k, None, mask=hidden != 0))
        if label == -1:
            unknown.add(k)
    return Frame(key, "pack", sheet, view.image.shape[:2], objects, unknown, ignore)


class Output:
    """A normalized prediction. Rows are (scored class, score, box), best first."""

    def __init__(self, rows, abstain=None, prior=None, ns=0):
        self.rows = sorted(rows, key=lambda r: -r[1])
        self.abstain = abstain
        self.prior = prior
        self.ns = ns
        if self.abstain is None and any(r[0] == HOLD for r in self.rows):
            self.abstain = "liquid"

    def label(self):
        if self.abstain:
            return "abstain"
        return "+".join(sorted({LABEL.get(r[0], r[0]) for r in self.rows})) or "clean"


class PriorArm:
    """#15, #23 and #31/#32 peaks through fresh_pack's own predictor."""

    def __init__(self, name, model, ref):
        self.name, self.model, self.ref = name, model, ref
        self.kind = "prior"
        self.classes = ("loose",) if model is None else PRIOR_CLASSES

    def __call__(self, bgr):
        prior = fresh_pack.predict(self.name, self.model, bgr, target.Track(), self.ref)
        peaks = prior[0]
        rows = [(k, p["score"], p["box"]) for k, p in peaks.items() if p["positive"]]
        abstain = None if any(p["box"] for p in peaks.values()) else "no_candidate"
        return rows, abstain, prior

    def thresholds(self):
        return list(self.model.thresholds) if self.model else [0.60]


class PredictorArm:
    """Any object with predict(bgr) -> [(cls, score, box)] positives."""

    def __init__(self, name, predictor, kind, agnostic=False):
        self.name, self.predictor, self.kind = name, predictor, kind
        self.agnostic = agnostic
        self.classes = None

    def __call__(self, bgr):
        h, w = bgr.shape[:2]
        rows = []
        for cls, score, box in self.predictor.predict(bgr):
            box = tuple(float(v) for v in box)
            require(isinstance(cls, str) and 0 <= float(score) <= 1)
            require(len(box) == 4 and 0 <= box[0] < box[2] <= w)
            require(0 <= box[1] < box[3] <= h)
            rows.append(("object" if self.agnostic else cls, float(score), box))
        return rows, None, None

    def thresholds(self):
        return None


def single_thread():
    """OpenCV runs sequentially at 0 on every backend. GCD ignores 1."""
    cv.ocl.setUseOpenCL(False)
    cv.setNumThreads(0)
    require(cv.getNumThreads() == 1 and not cv.ocl.useOpenCL())


def infer(arm, bgr, dataset):
    # Plan and model loaders reset the thread count, so pin it per image.
    single_thread()
    begin = CLOCK()
    rows, abstain, prior = arm(bgr)
    ns = CLOCK() - begin
    mapping = CORRESPONDENCE[dataset]
    for row in rows:
        if row[0] not in mapping:
            raise ValueError("unmapped predictor class")
    return Output([(mapping[c], s, b) for c, s, b in rows], abstain, prior, ns)


def judge(frame, out, dataset):
    """Counts for one frame. Unknown classes never yield negatives."""
    c = Counter(frames=1)
    truth = frame.truth()
    c[f"confusion/{truth}/{out.label()}"] += 1
    if out.abstain:
        c["abstained"] += 1
        c["abstain/" + out.abstain] += 1
    for cls in {r[0] for r in out.rows}:
        c["calls/" + cls] += 1
    live = [r for r in out.rows if not frame.ignored(r)]
    c["ignored_calls"] += len(out.rows) - len(live)
    alerts = [r for r in live if r[0] != HOLD]
    if truth == "clean":
        c["clean"] += 1
        c["alerts"] += bool(alerts)
        c["clean_holds"] += bool(out.abstain)
    for k in TRUTH[dataset]:
        want = HOLD if k == LIQUID else k
        objects = [o for o in frame.objects if o.cls == k]
        calls = [center(r[2]) for r in live if r[0] == want]
        hits = [any(o.contains(xy) for xy in calls) for o in objects]
        c[k + "_tp"] += sum(hits)
        c[k + "_fn"] += len(hits) - sum(hits)
        stray = sum(not any(o.contains(xy) for o in objects) for xy in calls)
        if k in frame.unknown:
            c[k + "_unknown"] += 1
        else:
            # A wrong centre is both a false positive and a miss.
            c[k + "_fp"] += stray
            c[k + "_tn"] += not objects and not calls
        for o, hit in zip(objects, hits):
            for scale in SCALES[dataset]:
                b = f"{k}_bin/{scale}/{size_bin(o.area[scale])}"
                c[b] += 1
                c[b + "/hit"] += hit
    liquid = [o for o in frame.objects if o.cls == LIQUID]
    unsafe = [o for o in liquid if any(o.contains(center(r[2])) for r in alerts)]
    c["unsafe"] += len(unsafe)
    c["unsafe_frames"] += bool(unsafe)
    c["mark_on_liquid"] += sum(
        any(o.contains(center(r[2])) for o in liquid) for r in alerts if r[0] == "mark"
    )
    return c


def link(frames, k):
    """Tracks of class-k objects linked by IoU with each track's last box."""
    tracks = []
    for i, f in enumerate(frames):
        objects = [o for o in f.objects if o.cls == k]
        pairs = sorted(
            (
                (iou(t[-1][1].box, o.box), -a, -b)
                for a, t in enumerate(tracks)
                for b, o in enumerate(objects)
            ),
            reverse=True,
        )
        used_t, used_o = set(), set()
        for value, a, b in pairs:
            a, b = -a, -b
            if value < LINK_IOU:
                break
            if a in used_t or b in used_o:
                continue
            used_t.add(a)
            used_o.add(b)
            tracks[a].append((i, objects[b]))
        tracks.extend([(i, o)] for b, o in enumerate(objects) if b not in used_o)
    return tracks


def gap(frames, before, after):
    """Seconds an object was absent: first absent frame to its return."""
    if after <= before + 1:
        return 0.0
    return frames[after].time - frames[before + 1].time


def top(frame, out, want):
    calls = [r for r in out.rows if r[0] == want and not frame.ignored(r)]
    return calls[0][2] if calls else None


def sequence_counts(frames, outputs, dataset):
    """Return proxy and first-detection lead per class fully labelled throughout."""
    c, leads = Counter(), defaultdict(list)
    for k in TRUTH[dataset]:
        want = HOLD if k == LIQUID else k
        if any(k in f.unknown for f in frames):
            c[k + "_sequences_skipped"] += 1
            continue
        c[k + "_sequences"] += 1

        def hit(i, obj, want=want):
            return any(
                obj.contains(center(r[2]))
                for r in outputs[i].rows
                if r[0] == want and not frames[i].ignored(r)
            )

        for track in link(frames, k):
            runs = [[track[0]]]
            for prev, cur in zip(track, track[1:]):
                if gap(frames, prev[0], cur[0]) >= RETURN_GAP_S - 1e-9:
                    runs.append([cur])
                    # The existing two-hit tracker restarts at the return.
                    j = cur[0]
                    following = [e for e in track if e[0] == j + 1]
                    if not following:
                        c[k + "_returns_unscored"] += 1
                        continue
                    c[k + "_returns"] += 1
                    tracker = target.Track()
                    tracker.update(top(frames[j], outputs[j], want), frames[j].shape)
                    box = top(frames[j + 1], outputs[j + 1], want)
                    count, _, _ = tracker.update(box, frames[j + 1].shape)
                    c[k + "_reacquired"] += int(
                        count >= 2 and hit(j, cur[1]) and hit(j + 1, following[0][1])
                    )
                else:
                    runs[-1].append(cur)
            for run in runs:
                c[k + "_tracks"] += 1
                first = next((i for i, o in run if hit(i, o)), None)
                if first is not None:
                    c[k + "_tracks_detected"] += 1
                    leads[k].append(run[-1][0] - first)
    return c, leads


def ratio(n, d):
    return n / d if d else None


class Bootstrap:
    """Whole-group resampling with the fresh_pack seed and draw count."""

    def __init__(self, groups):
        self.groups = list(groups.values())
        n = len(self.groups)
        self.weights = (
            np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=DRAWS)
            if n > 1
            else None
        )

    def __call__(self, num, den):
        if self.weights is None:
            return None
        hits = self.weights @ np.array([g[num] for g in self.groups])
        total = self.weights @ np.array([sum(g[k] for k in den) for g in self.groups])
        valid = total > 0
        if not valid.any():
            return None
        return np.percentile(hits[valid] / total[valid], [2.5, 97.5]).tolist()


def card(groups, leads, times, dataset, sequences):
    c = Counter()
    for counts in groups.values():
        c.update(counts)
    boot = Bootstrap(groups)
    report = dict(
        groups=len(groups),
        frames=c["frames"],
        confusion=defaultdict(dict),
        abstention=dict(
            frames=c["abstained"],
            rate=ratio(c["abstained"], c["frames"]),
            rate_95=boot("abstained", ["frames"]),
            reasons={
                k[8:]: v for k, v in sorted(c.items()) if k.startswith("abstain/")
            },
        ),
        clean=dict(
            frames=c["clean"],
            alerts=c["alerts"],
            alert_rate=ratio(c["alerts"], c["clean"]),
            alert_rate_95=boot("alerts", ["clean"]),
            holds=c["clean_holds"],
        ),
        calls={k[6:]: v for k, v in sorted(c.items()) if k.startswith("calls/")},
        ignored_calls=c["ignored_calls"],
        classes={},
    )
    for key, value in sorted(c.items()):
        if key.startswith("confusion/"):
            _, truth, pred = key.split("/")
            report["confusion"][truth][pred] = value
    report["confusion"] = dict(report["confusion"])
    for k in TRUTH[dataset]:
        tp, fp, fn = (c[k + s] for s in ("_tp", "_fp", "_fn"))
        stats = dict(
            tp=tp,
            fp=fp,
            fn=fn,
            tn=c[k + "_tn"],
            unknown=c[k + "_unknown"],
            precision=ratio(tp, tp + fp),
            precision_95=boot(k + "_tp", [k + "_tp", k + "_fp"]),
            recall=ratio(tp, tp + fn),
            recall_95=boot(k + "_tp", [k + "_tp", k + "_fn"]),
            bins={},
        )
        for scale in SCALES[dataset]:
            stats["bins"][scale] = {}
            for b in BINS:
                n = c[f"{k}_bin/{scale}/{b}"]
                hits = c[f"{k}_bin/{scale}/{b}/hit"]
                stats["bins"][scale][b] = (
                    dict(objects=n, hits=hits, recall=hits / n) if n else None
                )
        if sequences:
            returns = c[k + "_returns"]
            stats["returns"] = dict(
                sequences=c[k + "_sequences"],
                sequences_skipped=c[k + "_sequences_skipped"],
                events=returns,
                unscored=c[k + "_returns_unscored"],
                reacquired=c[k + "_reacquired"],
                recall=ratio(c[k + "_reacquired"], returns),
                recall_95=boot(k + "_reacquired", [k + "_returns"]),
            )
            lead = leads.get(k, [])
            stats["tracks"] = dict(
                count=c[k + "_tracks"],
                detected=c[k + "_tracks_detected"],
                lead_frames_median=float(np.median(lead)) if lead else None,
                lead_frames_mean=float(np.mean(lead)) if lead else None,
            )
        else:
            stats["returns"] = stats["tracks"] = None
        report["classes"][k] = stats
    if LIQUID in TRUTH[dataset]:
        objects = c[LIQUID + "_tp"] + c[LIQUID + "_fn"]
        report["liquid"] = dict(
            objects=objects,
            unsafe=c["unsafe"],
            unsafe_rate=ratio(c["unsafe"], objects),
            unsafe_95=boot("unsafe", [LIQUID + "_tp", LIQUID + "_fn"]),
            unsafe_frames=c["unsafe_frames"],
            mark_on_liquid=c["mark_on_liquid"],
        )
    report["timing"] = dict(
        images=len(times),
        threads=1,
        median_ns=float(np.median(times)) if times else None,
        p95_ns=float(np.percentile(times, 95)) if times else None,
    )
    return report


def score(frames, arms, dataset, detail, prior_card=None):
    """frames yields (Frame, image, view or None). Returns per-arm cards."""
    groups = {a: defaultdict(Counter) for a in arms}
    by_source = {a: defaultdict(lambda: defaultdict(Counter)) for a in arms}
    times = {a: [] for a in arms}
    seqs = defaultdict(list)
    for frame, image, view in frames:
        for name, arm in arms.items():
            out = infer(arm, image, dataset)
            times[name].append(out.ns)
            counts = judge(frame, out, dataset)
            groups[name][frame.group].update(counts)
            by_source[name][frame.source][frame.group].update(counts)
            if prior_card is not None and out.prior is not None:
                prior_card(name, frame, view, out.prior, image)
            detail.write(
                json.dumps(
                    dict(
                        id=frame.key,
                        arm=name,
                        truth=frame.truth(),
                        prediction=out.label(),
                        abstain=out.abstain,
                        rows=[[c, s, list(b)] for c, s, b in out.rows],
                        ns=out.ns,
                    )
                )
                + "\n"
            )
            if frame.sequence is not None:
                seqs[frame.sequence].append((frame, name, out))
    leads = {a: defaultdict(list) for a in arms}
    complete = 0
    for items in seqs.values():
        frames_by_arm = defaultdict(list)
        for frame, name, out in items:
            frames_by_arm[name].append((frame, out))
        complete += 1
        for name, pairs in frames_by_arm.items():
            pairs.sort(key=lambda p: p[0].order)
            ordered = [p[0] for p in pairs]
            require([f.order for f in ordered] == list(range(len(ordered))))
            require(all(a.time < b.time for a, b in zip(ordered, ordered[1:])))
            counts, found = sequence_counts(ordered, [p[1] for p in pairs], dataset)
            group = ordered[0].group
            groups[name][group].update(counts)
            by_source[name][ordered[0].source][group].update(counts)
            for k, v in found.items():
                leads[name][k].extend(v)
    cards = {}
    for name in arms:
        cards[name] = card(groups[name], leads[name], times[name], dataset, complete)
        if dataset == "real":
            cards[name]["sources"] = {
                s: card(g, {}, [], dataset, 0)
                for s, g in sorted(by_source[name].items())
            }
            for sub in cards[name]["sources"].values():
                for stats in sub["classes"].values():
                    stats.pop("returns")
                    stats.pop("tracks")
                sub.pop("timing")
        cards[name]["sequences"] = complete
    return cards


def check_public(value, path=()):
    """Reject ids, paths, hashes and per-example fields in the shared aggregate."""
    if not path:
        require(isinstance(value, dict) and set(value) <= PUBLIC_TOP)
    if isinstance(value, dict):
        for k, v in value.items():
            require(isinstance(k, str) and SAFE_KEY.fullmatch(k))
            require(k.lower() not in PRIVATE_KEYS and not HEX.search(k))
            require(not FILE.search(k))
            check_public(v, (*path, k))
    elif isinstance(value, list):
        require(len(value) <= 64)
        for v in value:
            require(not isinstance(v, (dict, list)))
            check_public(v, (*path, "item"))
    elif isinstance(value, str):
        require(len(value) <= 240 and SAFE_TEXT.fullmatch(value))
        require(not HEX.search(value) and not FILE.search(value))
    else:
        require(value is None or isinstance(value, (bool, int, float)))
    return value


def prior_arms(args):
    """Load #15, #23 and #31/#32 only through their verified loaders."""
    ref = target_tracking.Reference.build(fixtures.scene(), None)
    arms = {}
    if args.fixed15:
        arms["fixed15"] = PriorArm("fixed15", None, ref)
    if args.model or args.pin:
        directory(args.model, True)
        model = target_compare.checkpoint(args.model, args.pin)
        require(model and model.thresholds == floor_policy.THRESHOLDS)
        arms["fixed23"] = PriorArm("fixed23", model, ref)
    if args.fit or args.fit_pin:
        for size in train_family.SIZES:
            model = train_family.load(args.fit, args.fit_pin, size)
            arms[f"family{size}_tune"] = PriorArm(f"family{size}_tune", model, ref)
            common = Model(model.forests, floor_policy.THRESHOLDS)
            arms[f"family{size}_common"] = PriorArm(f"family{size}_common", common, ref)
    return arms


def detector_arms(args):
    arms = {}
    for name, run, pin in args.finetuned or ():
        predictor = importlib.import_module("onnx_detector").load(Path(run), pin)
        arms[name] = PredictorArm(name, predictor, "finetuned")
    for item in args.zero_shot or ():
        require(len(item) in (3, 4))
        name, model, path, *pin = item
        predictor = importlib.import_module("zero_shot").load(
            model, Path(path), pin=pin[0] if pin else None
        )
        arms[name] = PredictorArm(name, predictor, "zero_shot", agnostic=True)
    return arms


def real_frames(manifest, pin, split):
    realdata = importlib.import_module("realdata")
    rows = [r for r in realdata.load(manifest, pin) if r["split"] == split]
    rows = [r for r in rows if r["source"] != "pack"]
    require(rows)
    for row in rows:
        frame = real_frame(row)
        image = realdata.image(row)
        require(image.shape[:2] == frame.shape and image.dtype == np.uint8)
        yield frame, image, None


def pack_frames(plan, pin):
    info, _ = generate_family.open_plan(plan, pin)
    sheets = {r["id"]: r["sheet"] for r in info["rows"]}
    for p, view in generate_family.stream(plan, pin, "test", "native"):
        yield pack_frame(p["checksum"], sheets[p["source"]], view), view.image, view


class NativeCard:
    """fresh_pack's native card from the same prior predictions."""

    def __init__(self, detector):
        self.detector = detector
        self.sheets = defaultdict(lambda: defaultdict(Counter))
        self.last = None, None

    def __call__(self, arm, frame, view, prior, image):
        if self.last[0] is not frame:
            self.last = frame, self.detector.infer(image)
        objects, problem = self.last[1]
        require(problem is None)
        fresh_pack.record(
            self.sheets[arm][frame.group],
            view,
            view,
            prior,
            objects,
            None,
            (1, 0),
            False,
        )

    def cards(self):
        return {arm: fresh_pack.card(s, arm) for arm, s in self.sheets.items()}


def seal_parent(out, dataset):
    return out.parent / f"real-eval-{dataset}-test.json"


def run(args):
    dataset = args.command
    split = "test" if dataset == "pack" else args.split
    paths = [audit.checked(v) for v in vars(args).values() if isinstance(v, Path)]
    out = audit.checked(args.out)
    require(paths.count(out) == 1 and not any(p in out.parents for p in paths))
    marker = seal_parent(out, dataset)
    if split == "test" and marker.exists():
        raise FileExistsError("test split already scored here")
    arms = {**prior_arms(args), **detector_arms(args)}
    require(arms)
    detector = None
    if dataset == "pack" and any(a.kind == "prior" for a in arms.values()):
        require(audit.digest(args.detector, 40 * MB) == hazards.SHA)
        detector = hazards.Detector(args.detector)
        require(detector.problem is None)
    source_pin = args.pin_manifest if dataset == "real" else args.plan_pin
    lock = dict(
        version=VERSION,
        dataset=dataset,
        split=split,
        source_pin=source_pin,
        code={p.name: audit.digest(p) for p in Path(__file__).parent.glob("*.py")},
        versions=versions(),
        threads=1,
        opencl=False,
        arms={k: dict(kind=a.kind, thresholds=a.thresholds()) for k, a in arms.items()},
    )
    single_thread()
    with audit.output(out) as root:
        if split == "test":
            with marker.open("x") as f:
                json.dump(
                    dict(
                        version=VERSION,
                        dataset=dataset,
                        source_pin=source_pin,
                        run=out.name,
                        arms=sorted(arms),
                    ),
                    f,
                )
        save_manifest(root / "settings.json", lock)
        native = NativeCard(detector) if detector else None
        if dataset == "real":
            frames = real_frames(args.manifest, args.pin_manifest, split)
        else:
            frames = pack_frames(args.plan, args.plan_pin)
        with (root / "detail.jsonl").open("x") as detail:
            cards = score(frames, arms, dataset, detail, native)
        result = public(dataset, split, arms, cards, native)
        save_manifest(root / "aggregate.json", result)
        audit.seal(root)
    return dict(version=VERSION, dataset=dataset, split=split, complete=True)


def public(dataset, split, arms, cards, native=None):
    result = dict(
        version=VERSION,
        dataset=dataset,
        split=split,
        arms={k: a.kind for k, a in arms.items()},
        cards=cards,
        correspondence=dict(
            predicted=CORRESPONDENCE[dataset],
            truth={k: HOLD if k == LIQUID else k for k in TRUTH[dataset]},
            return_gap_s=RETURN_GAP_S,
            link_iou=LINK_IOU,
        ),
        caveats=CAVEATS[dataset],
        settings=dict(seed=SEED, draws=DRAWS, threads=1, opencl=False),
        motion_authorized=False,
    )
    if native is not None:
        result["native_card"] = native.cards()
    return check_public(json.loads(json.dumps(result, allow_nan=False)))


def main():
    parser = audit.Parser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("real", "pack"):
        sub = commands.add_parser(name)
        sub.add_argument("--out", type=Path, required=True)
        if name == "real":
            sub.add_argument("--manifest", type=Path, required=True)
            sub.add_argument("--pin-manifest", required=True)
            sub.add_argument(
                "--split", choices=("train", "tune", "test"), default="test"
            )
        else:
            sub.add_argument("--plan", type=Path, required=True)
            sub.add_argument("--plan-pin", required=True)
            sub.add_argument("--detector", type=Path)
        sub.add_argument("--fixed15", action="store_true")
        sub.add_argument("--model", type=Path)
        sub.add_argument("--pin")
        sub.add_argument("--fit", type=Path)
        sub.add_argument("--fit-pin")
        sub.add_argument("--finetuned", nargs=3, action="append")
        sub.add_argument("--zero-shot", nargs="+", action="append")
    return run(parser.parse_args())


if __name__ == "__main__":
    audit.cli(main)
