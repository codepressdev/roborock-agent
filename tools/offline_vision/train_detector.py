"""Fine-tune YOLOX-Nano locally from the verified COCO checkpoint.

Training reads pinned manifests through `realdata.load` / `realdata.image`, never
loads a test row, chooses the input size, the stopping epoch and per-class
thresholds on the tune split only, then exports ONNX (decode outside the graph)
for OpenCV DNN and verifies the export in a fresh process. A detection is a
candidate only. Nothing here moves a robot or authorizes anything.

    train_detector.py --arm real --allow-unlicensed hd10k \\
        --manifest HD10K_DIR --manifest-sha256 PIN \\
        --manifest TACO_DIR --manifest-sha256 PIN \\
        --weights yolox_nano.pth --weights-sha256 PIN --out RUN
    train_detector.py --verify RUN --sha256 ONNX_PIN

Torch is imported only for training, so --verify runs in the replay env.
"""

import argparse
import copy
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import detector_weights
import onnx_detector
from localio import cv, np, run_dir, write_json

VERSION = onnx_detector.VERSION
OPSET = 11
SIZES = (416, 640)
FLOOR = 0.01
HOLD_CLASSES = frozenset({"liquid_stain"})
DEFAULT_MAX_FALSE_HOLD_RATE = 0.05
CLASS_ORDER = ("litter", "liquid_stain", "loose", "mark")
SOURCE_CLASSES = {
    "hd10k": ("litter", "liquid_stain"),
    "taco": ("litter",),
    "pack": ("loose", "mark"),
}
REAL_CLASSES = {"litter", "liquid_stain"}
PACK_CLASSES = {"loose", "mark"}
ARMS = {
    "real": {"sources": ("hd10k", "taco"), "needs_hd10k": False},
    "real_hd10k": {"sources": ("hd10k",), "needs_hd10k": True},
    "real_taco": {"sources": ("taco",), "needs_hd10k": False},
    "real_fict": {"sources": ("hd10k", "taco", "pack"), "needs_hd10k": False},
    "fict": {"sources": ("pack",), "needs_hd10k": False},
}
CODE = (
    "train_detector.py",
    "onnx_detector.py",
    "detector_weights.py",
    "hazards.py",
    "localio.py",
    "family_pack.py",
    "yolox_vendor/__init__.py",
    "yolox_vendor/boxes.py",
    "yolox_vendor/darknet.py",
    "yolox_vendor/losses.py",
    "yolox_vendor/network_blocks.py",
    "yolox_vendor/yolo_head.py",
    "yolox_vendor/yolo_pafpn.py",
    "yolox_vendor/yolox.py",
)
HERE = Path(__file__).resolve().parent


def plan(arm, allow, manifest, pack):
    """Sources and classes for an arm, or why it is unavailable."""
    spec = ARMS[arm]
    sources = list(spec["sources"])
    if "pack" in sources and not pack:
        raise ValueError(f"{arm} needs --pack-manifest and --pack-sha256")
    if set(sources) - {"pack"} and not manifest:
        raise ValueError(f"{arm} needs --manifest DIR --manifest-sha256 PIN")
    unavailable = []
    if "hd10k" in sources and "hd10k" not in allow:
        sources.remove("hd10k")
        unavailable.append("hd10k")
    status = "unavailable" if spec["needs_hd10k"] and unavailable else "planned"
    classes = [
        c for c in CLASS_ORDER if any(c in SOURCE_CLASSES[s] for s in sources)
    ]
    return {
        "arm": arm,
        "status": status,
        "sources": sources,
        "classes": classes,
        "unavailable": unavailable,
    }


def present(row, cls):
    return row.get("present", {}).get(cls, "unknown")


def check_row(row):
    allowed = PACK_CLASSES if row["source"] == "pack" else REAL_CLASSES
    for o in row["objects"]:
        if o["class"] not in allowed:
            raise ValueError("unexpected object class " + str(o["class"]))
        left, top, right, bottom = o["box"]
        if not (0 <= left < right and 0 <= top < bottom):
            raise ValueError("invalid box")
    for g in row.get("ignore", []):
        if g["class"] not in allowed:
            raise ValueError("unexpected ignore class")


def select(rows, sources, classes):
    """Train and tune rows with at least one annotated arm class.

    Test rows are counted from manifest metadata only and never loaded. A row
    whose arm classes are all "unknown" (an unlabelled key-frame) is dropped:
    it is never used as a clean negative.
    """
    keep = {"train": [], "tune": []}
    dropped = {"test_rows": 0, "other_source": 0, "all_unknown": 0}
    test = {c: 0 for c in classes}
    for r in rows:
        check_row(r)
        if r["source"] not in sources:
            dropped["other_source"] += 1
            continue
        if r["split"] == "test":
            dropped["test_rows"] += 1
            for o in r["objects"]:
                if o["class"] in test:
                    test[o["class"]] += 1
            continue
        if r["split"] not in keep:
            raise ValueError("split")
        own = [c for c in classes if c in SOURCE_CLASSES[r["source"]]]
        objs = [o for o in r["objects"] if o["class"] in own]
        if not objs and all(present(r, c) not in (True, False) for c in own):
            dropped["all_unknown"] += 1
            continue
        keep[r["split"]].append(r)
    return keep, dropped, test


def known(row, classes):
    """1 where the class was annotated for this row (True or False)."""
    own = SOURCE_CLASSES[row["source"]]
    return [
        float(
            c in own
            and (
                present(row, c) in (True, False)
                or any(o["class"] == c for o in row["objects"])
            )
        )
        for c in classes
    ]


def counts(split_rows, classes):
    out = {}
    for split, rows in split_rows.items():
        out[split] = {
            "images": len(rows),
            "clean": sum(r.get("clean") is True for r in rows),
            "objects": {
                c: sum(o["class"] == c for r in rows for o in r["objects"])
                for c in classes
            },
            "present": {
                c: {
                    str(k): sum(present(r, c) == k for r in rows)
                    for k in (True, False, "unknown")
                }
                for c in classes
            },
            "sources": {
                s: sum(r["source"] == s for r in rows)
                for s in sorted({r["source"] for r in rows})
            },
        }
    return out


# ---------------------------------------------------------------- tune metric


def inside(box, x, y):
    return box[0] <= x < box[2] and box[1] <= y < box[3]


def outcomes(dets, row, cls):
    """Hit scores, false-alert scores and positives for one class on one row.

    A hit is a detection whose centre lies inside an unmatched box of the
    class. Centres in an ignore region are not counted. Rows where the class
    was not annotated return None.
    """
    gts = [o["box"] for o in row["objects"] if o["class"] == cls]
    if not gts and present(row, cls) not in (True, False):
        return None
    if cls not in SOURCE_CLASSES[row["source"]]:
        return None
    ignores = [g["box"] for g in row.get("ignore", []) if g["class"] == cls]
    used = set()
    hits, alerts = [], []
    for c, score, b in sorted((d for d in dets if d[0] == cls), key=lambda d: -d[1]):
        x, y = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        match = next(
            (i for i, g in enumerate(gts) if i not in used and inside(g, x, y)), None
        )
        if match is not None:
            used.add(match)
            hits.append(score)
        elif not any(inside(g, x, y) for g in ignores):
            alerts.append(score)
    return hits, alerts, len(gts)


def _non_ignored_alerts(dets, row, cls):
    ignores = [g["box"] for g in row.get("ignore", []) if g["class"] == cls]
    alerts = []
    for c, score, b in dets:
        if c != cls:
            continue
        x, y = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if not any(inside(g, x, y) for g in ignores):
            alerts.append(float(score))
    return alerts


def thresholds(
    per_row,
    rows,
    classes,
    *,
    max_false_hold_rate=None,
    hold_classes=HOLD_CLASSES,
    min_uncalibrated_hold_score=None,
    details=None,
):
    """Per-class F1-optimal score thresholds from tune rows only.

    A class with no tune positives, or with no threshold giving a hit, gets
    None and is never emitted. When `max_false_hold_rate` is given (opt-in v2
    calibration), any class in `hold_classes` (default: `liquid_stain`) is
    restricted to thresholds whose frame-level false-hold rate on negative tune
    rows is at most `max_false_hold_rate`. If no negative tune rows exist for a
    hold class, it is disabled (`None`, status `uncalibrated_hold_disabled`)
    unless `min_uncalibrated_hold_score` supplies an explicit score floor (with
    precision >= 0.5).
    """
    if any(r["split"] != "tune" for r in rows):
        raise ValueError("thresholds come from tune rows only")
    if max_false_hold_rate is not None and not (0.0 <= max_false_hold_rate <= 1.0):
        raise ValueError("max_false_hold_rate must be in [0, 1]")
    if min_uncalibrated_hold_score is not None and not (
        0.0 < min_uncalibrated_hold_score <= 1.0
    ):
        raise ValueError("min_uncalibrated_hold_score must be in (0, 1]")
    limits, f1s = {}, {}
    for c in classes:
        is_hold = max_false_hold_rate is not None and c in hold_classes
        hits, alerts, positives = [], [], 0
        neg_peaks = []
        for dets, r in zip(per_row, rows, strict=True):
            o = outcomes(dets, r, c)
            if o is not None:
                hits += o[0]
                alerts += o[1]
                positives += o[2]
                if is_hold and o[2] == 0 and present(r, c) is False:
                    neg_peaks.append(max(o[1]) if o[1] else -1.0)
            elif (
                is_hold
                and present(r, c) is False
                and not any(obj["class"] == c for obj in r["objects"])
            ):
                row_alerts = _non_ignored_alerts(dets, r, c)
                neg_peaks.append(max(row_alerts) if row_alerts else -1.0)
        limits[c] = f1s[c] = None
        if not positives:
            if details is not None:
                details[c] = {
                    "status": "no_positives",
                    "negative_rows": len(neg_peaks),
                    "false_hold_rate": None,
                    "max_false_hold_rate": max_false_hold_rate if is_hold else None,
                }
            continue
        if is_hold and not neg_peaks and min_uncalibrated_hold_score is None:
            f1s[c] = 0.0
            if details is not None:
                details[c] = {
                    "status": "uncalibrated_hold_disabled",
                    "reason": "no_negative_tune_rows",
                    "negative_rows": 0,
                    "false_hold_rate": None,
                    "max_false_hold_rate": max_false_hold_rate,
                }
            continue
        h = np.sort(np.array(hits, float))
        a = np.sort(np.array(alerts, float))
        neg_arr = np.sort(np.array(neg_peaks, float)) if (is_hold and neg_peaks) else None
        best = 0.0
        best_fhr = None
        for t in sorted(set(hits), reverse=True):
            cand = max(1e-6, float(t) - 1e-6)
            tp = len(h) - int(np.searchsorted(h, t))
            fp = len(a) - int(np.searchsorted(a, t))
            if is_hold:
                if neg_arr is not None:
                    false_holds = len(neg_arr) - int(
                        np.searchsorted(neg_arr, cand, side="left")
                    )
                    fhr = false_holds / len(neg_arr)
                    if fhr > max_false_hold_rate:
                        continue
                else:
                    prec = tp / (tp + fp) if (tp + fp) else 0.0
                    if cand < min_uncalibrated_hold_score or prec < 0.5:
                        continue
                    fhr = None
            f1 = 2 * tp / (2 * tp + fp + positives - tp)
            if f1 > best:
                best, limits[c] = f1, cand
                best_fhr = fhr if is_hold else None
        f1s[c] = best
        if details is not None:
            if limits[c] is None:
                details[c] = {
                    "status": "uncalibrated_hold_disabled" if is_hold else "no_hits",
                    "reason": (
                        "false_hold_rate_exceeded"
                        if is_hold and neg_peaks
                        else "below_uncalibrated_floor"
                        if is_hold
                        else "no_hits"
                    ),
                    "negative_rows": len(neg_peaks),
                    "false_hold_rate": None,
                    "max_false_hold_rate": max_false_hold_rate if is_hold else None,
                }
            else:
                details[c] = {
                    "status": "calibrated",
                    "negative_rows": len(neg_peaks),
                    "false_hold_rate": best_fhr,
                    "max_false_hold_rate": max_false_hold_rate if is_hold else None,
                }
    return limits, f1s


def metric(f1s):
    values = [v for v in f1s.values() if v is not None]
    return sum(values) / len(values) if values else None


# ---------------------------------------------------------------- images


def padded(img, size):
    """The uint8 canvas inside hazards.letterbox(img, size, swap=False)."""
    h, w = img.shape[:2]
    scale = size / max(h, w)
    x, y = int(w * scale), int(h * scale)
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[:y, :x] = cv.resize(img, (x, y))
    return canvas, (x / w, y / h)


class Sample:
    def __init__(self, row, classes):
        index = {c: i for i, c in enumerate(classes)}
        objs = [o for o in row["objects"] if o["class"] in index]
        self.row = row
        self.boxes = np.array([o["box"] for o in objs], np.float32).reshape(-1, 4)
        self.labels = np.array([index[o["class"]] for o in objs], np.float32)
        self.known = known(row, classes)
        self.ignore = np.array(
            [g["box"] for g in row.get("ignore", []) if g["class"] in index],
            np.float32,
        ).reshape(-1, 4)
        self.jpeg = None
        self.scale = 1.0
        self.shape = None


def cache(samples, image, longest):
    """Decode each verified image once; keep a JPEG of bounded size in memory."""
    for s in samples:
        img = image(s.row)
        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
            raise ValueError("BGR uint8 required")
        h, w = img.shape[:2]
        s.shape = img.shape
        s.scale = min(1.0, longest / max(h, w))
        if s.scale < 1:
            img = cv.resize(
                img,
                (max(1, round(w * s.scale)), max(1, round(h * s.scale))),
                interpolation=cv.INTER_AREA,
            )
        ok, enc = cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise ValueError("encode")
        s.jpeg = enc.tobytes()


def hsv(img, rng, gains=(5, 30, 30)):
    """YOLOX-style HSV jitter (hue in OpenCV's 0-179 units)."""
    dh, ds, dv = (rng.uniform(-1, 1, 3) * gains).astype(np.int16)
    h, s, v = cv.split(cv.cvtColor(img, cv.COLOR_BGR2HSV).astype(np.int16))
    h = (h + dh) % 180
    s = np.clip(s + ds, 0, 255)
    v = np.clip(v + dv, 0, 255)
    return cv.cvtColor(cv.merge([h, s, v]).astype(np.uint8), cv.COLOR_HSV2BGR)


def augment(s, size, rng):
    """Flip, mild scale and HSV on one image. No mosaic and no mixing."""
    img = cv.imdecode(np.frombuffer(s.jpeg, np.uint8), cv.IMREAD_COLOR)
    h, w = img.shape[:2]
    r = size / max(h, w) * rng.uniform(0.75, 1.25)
    nw, nh = max(1, round(w * r)), max(1, round(h * r))
    img = cv.resize(img, (nw, nh))
    k = r * s.scale
    boxes = s.boxes * k
    ignore = s.ignore * k
    if rng.random() < 0.5:
        img = img[:, ::-1]
        boxes[:, [0, 2]] = nw - boxes[:, [2, 0]]
        ignore[:, [0, 2]] = nw - ignore[:, [2, 0]]
    img = hsv(np.ascontiguousarray(img), rng)
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[: min(nh, size), : min(nw, size)] = img[:size, :size]
    boxes = np.clip(boxes, 0, size)
    ignore = np.clip(ignore, 0, size)
    ok = (boxes[:, 2] - boxes[:, 0] >= 2) & (boxes[:, 3] - boxes[:, 1] >= 2)
    return canvas, boxes[ok], s.labels[ok], ignore


def cxcywh(b):
    return np.column_stack(
        [(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]]
    )


def batch(samples, size, rng, torch, device):
    items = [augment(s, size, rng) for s in samples]
    most = max(1, max(len(i[1]) for i in items))
    regions = max(1, max(len(i[3]) for i in items))
    imgs = np.stack([i[0].transpose(2, 0, 1) for i in items]).astype(np.float32)
    labels = np.zeros((len(items), most, 5), np.float32)
    ignore = np.zeros((len(items), regions, 4), np.float32)
    for j, (_, boxes, cls, ign) in enumerate(items):
        labels[j, : len(boxes), 0] = cls
        labels[j, : len(boxes), 1:] = cxcywh(boxes)
        if len(ign):
            ignore[j, : len(ign)] = cxcywh(ign)
    known_mask = np.array([s.known for s in samples], np.float32)
    as_t = lambda a: torch.from_numpy(a).to(device)  # noqa: E731
    return as_t(imgs), as_t(labels), as_t(known_mask), as_t(ignore)


class Tune:
    """Lossless letterboxed tune canvases for one input size."""

    def __init__(self, samples, image, size):
        self.rows = [s.row for s in samples]
        self.items = []
        for s in samples:
            img = image(s.row)
            canvas, scales = padded(img, size)
            ok, enc = cv.imencode(".png", canvas)
            if not ok:
                raise ValueError("encode")
            self.items.append((enc.tobytes(), scales, img.shape))


def predict_tune(
    model, tune, size, classes, torch, device, chunk=16, multi_label=False
):
    """Detections per tune row, and how many rows gave invalid model output."""
    model.eval()
    found = []
    invalid = 0
    with torch.no_grad():
        for i in range(0, len(tune.items), chunk):
            part = tune.items[i : i + chunk]
            imgs = np.stack(
                [
                    cv.imdecode(np.frombuffer(p, np.uint8), cv.IMREAD_COLOR).transpose(2, 0, 1)
                    for p, _, _ in part
                ]
            ).astype(np.float32)
            out = model(torch.from_numpy(imgs).to(device)).float().cpu().numpy()
            for pred, (_, scales, shape) in zip(out, part):
                try:
                    rows = onnx_detector.yolox_rows(
                        pred[None],
                        scales,
                        shape,
                        size,
                        classes,
                        FLOOR,
                        multi_label=multi_label,
                    )
                except (ValueError, OverflowError):
                    rows = []
                    invalid += 1
                found.append(rows)
    return found, invalid


# ---------------------------------------------------------------- model


def build(torch, num_classes, neg_cls_weight=0.0):
    from yolox_vendor.yolo_head import YOLOXHead
    from yolox_vendor.yolo_pafpn import YOLOPAFPN
    from yolox_vendor.yolox import YOLOX

    in_channels = [256, 512, 1024]
    backbone = YOLOPAFPN(0.33, 0.25, in_channels=in_channels, act="silu", depthwise=True)
    head = YOLOXHead(
        num_classes,
        0.25,
        in_channels=in_channels,
        act="silu",
        depthwise=True,
        neg_cls_weight=neg_cls_weight,
    )
    model = YOLOX(backbone, head)
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eps = 1e-3
            m.momentum = 0.03
    model.head.initialize_biases(1e-2)
    model.head.decode_in_inference = False  # raw rows; decode stays outside
    return model


def initialise(model, coco):
    """Copy every COCO tensor whose shape matches; the class head stays new."""
    own = model.state_dict()
    loaded = {k: v for k, v in coco.items() if k in own and own[k].shape == v.shape}
    skipped = sorted(k for k in own if k not in loaded)
    if any(not k.startswith("head.cls_preds.") for k in skipped):
        raise ValueError("checkpoint does not match YOLOX-Nano")
    model.load_state_dict(loaded, strict=False)
    return {"loaded": len(loaded), "new": skipped}


def optimiser(torch, model, lr):
    bn, weights, biases = [], [], []
    for _, m in model.named_modules():
        if isinstance(getattr(m, "bias", None), torch.nn.Parameter):
            biases.append(m.bias)
        if isinstance(m, torch.nn.BatchNorm2d):
            bn.append(m.weight)
        elif isinstance(getattr(m, "weight", None), torch.nn.Parameter):
            weights.append(m.weight)
    opt = torch.optim.SGD(bn, lr=lr, momentum=0.9, nesterov=True)
    opt.add_param_group({"params": weights, "weight_decay": 5e-4})
    opt.add_param_group({"params": biases})
    return opt


def rate(base, step, warm, total):
    if step < warm:
        return base * (step / warm) ** 2
    low = base * 0.05
    span = max(1, total - warm)
    return low + 0.5 * (base - low) * (1 + math.cos(math.pi * (step - warm) / span))


def device_name(torch, wanted):
    if wanted == "auto":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if wanted == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS unavailable")
    return wanted


def memory_mib(torch, device):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss = rss / 2**20 if sys.platform == "darwin" else rss / 2**10
    mps = 0.0
    if device == "mps":
        mps = torch.mps.driver_allocated_memory() / 2**20
    return rss, mps


class EMA:
    """Exponential moving average of weights and BN buffers, as in YOLOX."""

    def __init__(self, torch, model, decay=0.9998, ramp=2000):
        self.torch = torch
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.ramp = ramp
        self.updates = 0

    def update(self, model):
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / self.ramp))
        with self.torch.no_grad():
            live = model.state_dict()
            for k, v in self.model.state_dict().items():
                if v.dtype.is_floating_point:
                    v.mul_(d).add_(live[k].detach(), alpha=1 - d)
                else:
                    v.copy_(live[k])


def _v2_options(args):
    multi_label = bool(getattr(args, "multi_label", False))
    max_fhr = getattr(args, "max_false_hold_rate", None)
    if multi_label and max_fhr is None:
        max_fhr = DEFAULT_MAX_FALSE_HOLD_RATE
    neg_w = getattr(args, "neg_cls_weight", None)
    if neg_w is None:
        neg_w = 1.0 if multi_label else 0.0
    return multi_label, max_fhr, float(neg_w)


def fit(torch, size, train, tune, classes, coco, args, device, peaks):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    multi_label, max_fhr, neg_w = _v2_options(args)
    model = build(torch, len(classes), neg_cls_weight=neg_w)
    init = initialise(model, coco)
    model.to(device)
    base = args.lr * args.batch / 64
    opt = optimiser(torch, model, base)
    per_epoch = math.ceil(len(train) / args.batch)
    if args.steps_per_epoch:
        per_epoch = min(per_epoch, args.steps_per_epoch)
    total = per_epoch * args.epochs
    warm = min(2 * per_epoch, total)
    ema = EMA(torch, model)
    best = None
    history = []
    stale = 0
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train))
        losses = []
        began = time.perf_counter()
        for b in range(per_epoch):
            chosen = [train[i] for i in order[b * args.batch : (b + 1) * args.batch]]
            if not chosen:
                break
            for g in opt.param_groups:
                g["lr"] = rate(base, step, warm, total)
            imgs, labels, known_mask, ignore = batch(chosen, size, rng, torch, device)
            out = model(imgs, labels, known_mask, ignore)
            loss = out["total_loss"]
            if not torch.isfinite(loss):
                raise ValueError("non-finite loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            ema.update(model)
            losses.append(float(loss.detach().cpu()))
            step += 1
        trained = time.perf_counter()
        dets, invalid = predict_tune(
            ema.model, tune, size, classes, torch, device, multi_label=multi_label
        )
        cal = {}
        limits, f1s = thresholds(
            dets,
            tune.rows,
            classes,
            max_false_hold_rate=max_fhr,
            details=cal if max_fhr is not None else None,
        )
        score = None if invalid else metric(f1s)
        history.append(
            {
                "epoch": epoch,
                "loss": float(np.mean(losses)) if losses else None,
                "tune_f1": f1s,
                "tune_mean_f1": score,
                "tune_invalid_rows": invalid,
                "train_seconds": trained - began,
                "tune_seconds": time.perf_counter() - trained,
            }
        )
        print(
            f"size {size} epoch {epoch}: loss {history[-1]['loss']}, "
            f"tune mean F1 {score}, {trained - began:.1f}s train, "
            f"{time.perf_counter() - trained:.1f}s tune",
            file=sys.stderr,
            flush=True,
        )
        rss, mps = memory_mib(torch, device)
        peaks["rss"] = max(peaks["rss"], rss)
        peaks["mps"] = max(peaks["mps"], mps)
        if score is not None and (best is None or score > best["tune_mean_f1"]):
            best = {
                "epoch": epoch,
                "tune_mean_f1": score,
                "tune_f1": f1s,
                "thresholds": limits,
                "calibration": cal if max_fhr is not None else None,
                "state": {
                    k: v.detach().cpu().clone() for k, v in ema.model.state_dict().items()
                },
            }
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    if best is None:
        raise ValueError(f"no valid tune epoch at size {size}")
    best.update(size=size, epochs_run=len(history), history=history, init=init, steps=step)
    return best


def export(torch, state, classes, size, path):
    model = build(torch, len(classes))
    model.load_state_dict(state)
    model.eval()
    dummy = torch.zeros(1, 3, size, size)
    torch.onnx.export(
        model,
        dummy,
        str(path),
        opset_version=OPSET,
        input_names=["images"],
        output_names=["output"],
        dynamo=False,
    )
    return model


def export_gap(torch, model, predictor, size):
    """Largest torch vs OpenCV DNN difference on the fixtures: box columns
    (raw grid offsets and log sizes) and score columns (sigmoid outputs)."""
    gap = {"box": 0.0, "score": 0.0}
    with torch.no_grad():
        for img in onnx_detector.fixtures():
            canvas, _ = padded(img, size)
            ref = model(torch.from_numpy(canvas.transpose(2, 0, 1)[None].astype(np.float32)))
            got, _ = predictor.raw(img)
            diff = np.abs(ref.numpy() - got[0])
            gap["box"] = max(gap["box"], float(diff[..., :4].max()))
            gap["score"] = max(gap["score"], float(diff[..., 4:].max()))
    return gap


def versions(torch):
    out = {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "system": platform.system(),
        "numpy": np.__version__,
        "opencv": cv.__version__,
        "torch": torch.__version__,
    }
    try:
        import torchvision

        out["torchvision"] = torchvision.__version__
    except ImportError:
        out["torchvision"] = None
    return out


def digests():
    return {n: onnx_detector.sha256((HERE / n).read_bytes()) for n in CODE}


def train(args):
    started = time.perf_counter()
    if len(args.manifest) != len(args.manifest_sha256):
        raise ValueError("give one --manifest-sha256 per --manifest, in order")
    manifest = bool(args.manifest)
    pack = bool(args.pack_manifest and args.pack_sha256)
    info = plan(args.arm, args.allow_unlicensed, manifest, pack)
    sizes = sorted(set(args.sizes))
    if any(s % 32 or not 64 <= s <= 1024 for s in sizes):
        raise ValueError("input sizes must be multiples of 32 in 64..1024")
    pins = {
        "manifest_sha256": list(args.manifest_sha256),
        "pack_sha256": args.pack_sha256 if pack else None,
        "weights_sha256": args.weights_sha256,
    }
    with run_dir(args.out) as root:
        base = {
            "version": VERSION,
            **info,
            "pins": pins,
            "allow_unlicensed": sorted(args.allow_unlicensed),
            "code": digests(),
        }
        if info["status"] == "unavailable":
            write_json(root / "run.json", {**base, "reason": "hd10k not allowed"})
            print(f"{args.arm}: unavailable (hd10k not allowed)")
            return root
        import torch

        import realdata

        rows = []
        for folder, pin in zip(args.manifest, args.manifest_sha256):
            loaded = list(realdata.load(folder, pin))
            if any(r["source"] == "pack" for r in loaded):
                raise ValueError("pass the pack manifest with --pack-manifest")
            rows += loaded
        if pack:
            rows += [
                r
                for r in realdata.load(args.pack_manifest, args.pack_sha256)
                if r["source"] == "pack"
            ]
        not_allowed = sum(r["source"] == "hd10k" for r in rows) if info["unavailable"] else 0
        absent = [s for s in info["sources"] if not any(r["source"] == s for r in rows)]
        info["sources"] = [s for s in info["sources"] if s not in absent]
        if not info["sources"]:
            raise ValueError("no manifest rows for this arm's sources")
        info["classes"] = [
            c for c in CLASS_ORDER if any(c in SOURCE_CLASSES[s] for s in info["sources"])
        ]
        base.update(sources=info["sources"], classes=info["classes"], absent=absent)
        split_rows, dropped, test_objects = select(rows, set(info["sources"]), info["classes"])
        dropped["hd10k_not_allowed"] = not_allowed
        dropped["other_source"] -= not_allowed
        classes = info["classes"]
        tally = counts(split_rows, classes)
        tally["test"] = {"images": dropped["test_rows"], "objects": test_objects}
        if not split_rows["train"] or not split_rows["tune"]:
            raise ValueError("train and tune rows required")
        if not any(tally["tune"]["objects"].values()):
            raise ValueError("tune split has no positives")
        coco = detector_weights.load_checkpoint(
            "yolox_nano.pth", args.weights, args.weights_sha256
        )["model"]
        torch.manual_seed(args.seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        device = device_name(torch, args.device)
        train_samples = [Sample(r, classes) for r in split_rows["train"]]
        tune_samples = [Sample(r, classes) for r in split_rows["tune"]]
        cache(train_samples, realdata.image, round(max(sizes) * 1.25))
        peaks = {"rss": 0.0, "mps": 0.0}
        results = []
        for size in sizes:
            tune = Tune(tune_samples, realdata.image, size)
            results.append(fit(torch, size, train_samples, tune, classes, coco, args, device, peaks))
            del tune
        chosen = max(results, key=lambda r: ((r["tune_mean_f1"] or 0), -r["size"]))
        torch.save(
            {"model": chosen["state"], "classes": classes, "input_size": chosen["size"]},
            root / "best.pth",
        )
        model = export(torch, chosen["state"], classes, chosen["size"], root / "model.onnx")
        data = (root / "model.onnx").read_bytes()
        key = onnx_detector.sha256(data)
        multi_label, max_fhr, neg_w = _v2_options(args)
        settings = {
            "input_size": chosen["size"],
            "classes": classes,
            "thresholds": chosen["thresholds"],
        }
        if multi_label:
            settings["decode_mode"] = "multi_label"
        predictor = onnx_detector.finetuned(data, settings)
        gap = export_gap(torch, model, predictor, chosen["size"])
        if gap["score"] > 1e-3 or gap["box"] > 1e-2:
            raise ValueError(f"ONNX export differs from torch: {gap}")
        npz, predictions = onnx_detector.record(predictor)
        with (root / "fixtures.npz").open("xb") as f:
            f.write(npz)
        rss, mps = memory_mib(torch, device)
        record = {
            **base,
            "status": "trained",
            **settings,
            "onnx_sha256": key,
            "onnx_bytes": len(data),
            "opset": OPSET,
            "decode": "outside graph; raw BGR 0-255, top-left letterbox, 114 padding",
            "selection": {
                "metric": "mean tune F1 over classes with tune positives "
                "(hit = centre inside an unmatched box of the class)",
                "chosen_size": chosen["size"],
                "per_size": [
                    {
                        "size": r["size"],
                        "best_epoch": r["epoch"],
                        "epochs_run": r["epochs_run"],
                        "steps": r["steps"],
                        "tune_mean_f1": r["tune_mean_f1"],
                        "tune_f1": r["tune_f1"],
                        "thresholds": r["thresholds"],
                        "history": r["history"],
                    }
                    for r in results
                ],
            },
            "epochs": {
                "best": chosen["epoch"],
                "run": chosen["epochs_run"],
                "max": args.epochs,
                "patience": args.patience,
            },
            "init": {"checkpoint": "yolox_nano.pth", **chosen["init"]},
            "counts": tally,
            "dropped": dropped,
            "device": device,
            "seeds": {"seed": args.seed, "torch": args.seed, "numpy": args.seed},
            "hyper": {
                "batch": args.batch,
                "lr_per_64": args.lr,
                "steps_per_epoch_cap": args.steps_per_epoch,
                "augment": "flip 0.5, scale 0.75-1.25, HSV 5/30/30; no mosaic, no mixup",
                "schedule": "SGD nesterov 0.9, wd 5e-4, 2-epoch quadratic warmup, "
                "cosine to 5%, grad-norm clip 10, EMA 0.9998 (ramp 2000) evaluated",
                "train_cache_longest": round(max(sizes) * 1.25),
            },
            "versions": versions(torch),
            "export_max_abs_diff": gap,
            "fixtures": {
                "count": onnx_detector.FIXTURES,
                "floor": onnx_detector.FIXTURE_FLOOR,
                "npz_sha256": onnx_detector.sha256(npz),
                "predictions": predictions,
            },
            "wall_seconds": time.perf_counter() - started,
            "peak_mib": {"rss": max(peaks["rss"], rss), "mps": max(peaks["mps"], mps)},
        }
        if multi_label or max_fhr is not None or neg_w > 0:
            record["calibration"] = {
                "multi_label": multi_label,
                "max_false_hold_rate": max_fhr,
                "neg_cls_weight": neg_w,
                "classes": chosen["calibration"],
            }
        write_json(root / "run.json", record)
        result = subprocess.run(
            [sys.executable, str(HERE / "train_detector.py"), "--verify", str(root), "--sha256", key],
            cwd=HERE,
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode:
            raise ValueError("fresh-process verification failed: " + result.stderr[-2000:])
        verified = json.loads(result.stdout)
        if verified.get("pid") == os.getpid():
            raise ValueError("verification did not run in a fresh process")
        write_json(root / "verify.json", verified)
        (root / "model.onnx.sha256").write_text(f"{key}  model.onnx\n")
    print(f"{key}  model.onnx")
    print("Retain this SHA-256; onnx_detector.load(run, pin) verifies it.")
    return root


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--verify", metavar="RUN", help="reload RUN's ONNX and reproduce its fixtures")
    p.add_argument("--sha256", help="ONNX pin for --verify")
    p.add_argument("--arm", choices=sorted(ARMS))
    p.add_argument(
        "--manifest", action="append", default=[],
        help="realdata manifest directory (hd10k or taco); repeat per source",
    )
    p.add_argument("--manifest-sha256", action="append", default=[], help="pin per --manifest")
    p.add_argument("--pack-manifest", help="realdata pack manifest directory")
    p.add_argument("--pack-sha256")
    p.add_argument("--allow-unlicensed", action="append", default=[], choices=("hd10k",))
    p.add_argument("--weights", help="local yolox_nano.pth from the registry")
    p.add_argument("--weights-sha256")
    p.add_argument("--out", help="fresh run directory outside git")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "mps"))
    p.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.01, help="learning rate per 64 images")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps-per-epoch", type=int, help="cap optimiser steps per epoch")
    p.add_argument(
        "--multi-label",
        action="store_true",
        help="v2: independent per-class sigmoid decoding, negative class supervision, "
        "and bounded hold-class calibration (default max-false-hold-rate 0.05)",
    )
    p.add_argument(
        "--max-false-hold-rate",
        type=float,
        default=None,
        help="v2: cap frame-level false-hold rate on negative tune rows for hold classes "
        "(defaults to 0.05 when --multi-label is set)",
    )
    p.add_argument(
        "--neg-cls-weight",
        type=float,
        default=None,
        help="v2: weight for hard-negative background class BCE loss "
        "(defaults to 1.0 when --multi-label is set, 0.0 otherwise)",
    )
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.verify:
        if not args.sha256:
            p.error("--verify needs --sha256")
        try:
            print(json.dumps(onnx_detector.verify(args.verify, args.sha256)))
        except (OSError, ValueError, KeyError, cv.error) as e:
            print(f"verification failed: {e}", file=sys.stderr)
            return 1
        return 0
    missing = [n for n in ("arm", "weights", "weights_sha256", "out") if not getattr(args, n)]
    if missing:
        p.error("required: " + ", ".join("--" + n.replace("_", "-") for n in missing))
    if args.epochs < 1 or args.patience < 1 or args.batch < 1:
        p.error("epochs, patience and batch must be positive")
    if args.max_false_hold_rate is not None and not (0.0 <= args.max_false_hold_rate <= 1.0):
        p.error("--max-false-hold-rate must be in [0, 1]")
    if args.neg_cls_weight is not None and args.neg_cls_weight < 0.0:
        p.error("--neg-cls-weight must be non-negative")
    try:
        train(args)
    except ValueError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
