"""Zero-shot COCO detectors through OpenCV DNN on CPU (OpenCL off).

`load(name, path, pin=None, score=0.30)` returns the same predictor as
onnx_detector.load: `predict(bgr) -> [("coco_<id>", score, box)]`, with zero-based
contiguous COCO-80 ids, class-agnostic NMS and boxes in original image pixels
(right and bottom exclusive). COCO has no crumb or stain class, so a box is a
class-agnostic candidate only.

The CLI runs one model over a split of a pinned manifest into a fresh 0700
directory. It writes per-image predictions (private) and aggregate timing.
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import detector_weights
import onnx_detector
from hazards import anchors, boxes, letterbox
from localio import cv, np, run_dir, write_json

MODELS = {
    # name: (registry weight, input size, swapRB for the YOLOX letterbox)
    "yolox_s": ("yolox_s.onnx", 640, True),
    "yolox_nano": ("yolox_nano.onnx", 416, False),
    "nanodet": ("nanodet_plus_m_1.5x_416.onnx", 416, None),
}
NANODET_STRIDES = (8, 16, 32)
NANODET_BINS = 8
NANODET_MEAN = np.array([103.53, 116.28, 123.675], np.float32)
NANODET_STD = np.array([57.375, 57.12, 58.395], np.float32)
NANODET_IOU = 0.6
NANODET_PRE = 1000


def yolox(net, size, swap, score):
    grid = anchors(size)

    def prepare(img):
        return letterbox(img, size, swap)

    def decode(outputs, scales, shape):
        if len(outputs) != 1:
            raise ValueError("model output")
        found = boxes(
            outputs[0],
            scales,
            shape,
            grid=grid,
            threshold=score,
            nms_score=max(0.0, score - 1e-4),
            names={},
            agnostic=True,
        )
        return [(d["kind"], d["score"], d["box"]) for d in found]

    return onnx_detector.Predictor(net, prepare, decode, (), size)


def nanodet_letterbox(img, size=416):
    """OpenCV Zoo NanoDet demo: RGB, centred INTER_AREA letterbox, zero border."""
    rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    top = left = 0
    newh = neww = size
    if h != w:
        if h / w > 1:
            neww = int(size / (h / w))
            rgb = cv.resize(rgb, (neww, newh), interpolation=cv.INTER_AREA)
            left = int((size - neww) * 0.5)
            rgb = cv.copyMakeBorder(rgb, 0, 0, left, size - neww - left, cv.BORDER_CONSTANT, value=0)
        else:
            newh = int(size * (h / w))
            rgb = cv.resize(rgb, (neww, newh), interpolation=cv.INTER_AREA)
            top = int((size - newh) * 0.5)
            rgb = cv.copyMakeBorder(rgb, top, size - newh - top, 0, 0, cv.BORDER_CONSTANT, value=0)
    else:
        rgb = cv.resize(rgb, (size, size), interpolation=cv.INTER_AREA)
    norm = (rgb.astype(np.float32) - NANODET_MEAN) / NANODET_STD
    return cv.dnn.blobFromImage(norm), (top, left, newh, neww)


def nanodet_decode(outputs, scales, shape, score, size=416):
    """Distribution-focal decode as in the OpenCV Zoo NanoDet wrapper."""
    levels = {}
    for out in outputs:
        out = out[0] if out.ndim == 3 else out
        if out.ndim != 2 or out.shape[1] not in (80, 4 * NANODET_BINS):
            raise ValueError("model output")
        levels.setdefault(out.shape[0], {})[out.shape[1]] = out
    want = [(size // s) ** 2 for s in NANODET_STRIDES]
    if sorted(levels, reverse=True) != want or any(len(v) != 2 for v in levels.values()):
        raise ValueError("model output")
    project = np.arange(NANODET_BINS, dtype=np.float32)
    all_boxes, all_scores = [], []
    for stride, cells in zip(NANODET_STRIDES, want):
        cls = levels[cells][80]
        reg = levels[cells][4 * NANODET_BINS]
        if not (np.isfinite(cls).all() and np.isfinite(reg).all()):
            raise ValueError("model output")
        n = size // stride
        xv, yv = np.meshgrid(np.arange(n) * stride, np.arange(n) * stride)
        centers = np.column_stack(
            [xv.ravel() + 0.5 * (stride - 1), yv.ravel() + 0.5 * (stride - 1)]
        )
        logits = reg.reshape(-1, NANODET_BINS)
        e = np.exp(logits - logits.max(1, keepdims=True))
        dist = ((e / e.sum(1, keepdims=True)) * project).sum(1).reshape(-1, 4) * stride
        if cls.shape[0] > NANODET_PRE:
            keep = cls.max(1).argsort()[::-1][:NANODET_PRE]
            cls, dist, centers = cls[keep], dist[keep], centers[keep]
        xyxy = np.column_stack([centers - dist[:, :2], centers + dist[:, 2:]])
        all_boxes.append(np.clip(xyxy, 0, size))
        all_scores.append(cls)
    xyxy = np.concatenate(all_boxes)
    cls = np.concatenate(all_scores)
    ids = cls.argmax(1)
    conf = cls.max(1)
    top, left, newh, neww = scales
    H, W = shape[:2]
    corners = np.column_stack(
        [
            (xyxy[:, 0] - left) * W / neww,
            (xyxy[:, 1] - top) * H / newh,
            (xyxy[:, 2] - left) * W / neww,
            (xyxy[:, 3] - top) * H / newh,
        ]
    )
    corners = np.clip(corners, 0, [W, H, W, H])
    bounds = np.column_stack(
        [np.floor(corners[:, :2]), np.ceil(corners[:, 2:])]
    ).astype(int)
    rects = bounds.copy()
    rects[:, 2:] -= rects[:, :2]
    valid = np.flatnonzero((conf >= score) & np.all(rects[:, 2:] > 0, axis=1))
    if not valid.size:
        return []
    keep = cv.dnn.NMSBoxes(
        rects[valid].tolist(), conf[valid].tolist(), max(0.0, score - 1e-4), NANODET_IOU
    )
    return [
        (f"coco_{int(ids[i])}", float(conf[i]), bounds[i].tolist())
        for i in valid[np.asarray(keep, dtype=int).ravel()]
    ]


def nanodet(net, score):
    def decode(outputs, scales, shape):
        return nanodet_decode(outputs, scales, shape, score)

    return onnx_detector.Predictor(net, nanodet_letterbox, decode, (), 416)


def load(name, path, pin=None, score=0.30):
    """Verified zero-shot predictor. yolox_nano needs the operator's pin."""
    if name not in MODELS:
        raise ValueError("unknown zero-shot model")
    weight, size, swap = MODELS[name]
    pin = pin or detector_weights.REGISTRY[weight].sha256
    if not pin:
        raise ValueError("SHA-256 pin required")
    if not 0 < score <= 1:
        raise ValueError("score")
    net = onnx_detector.net_from_bytes(detector_weights.load_onnx(weight, path, pin))
    if swap is None:
        return nanodet(net, score)
    return yolox(net, size, swap, score)


def benchmark(predictor, rows, image):
    """Per-row predictions and per-image milliseconds (decode excluded)."""
    found, times = [], []
    for row in rows:
        img = image(row)
        start = time.perf_counter_ns()
        dets = predictor.predict(img)
        times.append((time.perf_counter_ns() - start) / 1e6)
        found.append({"id": row["id"], "detections": [[c, s, b] for c, s, b in dets]})
    return found, times


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--weights", required=True, help="local official ONNX")
    p.add_argument("--sha256", help="retained pin (required for yolox_nano)")
    p.add_argument("--manifest", required=True, action="append", help="realdata manifest directory; repeat per source")
    p.add_argument("--manifest-sha256", required=True, action="append", help="pin per --manifest")
    p.add_argument("--split", default="test", choices=("train", "tune", "test"))
    p.add_argument("--source", action="append", choices=("hd10k", "taco", "pack"))
    p.add_argument(
        "--allow-unlicensed", action="append", default=[], choices=("hd10k",)
    )
    p.add_argument("--score", type=float, default=0.05)
    p.add_argument("--out", required=True, help="fresh directory outside git")
    args = p.parse_args(argv)
    import realdata

    predictor = load(args.model, args.weights, args.sha256, args.score)
    sources = set(args.source or ("hd10k", "taco"))
    if "hd10k" not in args.allow_unlicensed:
        sources.discard("hd10k")
    if len(args.manifest) != len(args.manifest_sha256):
        p.error("give one --manifest-sha256 per --manifest, in order")
    rows = [
        r
        for folder, pin in zip(args.manifest, args.manifest_sha256)
        for r in realdata.load(folder, pin)
        if r["split"] == args.split and r["source"] in sources
    ]
    weight = MODELS[args.model][0]
    with run_dir(args.out) as root:
        start = time.perf_counter()
        found, times = benchmark(predictor, rows, realdata.image)
        with (root / "predictions.jsonl").open("x") as f:
            for item in found:
                f.write(json.dumps(item) + "\n")
        t = np.array(times) if times else np.zeros(1)
        write_json(
            root / "run.json",
            {
                "version": "zero-shot-1",
                "model": args.model,
                "weight": weight,
                "weights_sha256": args.sha256
                or detector_weights.REGISTRY[weight].sha256,
                "manifest_sha256": list(args.manifest_sha256),
                "split": args.split,
                "sources": sorted(sources),
                "unavailable": [] if "hd10k" in sources else ["hd10k"],
                "score_floor": args.score,
                "images": len(rows),
                "detections": sum(len(i["detections"]) for i in found),
                "ms_mean": float(t.mean()),
                "ms_p95": float(np.percentile(t, 95)),
                "wall_seconds": time.perf_counter() - start,
                "opencv": cv.__version__,
                "numpy": np.__version__,
                "python": platform.python_version(),
                "machine": platform.machine(),
                "code": {
                    n: onnx_detector.sha256(Path(__file__).with_name(n).read_bytes())
                    for n in (
                        "zero_shot.py",
                        "onnx_detector.py",
                        "hazards.py",
                        "detector_weights.py",
                        "localio.py",
                    )
                },
            },
        )
    print(f"{len(rows)} images, mean {float(t.mean()):.1f} ms")


if __name__ == "__main__":
    sys.exit(main())
