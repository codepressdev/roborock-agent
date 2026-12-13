"""Pinned ONNX detectors through OpenCV DNN (numpy and OpenCV only).

`load(run, pin)` opens a COMPLETE fine-tuning run from train_detector.py and
returns a predictor: `predict(bgr) -> [(cls, score, [left, top, right, bottom])]`
in original image pixels (right and bottom exclusive), after the per-class
thresholds that were set on the tune split. A detection is a candidate only.
It never clears, confirms or authorizes anything.
"""

import hashlib
import io
import json
import os
import stat

from family_pack import directory
from hazards import anchors, boxes, letterbox
from localio import MB, cv, np, regular

VERSION = "detector-1"
FIXTURES = 13
FIXTURE_FLOOR = 0.01
FIXTURE_TOP = 20
ONNX_LIMIT = 64 * MB


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_file(path, limit):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("regular unaliased file required")
    with regular(path, limit) as f:
        return f.read(limit)


def net_from_bytes(data):
    net = cv.dnn.readNetFromONNX(np.frombuffer(data, np.uint8))
    net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)
    return net


def forward(net, blob):
    net.setInput(blob)
    return net.forward(net.getUnconnectedOutLayersNames())


class Predictor:
    """prepare(img) -> (blob, scales); decode(outputs, scales, shape) -> rows."""

    def __init__(self, net, prepare, decode, classes, size=None, multi_label=False):
        self.net = net
        self.size = size
        self.prepare = prepare
        self.decode = decode
        self.classes = tuple(classes)
        self.multi_label = bool(multi_label)

    def raw(self, img):
        blob, scales = self.prepare(img)
        return forward(self.net, blob), scales

    def predict(self, img):
        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
            raise ValueError("BGR uint8 required")
        outputs, scales = self.raw(img)
        return self.decode(outputs, scales, img.shape)

    __call__ = predict


def yolox_rows(pred, scales, shape, size, names, threshold, multi_label=False):
    found = boxes(
        pred,
        scales,
        shape,
        grid=anchors(size),
        num_classes=len(names),
        threshold=threshold,
        nms_score=max(0.0, threshold - 1e-4),
        names=dict(enumerate(names)),
        multi_label=multi_label,
    )
    return [(d["kind"], d["score"], d["box"]) for d in found]


def finetuned(data, info):
    """Predictor for a fine-tuned YOLOX-Nano export described by run.json."""
    size = int(info["input_size"])
    names = list(info["classes"])
    limits = info["thresholds"]
    decode_mode = info.get("decode_mode", "single_label")
    if (
        size % 32
        or not 64 <= size <= 1024
        or not names
        or set(limits) != set(names)
        or not all(v is None or 0 < v <= 1 for v in limits.values())
        or decode_mode not in ("single_label", "multi_label")
    ):
        raise ValueError("run settings")
    multi_label = decode_mode == "multi_label"
    active = [v for v in limits.values() if v is not None]
    floor = min(active) if active else 1.0

    def prepare(img):
        return letterbox(img, size, swap=False)

    def decode(outputs, scales, shape):
        if len(outputs) != 1:
            raise ValueError("model output")
        rows = yolox_rows(
            outputs[0], scales, shape, size, names, floor, multi_label=multi_label
        )
        return [
            r for r in rows if limits[r[0]] is not None and r[1] >= limits[r[0]]
        ]

    return Predictor(
        net_from_bytes(data), prepare, decode, names, size, multi_label=multi_label
    )


def read_run(run):
    root = directory(run)
    info = json.loads(read_file(root / "run.json", 4 * MB))
    if info.get("version") != VERSION:
        raise ValueError("run version")
    return root, info


def load(run, pin):
    """Predictor from a COMPLETE trained run whose ONNX bytes match `pin`."""
    root = directory(run, complete=True)
    _, info = read_run(root)
    if info.get("status") != "trained" or info.get("onnx_sha256") != pin:
        raise ValueError("not a trained run with this ONNX pin")
    data = read_file(root / "model.onnx", ONNX_LIMIT)
    if sha256(data) != pin:
        raise ValueError("ONNX SHA-256 mismatch")
    return finetuned(data, info)


def fixtures():
    """Thirteen fixed procedural BGR images (no private or downloaded input)."""
    sizes = [
        (96, 96),
        (120, 160),
        (240, 320),
        (320, 240),
        (416, 416),
        (480, 640),
        (640, 480),
        (360, 640),
        (720, 1280),
        (200, 600),
        (600, 200),
        (333, 517),
        (555, 777),
    ]
    assert len(sizes) == FIXTURES
    images = []
    for i, (h, w) in enumerate(sizes):
        rng = np.random.default_rng(3500 + i)
        base = rng.integers(60, 200, 3)
        img = np.clip(base + rng.normal(0, 6, (h, w, 3)), 0, 255).astype(np.uint8)
        for _ in range(4 + i % 5):
            x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
            r = int(rng.integers(3, max(4, min(h, w) // 6)))
            color = tuple(int(c) for c in rng.integers(0, 256, 3))
            shape = int(rng.integers(0, 3))
            if shape == 0:
                cv.rectangle(img, (x, y), (x + r, y + r // 2 + 1), color, -1)
            elif shape == 1:
                cv.ellipse(img, (x, y), (r, r // 2 + 1), int(rng.integers(0, 180)), 0, 360, color, -1)
            else:
                cv.line(img, (x, y), (int(rng.integers(0, w)), int(rng.integers(0, h))), color, 2)
        images.append(img)
    return images


def record(predictor):
    """Raw outputs (npz bytes) and decoded low-floor predictions per fixture."""
    raw = {}
    predictions = []
    for i, img in enumerate(fixtures()):
        outputs, scales = predictor.raw(img)
        if len(outputs) != 1:
            raise ValueError("model output")
        raw[f"f{i}"] = outputs[0]
        predictions.append(top(outputs[0], scales, img.shape, predictor))
    buf = io.BytesIO()
    np.savez(buf, **raw)
    return buf.getvalue(), predictions


def top(pred, scales, shape, predictor):
    names = list(predictor.classes)
    rows = yolox_rows(
        pred,
        scales,
        shape,
        predictor.size,
        names,
        FIXTURE_FLOOR,
        multi_label=getattr(predictor, "multi_label", False),
    )
    rows.sort(key=lambda r: -r[1])
    return [[c, round(s, 6), b] for c, s, b in rows[:FIXTURE_TOP]]


def verify(run, pin):
    """Reload the ONNX in this process and reproduce the recorded fixtures."""
    root, info = read_run(run)
    if info.get("status") != "trained" or info.get("onnx_sha256") != pin:
        raise ValueError("not a trained run with this ONNX pin")
    data = read_file(root / "model.onnx", ONNX_LIMIT)
    if sha256(data) != pin:
        raise ValueError("ONNX SHA-256 mismatch")
    expected = info["fixtures"]
    npz = read_file(root / "fixtures.npz", 256 * MB)
    if sha256(npz) != expected["npz_sha256"]:
        raise ValueError("fixture record SHA-256 mismatch")
    predictor = finetuned(data, info)
    raw, predictions = record(predictor)
    worst = 0.0
    with np.load(io.BytesIO(npz), allow_pickle=False) as old, np.load(
        io.BytesIO(raw), allow_pickle=False
    ) as new:
        if sorted(old.files) != sorted(new.files) or len(old.files) != FIXTURES:
            raise ValueError("fixture count")
        for k in old.files:
            if old[k].shape != new[k].shape:
                raise ValueError("fixture shape")
            worst = max(worst, float(np.max(np.abs(old[k] - new[k]))))
    if worst > 1e-4:
        raise ValueError(f"fixture outputs differ by {worst}")
    for want, got in zip(expected["predictions"], predictions, strict=True):
        if len(want) != len(got) or any(
            a[0] != b[0]
            or abs(a[1] - b[1]) > 1e-4
            or max(abs(x - y) for x, y in zip(a[2], b[2])) > 1
            for a, b in zip(want, got)
        ):
            raise ValueError("fixture predictions differ")
    return {
        "onnx_sha256": pin,
        "fixtures": FIXTURES,
        "max_abs_diff": worst,
        "predictions_match": True,
        "pid": os.getpid(),
    }
