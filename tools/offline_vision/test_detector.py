"""Synthetic-only tests for weight intake, zero-shot decode and fine-tuning.

No download, no private input and no official weight is used. Tests that need
torch run in the training venv (requirements-train.txt) and are skipped in
the replay env.
"""

import contextlib
import io
import json
import os
import pickle
import subprocess
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import detector_weights
import hazards
import onnx_detector
import family_pack
import realdata
import train_detector
from localio import cv, np, run_dir

try:
    import torch
except ImportError:
    torch = None

HERE = Path(__file__).resolve().parent
needs_torch = unittest.skipUnless(torch, "training venv (torch) required")


# The YOLOX-S decode as it was before parametrization (commit b3c8775).
def reference_letterbox(img):
    h, w = img.shape[:2]
    scale = 640 / max(h, w)
    x, y = int(w * scale), int(h * scale)
    padded = np.full((640, 640, 3), 114, np.uint8)
    padded[:y, :x] = cv.resize(img, (x, y))
    return cv.dnn.blobFromImage(padded, swapRB=True), (x / w, y / h)


def reference_anchors():
    grid = []
    for stride in (8, 16, 32):
        size = 640 // stride
        grid.extend((x, y, stride) for y in range(size) for x in range(size))
    return np.array(grid, np.float32)


REF_GRID = reference_anchors()


def reference_boxes(pred, scales, shape):
    if pred.shape != (1, len(REF_GRID), 85) or not np.isfinite(pred).all():
        raise ValueError("model output")
    rows = pred[0]
    classes = rows[:, 5:].argmax(1)
    scores = rows[:, 4] * rows[:, 5:].max(1)
    ids = np.flatnonzero(scores >= 0.30)
    if not ids.size:
        return []
    stride = REF_GRID[ids, 2:]
    xy = (rows[ids, :2] + REF_GRID[ids, :2]) * stride / scales
    wh = np.exp(rows[ids, 2:4].astype(float)) * stride / scales
    if not np.isfinite(wh).all():
        raise ValueError("invalid box")
    H, W = shape[:2]
    corners = np.clip(np.column_stack([xy - wh / 2, xy + wh / 2]), 0, [W, H, W, H])
    bounds = np.column_stack(
        [np.floor(corners[:, :2]), np.ceil(corners[:, 2:])]
    ).astype(int)
    rects = bounds.copy()
    rects[:, 2:] -= rects[:, :2]
    valid = np.flatnonzero(np.all(rects[:, 2:] > 0, axis=1))
    if not valid.size:
        return []
    keep = cv.dnn.NMSBoxesBatched(
        rects[valid].tolist(),
        scores[ids[valid]].tolist(),
        classes[ids[valid]].tolist(),
        0.2999,
        0.5,
    )
    out = []
    for i in valid[np.asarray(keep, dtype=int).ravel()]:
        j = ids[i]
        cls = int(classes[j])
        out.append(
            {
                "kind": hazards.NAMES.get(cls, f"coco_{cls}"),
                "score": float(scores[j]),
                "box": bounds[i].tolist(),
            }
        )
    return out


def raw_predictions(seed, cells=8400, classes=80):
    rng = np.random.default_rng(seed)
    pred = np.zeros((1, cells, 5 + classes), np.float32)
    pred[0, :, :2] = rng.uniform(-0.5, 1.5, (cells, 2))
    pred[0, :, 2:4] = rng.uniform(-1, 3, (cells, 2))
    pred[0, :, 4] = rng.uniform(0, 1, cells) ** 4
    pred[0, :, 5:] = rng.uniform(0, 1, (cells, classes)) ** 6
    hot = rng.choice(cells, 60, replace=False)
    pred[0, hot, 4] = rng.uniform(0.5, 1, 60)
    pred[0, hot, 5 + rng.integers(0, classes, 60)] = rng.uniform(0.6, 1, 60)
    return pred


class HazardsDecode(unittest.TestCase):
    def test_yolox_s_path_unchanged(self):
        self.assertTrue(np.array_equal(hazards.GRID, REF_GRID))
        shapes = [(480, 640), (720, 1280), (640, 480), (96, 96), (1080, 1920)]
        total = 0
        for seed, shape in enumerate(shapes * 4):
            img = np.random.default_rng(seed).integers(0, 255, (*shape, 3), np.uint8)
            blob, scales = hazards.letterbox(img)
            ref_blob, ref_scales = reference_letterbox(img)
            self.assertEqual(blob.tobytes(), ref_blob.tobytes())
            self.assertEqual(scales, ref_scales)
            pred = raw_predictions(seed)
            got = hazards.boxes(pred, scales, img.shape)
            want = reference_boxes(pred, ref_scales, img.shape)
            self.assertEqual(json.dumps(got), json.dumps(want))
            total += len(want)
        self.assertGreater(total, 100)

    def test_other_sizes_and_classes(self):
        grid = hazards.anchors(416)
        self.assertEqual(len(grid), 3549)
        pred = raw_predictions(3, 3549, 2)
        found = hazards.boxes(
            pred, (0.5, 0.5), (832, 832), grid=grid, num_classes=2,
            threshold=0.1, nms_score=0.0999, names={0: "litter", 1: "liquid_stain"},
        )
        self.assertTrue(found)
        self.assertTrue({d["kind"] for d in found} <= {"litter", "liquid_stain"})
        with self.assertRaises(ValueError):
            hazards.boxes(pred, (1, 1), (416, 416))  # wrong grid and class count

    def test_multi_label_decodes_overlapping_classes_without_argmax_masking(self):
        grid = hazards.anchors(416)
        pred = np.zeros((1, len(grid), 7), np.float32)
        names = {0: "litter", 1: "liquid_stain"}
        # Anchor 100 fires strongly for BOTH litter and liquid_stain at the same box.
        k = 100
        pred[0, k, :2] = [0.5, 0.5]
        pred[0, k, 2:4] = [1.5, 1.5]
        pred[0, k, 4] = 0.90
        pred[0, k, 5] = 0.85  # litter: 0.765
        pred[0, k, 6] = 0.65  # liquid_stain: 0.585
        # Neighbor anchor 101 overlaps k closely with lower liquid_stain score:
        # per-class NMS should suppress duplicate liquid_stain while keeping both classes.
        pred[0, k + 1, :2] = [-0.4, 0.5]
        pred[0, k + 1, 2:4] = [1.5, 1.5]
        pred[0, k + 1, 4] = 0.80
        pred[0, k + 1, 5] = 0.10
        pred[0, k + 1, 6] = 0.50  # liquid_stain: 0.400 (suppressed by k's 0.585)

        single = hazards.boxes(
            pred, (1.0, 1.0), (416, 416), grid=grid, num_classes=2,
            threshold=0.20, nms_score=0.1999, names=names, multi_label=False,
        )
        # Single-label argmax drops liquid_stain on anchor k, letting weaker k+1 win
        # or completely masking co-located liquid_stain when alone.
        single_k = [d for d in single if d["score"] > 0.5]
        self.assertEqual([d["kind"] for d in single_k], ["litter"])

        multi = hazards.boxes(
            pred, (1.0, 1.0), (416, 416), grid=grid, num_classes=2,
            threshold=0.20, nms_score=0.1999, names=names, multi_label=True,
        )
        by_kind = {d["kind"]: d for d in multi}
        self.assertEqual(len(multi), 2)
        self.assertEqual(set(by_kind), {"litter", "liquid_stain"})
        self.assertAlmostEqual(by_kind["litter"]["score"], 0.90 * 0.85, places=4)
        self.assertAlmostEqual(by_kind["liquid_stain"]["score"], 0.90 * 0.65, places=4)
        self.assertEqual(by_kind["litter"]["box"], by_kind["liquid_stain"]["box"])

        rows = onnx_detector.yolox_rows(
            pred, (1.0, 1.0), (416, 416), 416, ["litter", "liquid_stain"], 0.20, multi_label=True
        )
        self.assertEqual({r[0] for r in rows}, {"litter", "liquid_stain"})

        # Verify decode_mode validation in onnx_detector.finetuned.
        with mock.patch.object(onnx_detector, "net_from_bytes", return_value=mock.Mock()):
            p_single = onnx_detector.finetuned(
                b"x",
                {"input_size": 416, "classes": ["litter", "liquid_stain"],
                 "thresholds": {"litter": 0.2, "liquid_stain": 0.2}},
            )
            self.assertFalse(p_single.multi_label)
            p_multi = onnx_detector.finetuned(
                b"x",
                {"input_size": 416, "classes": ["litter", "liquid_stain"],
                 "thresholds": {"litter": 0.2, "liquid_stain": 0.2},
                 "decode_mode": "multi_label"},
            )
            self.assertTrue(p_multi.multi_label)
            dec_multi = p_multi.decode([pred], (1.0, 1.0), (416, 416))
            self.assertEqual({r[0] for r in dec_multi}, {"litter", "liquid_stain"})
            with self.assertRaises(ValueError):
                onnx_detector.finetuned(
                    b"x",
                    {"input_size": 416, "classes": ["litter"],
                     "thresholds": {"litter": 0.2}, "decode_mode": "unknown"},
                )


def zip_checkpoint(pkl, extra=()):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("archive/data.pkl", pkl)
        z.writestr("archive/version", "3\n")
        for name, data in extra:
            z.writestr(name, data)
    return buf.getvalue()


class Exploding:
    """Stands in for every unpickler: any call fails the test."""

    def __getattr__(self, name):
        raise AssertionError("unpickling attempted: " + name)


@contextlib.contextmanager
def module(name, value):
    """Swap one sys.modules entry (patch.dict would drop lazily imported modules)."""
    missing = object()
    old = sys.modules.get(name, missing)
    sys.modules[name] = value
    try:
        yield value
    finally:
        if old is missing:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = old


@contextlib.contextmanager
def no_unpickling():
    fake = types.ModuleType("torch")
    fake.load = mock.Mock(side_effect=AssertionError("torch.load reached"))
    with mock.patch.object(pickle, "loads", side_effect=AssertionError("pickle.loads")), \
            mock.patch.object(pickle, "load", side_effect=AssertionError("pickle.load")), \
            mock.patch.object(pickle, "Unpickler", Exploding()), \
            module("torch", fake):
        yield fake


@contextlib.contextmanager
def registered(name, data, sha=None, prefix=""):
    old = detector_weights.REGISTRY[name]
    entry = old._replace(size=len(data), sha256=sha, prefix=prefix)
    with mock.patch.dict(detector_weights.REGISTRY, {name: entry}):
        yield entry


class WeightIntake(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, data):
        path = self.root / name
        path.write_bytes(data)
        return path

    def test_registry_records_issue_pins(self):
        r = detector_weights.REGISTRY
        self.assertEqual(r["yolox_nano.pth"].size, 7694953)
        self.assertEqual(r["yolox_nano.onnx"].size, 3659407)
        self.assertEqual(r["yolox_s.onnx"].sha256, hazards.SHA)
        self.assertTrue(r["nanodet_plus_m_1.5x_416.onnx"].sha256.startswith("4b82da99"))
        self.assertIn("a79551df", r["ssdlite320_mobilenet_v3_large_coco.pth"].url)
        for w in r.values():
            self.assertTrue(w.url.startswith("https://"))
            self.assertNotIn("trust_remote_code", w.url)

    def test_wrong_sha256_refused_before_unpickling(self):
        data = zip_checkpoint(pickle.dumps({"a": 1}, protocol=2))
        path = self.write("w.pth", data)
        with registered("yolox_nano.pth", data), no_unpickling() as fake:
            for pin in ("0" * 64, "nothex", detector_weights.sha256(data).upper()):
                with self.assertRaises(ValueError):
                    detector_weights.load_checkpoint("yolox_nano.pth", path, pin)
            fake.load.assert_not_called()

    def test_published_hash_and_size_enforced(self):
        data = b"\x08onnx" * 10
        path = self.write("m.onnx", data)
        pin = detector_weights.sha256(data)
        with registered("yolox_s.onnx", data, sha=hazards.SHA, prefix="c5c2d13e"):
            with self.assertRaisesRegex(ValueError, "registry hash"):
                detector_weights.load_onnx("yolox_s.onnx", path, pin)
        with registered("yolox_s.onnx", data + b"x", sha=pin):
            with self.assertRaisesRegex(ValueError, "size|type"):
                detector_weights.load_onnx("yolox_s.onnx", path, pin)
        with registered("yolox_s.onnx", data, sha=pin):
            self.assertEqual(detector_weights.load_onnx("yolox_s.onnx", path, pin), data)

    def test_non_registry_url_and_name_refused(self):
        opener = mock.Mock()
        with self.assertRaisesRegex(ValueError, "registry URL"):
            detector_weights.registry_url("https://example.com/yolox_nano.pth")
        with self.assertRaisesRegex(ValueError, "registry URL"):
            detector_weights.registry_url(
                detector_weights.REGISTRY["yolox_nano.pth"].url + "?x=1"
            )
        with self.assertRaisesRegex(ValueError, "registry weight"):
            detector_weights.fetch("evil.pth", self.root / "out", opener=opener)
        rogue = detector_weights.REGISTRY["yolox_nano.onnx"]._replace(
            url="https://example.com/yolox_nano.onnx"
        )
        with mock.patch.dict(detector_weights.REGISTRY, {"yolox_nano.onnx": rogue}):
            with self.assertRaisesRegex(ValueError, "registry URL"):
                detector_weights.fetch("yolox_nano.onnx", self.root / "out2", opener=opener)
        opener.open.assert_not_called()
        self.assertFalse((self.root / "out").exists() or (self.root / "out2").exists())

    def test_fetch_streams_checks_size_and_reports_sha(self):
        data = b"onnx-bytes" * 100
        name = "yolox_nano.onnx"
        opener = mock.Mock()
        opener.open.return_value = io.BytesIO(data)
        with registered(name, data):
            path, key = detector_weights.fetch(name, self.root / "got", opener=opener)
        request = opener.open.call_args[0][0]
        self.assertEqual(request.full_url, detector_weights.REGISTRY[name].url)
        self.assertEqual(key, detector_weights.sha256(data))
        self.assertEqual(path.read_bytes(), data)
        self.assertEqual(oct((self.root / "got").stat().st_mode & 0o777), "0o700")
        self.assertTrue((self.root / "got" / "COMPLETE").exists())
        opener.open.return_value = io.BytesIO(data + b"!")
        with registered(name, data), self.assertRaisesRegex(ValueError, "size"):
            detector_weights.fetch(name, self.root / "long", opener=opener)
        self.assertTrue((self.root / "long" / "INCOMPLETE").exists())

    def test_disallowed_global_refused_before_unpickling(self):
        protocol2 = b"\x80\x02cos\nsystem\nq\x00X\x04\x00\x00\x00trueq\x01\x85q\x02Rq\x03."
        protocol4 = pickle.dumps(os.system, protocol=4)  # STACK_GLOBAL posix.system
        builtins = pickle.dumps(eval, protocol=2)
        for pkl in (protocol2, protocol4, builtins):
            data = zip_checkpoint(pkl)
            path = self.write("bad.pth", data)
            pin = detector_weights.sha256(data)
            with registered("yolox_nano.pth", data), no_unpickling() as fake:
                with self.assertRaisesRegex(ValueError, "disallowed pickle globals"):
                    detector_weights.load_checkpoint("yolox_nano.pth", path, pin)
                fake.load.assert_not_called()

    def test_malformed_checkpoints_refused(self):
        safe = pickle.dumps({"x": 1}, protocol=2)
        cases = [
            safe,  # legacy (non-zip) format
            zip_checkpoint(safe, [("archive/extra.pkl", safe)]),
            zip_checkpoint(safe, [("other/data", b"1")]),
            zip_checkpoint(safe, [("archive/../x", b"1")]),
            zip_checkpoint(b"\x80\x02\x82\x01."),  # EXT1
            zip_checkpoint(b"\x80\x04\x8c\x02os\x94\x93."),  # unresolved STACK_GLOBAL
            zip_checkpoint(b"not a pickle"),
        ]
        for data in cases:
            with no_unpickling(), self.assertRaises(ValueError):
                detector_weights.inspect_checkpoint(data)

    def test_safe_globals_accepted(self):
        pkl = (
            b"\x80\x02ccollections\nOrderedDict\nq\x00)Rq\x01"
            b"ctorch._utils\n_rebuild_tensor_v2\nq\x02ctorch\nFloatStorage\nq\x03"
            b"ctorch\nLongStorage\nq\x04."
        )
        self.assertEqual(
            detector_weights.inspect_checkpoint(zip_checkpoint(pkl)),
            sorted("collections.OrderedDict torch.FloatStorage torch.LongStorage "
                   "torch._utils._rebuild_tensor_v2".split()),
        )

    @needs_torch
    def test_real_torch_checkpoint_loads_weights_only(self):
        buf = io.BytesIO()
        torch.save({"model": torch.nn.Linear(3, 2).state_dict(), "epoch": 1}, buf)
        data = buf.getvalue()
        path = self.write("ok.pth", data)
        with registered("yolox_nano.pth", data):
            out = detector_weights.load_checkpoint(
                "yolox_nano.pth", path, detector_weights.sha256(data)
            )
        self.assertEqual(sorted(out["model"]), ["bias", "weight"])


# ---------------------------------------------------------------- torch helpers


def nano(classes):
    torch.manual_seed(7)
    return train_detector.build(torch, classes).eval()


def onnx_bytes(module, size, path):
    torch.onnx.export(
        module, torch.zeros(1, 3, size, size), str(path), opset_version=11, dynamo=False
    )
    return path.read_bytes()


class NanoDetShaped(torch.nn.Module if torch else object):
    """Six outputs shaped like OpenCV Zoo NanoDet-Plus-m-1.5x-416."""

    def __init__(self):
        super().__init__()
        self.cls = torch.nn.ModuleList(torch.nn.Conv2d(3, 80, 1) for _ in range(3))
        self.reg = torch.nn.ModuleList(torch.nn.Conv2d(3, 32, 1) for _ in range(3))

    def forward(self, x):
        out = []
        for s, c, r in zip((8, 16, 32), self.cls, self.reg):
            p = torch.nn.functional.avg_pool2d(x / 255, s)
            out.append(c(p).sigmoid().flatten(2).permute(0, 2, 1))
            out.append((r(p) * 4).flatten(2).permute(0, 2, 1))
        return tuple(out)


@needs_torch
class ZeroShot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import zero_shot

        cls.zs = zero_shot
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.models = {
            "yolox_s": ("yolox_s.onnx", onnx_bytes(nano(80), 640, root / "s.onnx"), root / "s.onnx"),
            "yolox_nano": ("yolox_nano.onnx", onnx_bytes(nano(80), 416, root / "n.onnx"), root / "n.onnx"),
            "nanodet": (
                "nanodet_plus_m_1.5x_416.onnx",
                onnx_bytes(NanoDetShaped().eval(), 416, root / "d.onnx"),
                root / "d.onnx",
            ),
        }

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_all_three_load_through_opencv_dnn(self):
        images = onnx_detector.fixtures()
        for name, (weight, data, path) in self.models.items():
            pin = detector_weights.sha256(data)
            with registered(weight, data, sha=None if name == "yolox_nano" else pin):
                predictor = self.zs.load(name, path, pin, score=1e-6)
                total = 0
                for img in images:
                    rows = predictor(img)
                    total += len(rows)
                    for cls, score, box in rows:
                        self.assertRegex(cls, r"^coco_\d+$")
                        self.assertTrue(0 <= int(cls[5:]) < 80)
                        self.assertTrue(1e-6 <= score <= 1)
                        self.assertTrue(0 <= box[0] < box[2] <= img.shape[1])
                        self.assertTrue(0 <= box[1] < box[3] <= img.shape[0])
                self.assertGreater(total, 0, name)

    def test_real_eval_loads_zero_shot_arms(self):
        import real_eval

        items, regs = [], []
        for name, (weight, data, path) in self.models.items():
            pin = detector_weights.sha256(data)
            regs.append(registered(weight, data, sha=None if name == "yolox_nano" else pin))
            items.append([f"zs_{name}", name, str(path), pin] if name == "yolox_nano"
                         else [f"zs_{name}", name, str(path)])
        with contextlib.ExitStack() as stack:
            for r in regs:
                stack.enter_context(r)
            arms = real_eval.detector_arms(types.SimpleNamespace(finetuned=None, zero_shot=items))
        self.assertEqual(sorted(arms), ["zs_nanodet", "zs_yolox_nano", "zs_yolox_s"])
        for arm in arms.values():
            for img in onnx_detector.fixtures()[:3]:
                rows, _, _ = arm(img)
                self.assertTrue(all(c == "object" for c, _, _ in rows))

    def test_pins_required_and_checked(self):
        weight, data, path = self.models["yolox_nano"]
        with registered(weight, data):
            with self.assertRaisesRegex(ValueError, "pin required"):
                self.zs.load("yolox_nano", path)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                self.zs.load("yolox_nano", path, "a" * 64)
        weight, data, path = self.models["yolox_s"]
        with registered(weight, data, sha=hazards.SHA, prefix="c5c2d13e"):
            with self.assertRaises(ValueError):
                self.zs.load("yolox_s", path)  # synthetic bytes are not the pinned model

    def test_yolox_s_zero_shot_matches_hazards_decode(self):
        weight, data, path = self.models["yolox_s"]
        pin = detector_weights.sha256(data)
        with registered(weight, data, sha=pin):
            predictor = self.zs.load("yolox_s", path, score=1e-6)
        net = onnx_detector.net_from_bytes(data)
        img = onnx_detector.fixtures()[8]
        blob, scales = hazards.letterbox(img)
        net.setInput(blob)
        raw = net.forward()
        want = hazards.boxes(raw, scales, img.shape, threshold=1e-6, nms_score=0.0,
                             names={}, agnostic=True)
        self.assertTrue(want)
        self.assertEqual(predictor(img), [(d["kind"], d["score"], d["box"]) for d in want])

    def test_fast_416px_hazard_detectors(self):
        img = onnx_detector.fixtures()[4]
        for model in ("yolox_nano", "nanodet"):
            weight, data, path = self.models[model]
            pin = detector_weights.sha256(data)
            det = hazards.fast_detector(path, pin=pin, model=model, threshold=1e-6)
            self.assertIsNone(det.problem, model)
            found, err = det.infer(img)
            self.assertIsNone(err)
            self.assertTrue(found, model)
            for item in found:
                self.assertIn("kind", item)
                self.assertIn("score", item)
                self.assertIn("box", item)
            bad = hazards.fast_detector(path, pin="0" * 64, model=model)
            self.assertEqual(bad.problem, "invalid_model")
            self.assertEqual(bad.infer(img), ([], "invalid_model"))
        with self.assertRaises(ValueError):
            hazards.fast_detector(self.models["yolox_nano"][2], pin="0" * 64, model="unknown")


# ---------------------------------------------------------------- training


def floor(rng, h=96, w=128):
    base = rng.integers(120, 180)
    return np.clip(base + rng.normal(0, 4, (h, w, 3)), 0, 255).astype(np.uint8)


def make_row(rid, source, split, rng, objects=(), present=None, ignore=()):
    """A real-1 schema row (without sha256/bytes until written) and its pixels."""
    img = floor(rng)
    objs = []
    for cls, (l, t, r, b) in objects:
        img[t:b, l:r] = (20, 20, 20) if cls in ("litter", "loose") else (40, 70, 110)
        objs.append({"class": cls, "box": [float(l), float(t), float(r), float(b)],
                     "area": {}, "bin": {}, "mask_derived": False, "source_class": cls})
    classes = realdata.PACK_CLASSES if source == "pack" else realdata.REAL_CLASSES
    if present is None:
        present = {c: any(o["class"] == c for o in objs) for c in classes}
        if source == "taco":  # TACO never supplies a negative
            present = {c: True if present[c] else "unknown" for c in classes}
    row = {
        "id": rid, "source": source, "split": split, "group": f"{source}:{split}:{rid}",
        "sequence": None, "frame": None, "time_s": None, "path": f"{rid}.png",
        "sha256": "0" * 64, "bytes": 1, "width": img.shape[1], "height": img.shape[0],
        "orientation": "stored", "license": "synthetic", "objects": objs,
        "ignore": list(ignore), "present": present,
        "clean": realdata.clean_from(present), "scene_tags": [],
    }
    return row, img


def dataset(source, n_train=8, n_tune=4, n_test=2, seed=0, classes=("litter",)):
    rng = np.random.default_rng(seed)
    out = []
    for split, n in (("train", n_train), ("tune", n_tune), ("test", n_test)):
        for i in range(n):
            objs = []
            if i % 2 == 0:
                x, y = int(rng.integers(10, 80)), int(rng.integers(10, 60))
                objs.append((classes[(i // 2) % len(classes)], (x, y, x + 24, y + 20)))
            out.append(make_row(f"{source}-{split}-{i}-{seed}", source, split, rng, objs))
    return out


def write_manifest(folder, source, items):
    """A COMPLETE real-1 manifest that realdata.load verifies."""
    with run_dir(folder) as root:
        (root / "data").mkdir()
        rows = []
        for row, img in items:
            data = cv.imencode(".png", img)[1].tobytes()
            (root / "data" / row["path"]).write_bytes(data)
            rows.append(dict(row, sha256=detector_weights.sha256(data), bytes=len(data)))
        classes = realdata.PACK_CLASSES if source == "pack" else realdata.REAL_CLASSES
        doc = {"version": realdata.VERSION, "source": source, "classes": list(classes),
               "root": "data", "rows": rows}
        key = family_pack.save(root / "manifest.json", json.dumps(doc).encode())
    return root, key


@contextlib.contextmanager
def watched_images():
    """Record every realdata.image call; a test row must never be loaded."""
    seen = []
    original = realdata.image

    def image(row):
        seen.append(row["id"])
        if row["split"] == "test":
            raise AssertionError("test image loaded")
        return original(row)

    with mock.patch.object(realdata, "image", image):
        yield seen


@needs_torch
class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name).resolve()
        torch.manual_seed(1)
        coco = train_detector.build(torch, 80).state_dict()
        buf = io.BytesIO()
        torch.save({"model": coco, "start_epoch": 0}, buf)
        cls.ckpt = buf.getvalue()
        cls.ckpt_path = cls.root / "coco.pth"
        cls.ckpt_path.write_bytes(cls.ckpt)
        cls.ckpt_pin = detector_weights.sha256(cls.ckpt)
        cls.taco, cls.taco_pin = write_manifest(cls.root / "taco", "taco", dataset("taco", seed=1))
        cls.hd10k, cls.hd10k_pin = write_manifest(
            cls.root / "hd10k", "hd10k", dataset("hd10k", seed=2, classes=("litter", "liquid_stain"))
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def args(self, out, **kw):
        argv = ["--weights", str(self.ckpt_path), "--weights-sha256", self.ckpt_pin,
                "--out", str(self.root / out), "--device", "cpu", "--sizes", "64",
                "--epochs", "2", "--patience", "2", "--batch", "4",
                "--steps-per-epoch", "2", "--seed", "3"]
        for k, v in kw.items():
            flag = "--" + k.replace("_", "-")
            for item in v if isinstance(v, list) else [v]:
                argv += [flag, str(item)]
        return argv

    def run_main(self, argv):
        with registered("yolox_nano.pth", self.ckpt), watched_images() as seen, \
                contextlib.redirect_stdout(io.StringIO()):
            code = train_detector.main(argv)
        return code, seen

    def test_end_to_end_cpu_train_export_verify(self):
        argv = self.args("e2e", arm="real", allow_unlicensed="hd10k",
                         manifest=[self.hd10k, self.taco],
                         manifest_sha256=[self.hd10k_pin, self.taco_pin])
        code, seen = self.run_main(argv)
        self.assertEqual(code, 0)
        run = self.root / "e2e"
        self.assertTrue((run / "COMPLETE").exists())
        self.assertFalse((run / "INCOMPLETE").exists())
        self.assertEqual(oct(run.stat().st_mode & 0o777), "0o700")
        info = json.loads((run / "run.json").read_text())
        for field in ("code", "versions", "device", "seeds", "pins", "counts",
                      "thresholds", "epochs", "wall_seconds", "peak_mib",
                      "onnx_sha256", "fixtures", "classes", "input_size"):
            self.assertIn(field, info)
        self.assertEqual(info["status"], "trained")
        self.assertEqual(info["sources"], ["hd10k", "taco"])
        self.assertEqual(info["classes"], ["litter", "liquid_stain"])
        self.assertEqual(info["device"], "cpu")
        self.assertEqual(info["pins"]["manifest_sha256"], [self.hd10k_pin, self.taco_pin])
        # TACO rows without objects are all "unknown": never negatives, so dropped.
        self.assertEqual(info["counts"]["train"]["images"], 12)
        self.assertEqual(info["dropped"]["all_unknown"], 6)
        self.assertEqual(info["counts"]["test"]["images"], 4)
        self.assertEqual(info["fixtures"]["count"], 13)
        self.assertIn("torch", info["versions"])
        self.assertIn("yolox_vendor/yolo_head.py", info["code"])
        self.assertGreater(info["peak_mib"]["rss"], 0)
        self.assertLess(info["export_max_abs_diff"]["score"], 1e-3)
        self.assertLess(info["export_max_abs_diff"]["box"], 1e-2)
        data = (run / "model.onnx").read_bytes()
        pin = detector_weights.sha256(data)
        self.assertEqual(info["onnx_sha256"], pin)
        self.assertIn(pin, (run / "model.onnx.sha256").read_text())
        self.assertTrue((run / "best.pth").exists())
        verified = json.loads((run / "verify.json").read_text())
        self.assertNotEqual(verified["pid"], os.getpid())
        self.assertTrue(seen)
        # The private checkpoint passes the safe loader's global screen.
        detector_weights.inspect_checkpoint((run / "best.pth").read_bytes())

        # Fresh-process verification, then refusals.
        cmd = [sys.executable, str(HERE / "train_detector.py"), "--verify", str(run)]
        ok = subprocess.run(cmd + ["--sha256", pin], capture_output=True, text=True, cwd=HERE)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertTrue(json.loads(ok.stdout)["predictions_match"])
        bad = subprocess.run(cmd + ["--sha256", "0" * 64], capture_output=True, text=True, cwd=HERE)
        self.assertNotEqual(bad.returncode, 0)

        # The loader for PR 4.
        predictor = onnx_detector.load(run, pin)
        for img in onnx_detector.fixtures():
            for cls, score, box in predictor.predict(img):
                self.assertIn(cls, info["classes"])
                self.assertIsNotNone(info["thresholds"][cls])
                self.assertGreaterEqual(score, info["thresholds"][cls])
                self.assertTrue(0 <= box[0] < box[2] <= img.shape[1])
        with self.assertRaises(ValueError):
            onnx_detector.load(run, "0" * 64)

        # The scorer from #40 drives this run through its own loader and checks.
        import real_eval

        arms = real_eval.detector_arms(
            types.SimpleNamespace(finetuned=[["yolo_real", str(run), pin]], zero_shot=None)
        )
        for img in onnx_detector.fixtures():
            rows, abstain, prior = arms["yolo_real"](img)
            self.assertTrue(all(c in info["classes"] for c, _, _ in rows))

    def test_thresholds_ignore_test_rows(self):
        base = dataset("taco", n_test=0, seed=4)
        rng = np.random.default_rng(9)
        quiet = [make_row(f"q{i}", "taco", "test", rng) for i in range(3)]
        loud = [make_row(f"l{i}", "taco", "test", rng,
                         [("litter", (5 + 9 * i, 5, 60, 50)), ("litter", (70, 40, 120, 90))])
                for i in range(3)]
        results = []
        for name, test in (("quiet", quiet), ("loud", loud)):
            folder, pin = write_manifest(self.root / f"m-{name}", "taco", base + test)
            argv = self.args(name, arm="real_taco", manifest=folder, manifest_sha256=pin)
            code, seen = self.run_main(argv)
            self.assertEqual(code, 0)
            self.assertFalse(any(i.startswith(("q", "l")) for i in seen))
            info = json.loads((self.root / name / "run.json").read_text())
            self.assertEqual(info["counts"]["test"]["images"], 3)
            history = [
                {k: v for k, v in h.items() if not k.endswith("_seconds")}
                for h in info["selection"]["per_size"][0]["history"]
            ]
            # Same thresholds, tune history and fixture outputs (so same weights).
            results.append((info["thresholds"], history, info["fixtures"]["npz_sha256"]))
        self.assertEqual(results[0], results[1])
        # The selector itself refuses anything but tune rows.
        tune = [r for r, _ in base if r["split"] == "tune"]
        dets = [[("litter", 0.9, [10, 10, 40, 40])] for _ in tune]
        train_detector.thresholds(dets, tune, ["litter"])
        with self.assertRaisesRegex(ValueError, "tune rows only"):
            train_detector.thresholds(dets + [[]], tune + [loud[0][0]], ["litter"])

    def test_real_fict_requires_pack_pin(self):
        common = dict(manifest=self.taco, manifest_sha256=self.taco_pin)
        for extra in ({}, {"pack_manifest": self.taco}, {"pack_sha256": "k" * 64}):
            argv = self.args("nopack", arm="real_fict", **common, **extra)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(self.run_main(argv)[0], 2)
            self.assertFalse((self.root / "nopack").exists())
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.run_main(self.args("nofict", arm="fict"))[0], 2)
            # A pack manifest passed as a public manifest is refused.
            pack, pack_pin = write_manifest(self.root / "pack", "pack", [
                make_row("p0", "pack", "train", np.random.default_rng(0), [("loose", (5, 5, 20, 20))])])
            argv = self.args("mixed", arm="real_taco", manifest=pack, manifest_sha256=pack_pin)
            self.assertEqual(self.run_main(argv)[0], 2)

    def test_hd10k_arms_unavailable_without_permission(self):
        argv = self.args("hd", arm="real_hd10k", manifest=self.hd10k,
                         manifest_sha256=self.hd10k_pin)
        code, seen = self.run_main(argv)
        self.assertEqual(code, 0)
        info = json.loads((self.root / "hd" / "run.json").read_text())
        self.assertEqual(info["status"], "unavailable")
        self.assertEqual(info["unavailable"], ["hd10k"])
        self.assertTrue((self.root / "hd" / "COMPLETE").exists())
        self.assertFalse((self.root / "hd" / "model.onnx").exists())
        with self.assertRaises(ValueError):
            onnx_detector.load(self.root / "hd", "0" * 64)
        self.assertEqual(seen, [])
        # `real` without permission trains on TACO only and records it.
        argv = self.args("taco-only", arm="real", manifest=[self.hd10k, self.taco],
                         manifest_sha256=[self.hd10k_pin, self.taco_pin])
        code, seen = self.run_main(argv)
        self.assertEqual(code, 0)
        info = json.loads((self.root / "taco-only" / "run.json").read_text())
        self.assertEqual((info["sources"], info["classes"], info["unavailable"]),
                         (["taco"], ["litter"], ["hd10k"]))
        self.assertEqual(info["dropped"]["hd10k_not_allowed"], 14)
        self.assertFalse(any(i.startswith("hd10k") for i in seen))
        self.assertEqual(train_detector.plan("real_fict", ["hd10k"], True, True)["classes"],
                         ["litter", "liquid_stain", "loose", "mark"])
        self.assertEqual(train_detector.plan("fict", [], False, True)["classes"],
                         ["loose", "mark"])

    def test_neg_cls_weight_supplies_negative_gradients_on_clean_frames(self):
        torch.manual_seed(0)
        imgs = torch.zeros(1, 3, 64, 64)
        labels = torch.zeros(1, 1, 5)  # zero ground-truth objects (clean liquid frame)
        known = torch.tensor([[0.0, 1.0]])  # litter unknown, liquid_stain known absent
        ignore = torch.zeros(1, 1, 4)

        def run_head(neg_w):
            torch.manual_seed(5)
            model = train_detector.build(torch, 2, neg_cls_weight=neg_w)
            # Push class logits high to simulate unchecked drift.
            with torch.no_grad():
                for conv in model.head.cls_preds:
                    conv.bias.fill_(2.0)
            model.train()
            out = model(imgs, labels, known, ignore)
            out["cls_loss"].backward()
            grads = [conv.bias.grad.detach().clone() if conv.bias.grad is not None else torch.zeros(2)
                     for conv in model.head.cls_preds]
            return float(out["cls_loss"].item()), grads

        v1_loss, v1_grads = run_head(0.0)
        v2_loss, v2_grads = run_head(1.0)
        self.assertEqual(v1_loss, 0.0)
        self.assertTrue(all(torch.all(g == 0) for g in v1_grads))
        self.assertGreater(v2_loss, 0.5)
        # Positive gradient on positive logits => gradient descent pushes logits DOWN.
        self.assertTrue(any(g[1].item() > 0.0 for g in v2_grads))
        # Unknown class (litter, known=0.0) receives strictly zero gradient.
        self.assertTrue(all(g[0].item() == 0.0 for g in v2_grads))

    def test_v2_multi_label_cpu_train_export_verify(self):
        argv = self.args("v2e2e", arm="real", allow_unlicensed="hd10k",
                         manifest=[self.hd10k, self.taco],
                         manifest_sha256=[self.hd10k_pin, self.taco_pin]) + [
            "--multi-label", "--max-false-hold-rate", "0.05",
        ]
        code, _ = self.run_main(argv)
        self.assertEqual(code, 0)
        run = self.root / "v2e2e"
        self.assertTrue((run / "COMPLETE").exists())
        info = json.loads((run / "run.json").read_text())
        self.assertEqual(info["decode_mode"], "multi_label")
        self.assertEqual(info["calibration"]["max_false_hold_rate"], 0.05)
        self.assertEqual(info["calibration"]["neg_cls_weight"], 1.0)
        pin = info["onnx_sha256"]
        predictor = onnx_detector.load(run, pin)
        self.assertTrue(predictor.multi_label)
        verified = onnx_detector.verify(run, pin)
        self.assertTrue(verified["predictions_match"])


def row_only(*args, **kw):
    return make_row(*args, **kw)[0]


class Selection(unittest.TestCase):
    """Row handling that needs no torch."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        self.rng = np.random.default_rng(0)

    def tearDown(self):
        self.tmp.cleanup()

    def test_unknown_rows_are_never_negatives(self):
        classes = ["litter", "liquid_stain"]
        keyframe = row_only("k", "hd10k", "train", self.rng,
                            present={"litter": "unknown", "liquid_stain": "unknown"})
        solid = row_only("s", "hd10k", "train", self.rng,
                         [("litter", (5, 5, 30, 30))],
                         present={"litter": True, "liquid_stain": "unknown"})
        clean = row_only("c", "hd10k", "tune", self.rng,
                         present={"litter": False, "liquid_stain": False})
        taco = row_only("t", "taco", "train", self.rng, [("litter", (5, 5, 30, 30))])
        keep, dropped, _ = train_detector.select([keyframe, solid, clean, taco], {"hd10k", "taco"}, classes)
        self.assertEqual([r["id"] for r in keep["train"]], ["s", "t"])
        self.assertEqual(dropped["all_unknown"], 1)
        self.assertEqual(train_detector.known(solid, classes), [1.0, 0.0])
        self.assertEqual(train_detector.known(taco, classes), [1.0, 0.0])
        self.assertEqual(train_detector.known(clean, classes), [1.0, 1.0])
        # A liquid detection on a row whose liquid was never annotated is not scored.
        self.assertIsNone(train_detector.outcomes([("liquid_stain", 0.9, [0, 0, 9, 9])], solid, "liquid_stain"))
        hits, alerts, n = train_detector.outcomes([("liquid_stain", 0.9, [0, 0, 9, 9])], clean, "liquid_stain")
        self.assertEqual((hits, alerts, n), ([], [0.9], 0))

    def test_real_rows_cannot_carry_crumb_or_mark(self):
        for cls in ("crumb", "mark", "loose"):
            row = row_only(cls, "hd10k", "train", self.rng)
            row["objects"] = [{"class": cls, "box": [1.0, 1.0, 5.0, 5.0]}]
            with self.assertRaises(ValueError):
                train_detector.select([row], {"hd10k"}, ["litter"])

    def test_ignore_regions_and_threshold_choice(self):
        row = row_only("p", "pack", "tune", self.rng, [("loose", (10, 10, 30, 30))],
                       ignore=[{"class": "loose", "box": [60.0, 60.0, 90.0, 90.0]}])
        dets = [("loose", 0.8, [12, 12, 28, 28]), ("loose", 0.7, [65, 65, 80, 80]),
                ("loose", 0.4, [100, 10, 120, 30])]
        self.assertEqual(train_detector.outcomes(dets, row, "loose"), ([0.8], [0.4], 1))
        limits, f1s = train_detector.thresholds([dets], [row], ["loose", "mark"])
        self.assertAlmostEqual(limits["loose"], 0.8, places=5)
        self.assertEqual(f1s["loose"], 1.0)
        self.assertIsNone(limits["mark"])

    def test_padded_matches_hazards_letterbox(self):
        img = self.rng.integers(0, 255, (123, 457, 3), np.uint8)
        for size in (64, 416, 640):
            canvas, scales = train_detector.padded(img, size)
            blob, want = hazards.letterbox(img, size, swap=False)
            self.assertEqual(cv.dnn.blobFromImage(canvas).tobytes(), blob.tobytes())
            self.assertEqual(scales, want)

    def test_incomplete_run_refused_by_loader(self):
        out = self.root / "run"
        with self.assertRaises(RuntimeError):
            with run_dir(out) as root:
                (root / "run.json").write_text(json.dumps({"version": onnx_detector.VERSION}))
                raise RuntimeError
        with self.assertRaises(ValueError):
            onnx_detector.load(out, "0" * 64)

    def test_bounded_false_hold_calibration_prevents_collapse(self):
        classes = ["litter", "liquid_stain"]
        # 20 dry tune frames where liquid_stain fires weakly (0.01..0.15) on every frame.
        dry_rows = [
            row_only(
                f"dry-{i}", "hd10k", "tune", self.rng,
                present={"litter": False, "liquid_stain": False},
            )
            for i in range(20)
        ]
        dry_scores = [0.01 + 0.007 * i for i in range(19)] + [0.15]  # max=0.15, 19th=0.136
        dry_dets = [[("liquid_stain", s, [10, 10, 30, 30])] for s in dry_scores]

        # 4 wet tune frames: one weak hit at 0.015 (tempts 0.010 collapse) + 3 clean hits >= 0.55.
        wet_rows = [
            row_only(
                f"wet-{i}", "hd10k", "tune", self.rng,
                [("liquid_stain", (10, 10, 40, 40))],
                present={"litter": "unknown", "liquid_stain": True},
            )
            for i in range(4)
        ]
        wet_dets = [
            [("liquid_stain", 0.015, [12, 12, 38, 38])],
            [("liquid_stain", 0.55, [12, 12, 38, 38])],
            [("liquid_stain", 0.72, [12, 12, 38, 38])],
            [("liquid_stain", 0.84, [12, 12, 38, 38])],
        ]
        # 2 litter tune frames to ensure litter calibration stays unaffected.
        lit_rows = [
            row_only(
                f"lit-{i}", "hd10k", "tune", self.rng,
                [("litter", (20, 20, 50, 50))],
                present={"litter": True, "liquid_stain": "unknown"},
            )
            for i in range(2)
        ]
        lit_dets = [[("litter", 0.75, [22, 22, 48, 48])], [("litter", 0.80, [22, 22, 48, 48])]]

        rows = dry_rows + wet_rows + lit_rows
        dets = dry_dets + wet_dets + lit_dets

        # Bounded v2 calibration enforces <= 5% dry-frame false holds (at most 1 of 20).
        cal = {}
        limits_v2, f1s_v2 = train_detector.thresholds(
            dets, rows, classes, max_false_hold_rate=0.05, details=cal
        )
        self.assertIsNotNone(limits_v2["liquid_stain"])
        self.assertGreater(limits_v2["liquid_stain"], 0.14)
        self.assertLessEqual(cal["liquid_stain"]["false_hold_rate"], 0.05)
        self.assertEqual(cal["liquid_stain"]["status"], "calibrated")
        self.assertEqual(cal["liquid_stain"]["negative_rows"], 20)
        # Count actual dry-frame false holds at the chosen threshold.
        actual_fhr = sum(s >= limits_v2["liquid_stain"] for s in dry_scores) / len(dry_scores)
        self.assertLessEqual(actual_fhr, 0.05)
        self.assertAlmostEqual(limits_v2["litter"], 0.75, places=5)
        self.assertEqual(f1s_v2["litter"], 1.0)

        # Inseparable case: all wet hits sit below dry noise (<= 0.08 while dry fires up to 0.15).
        insep_wet_dets = [
            [("liquid_stain", s, [12, 12, 38, 38])] for s in (0.015, 0.03, 0.05, 0.08)
        ]
        cal_insep = {}
        limits_insep, f1s_insep = train_detector.thresholds(
            dry_dets + insep_wet_dets + lit_dets,
            rows,
            classes,
            max_false_hold_rate=0.05,
            details=cal_insep,
        )
        self.assertIsNone(limits_insep["liquid_stain"])
        self.assertEqual(f1s_insep["liquid_stain"], 0.0)
        self.assertEqual(cal_insep["liquid_stain"]["status"], "uncalibrated_hold_disabled")

        # Zero negative tune rows for liquid_stain: v1 collapses to ~0.015,
        # whereas v2 disables the uncalibrated head cleanly instead of emitting 0.010.
        limits_v1_pos, _ = train_detector.thresholds(wet_dets, wet_rows, ["liquid_stain"])
        self.assertLess(limits_v1_pos["liquid_stain"], 0.02)
        cal_noneg = {}
        limits_v2_pos, _ = train_detector.thresholds(
            wet_dets, wet_rows, ["liquid_stain"], max_false_hold_rate=0.05, details=cal_noneg
        )
        self.assertIsNone(limits_v2_pos["liquid_stain"])
        self.assertEqual(cal_noneg["liquid_stain"]["status"], "uncalibrated_hold_disabled")
        self.assertEqual(cal_noneg["liquid_stain"]["reason"], "no_negative_tune_rows")

        # Optional explicit score floor allows calibrated cut when precision >= 0.5.
        cal_floor = {}
        limits_floor, _ = train_detector.thresholds(
            wet_dets,
            wet_rows,
            ["liquid_stain"],
            max_false_hold_rate=0.05,
            min_uncalibrated_hold_score=0.50,
            details=cal_floor,
        )
        self.assertIsNotNone(limits_floor["liquid_stain"])
        self.assertGreaterEqual(limits_floor["liquid_stain"], 0.50)
        self.assertEqual(cal_floor["liquid_stain"]["status"], "calibrated")


if __name__ == "__main__":
    unittest.main()
