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


if __name__ == "__main__":
    unittest.main()
