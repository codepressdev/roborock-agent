"""Synthetic known-answer sequences only. No real data, weights or network."""

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import family_pack
import floor_policy
import fresh_pack
import generate_family
import hazards
import real_eval
import realdata
import realdata_sources as registry
import review_packet as audit
import target_compare
import test_family
import test_guidance as fake
import test_realdata as synth
import train_family
from debris_model import Model
from localio import np, run_dir

W, H = 640, 360
SCALE416 = (416 / 640) ** 2


class Stub:
    """A predictor scripted by the frame number painted into the image."""

    def __init__(self, script):
        self.script = script

    def predict(self, bgr):
        return self.script.get(int(bgr[0, 0, 0]), [])


def obj(cls, box):
    area = (box[2] - box[0]) * (box[3] - box[1])
    return {
        "class": cls,
        "box": [float(v) for v in box],
        "area": {"native": area, "416": area * SCALE416, "640": float(area)},
        "bin": {},
        "mask_derived": cls == "liquid_stain",
        "source_class": cls,
    }


class Data:
    """Rows shaped like realdata.load output, plus a matching image()."""

    def __init__(self):
        self.rows, self.script = [], {}

    def add(
        self,
        objects,
        calls=(),
        *,
        split="test",
        group,
        seq=None,
        frame=None,
        present=None,
        source="hd10k",
    ):
        n = len(self.rows)
        if present is None:
            present = {
                k: any(o["class"] == k for o in objects)
                for k in ("litter", "liquid_stain")
            }
        values = list(present.values())
        clean = False if True in values else "unknown" if "unknown" in values else True
        self.rows.append(
            dict(
                id=f"{source}:private/{n:04d}.jpg",
                source=source,
                split=split,
                group=group,
                sequence=seq,
                frame=frame,
                time_s=None if frame is None else frame * 0.5,
                path=f"private/{n:04d}.jpg",
                file=f"/private/data/{n:04d}.jpg",
                sha256=f"{n:064x}",
                bytes=1000,
                width=W,
                height=H,
                orientation="stored",
                license="test",
                clean=clean,
                present=present,
                objects=objects,
                ignore=[],
            )
        )
        self.script[n] = list(calls)

    def sequence(self, name, frames):
        for i, (objects, calls) in enumerate(frames):
            self.add(objects, calls, group="hd10k:rec", seq=name, frame=i)

    def module(self, pin="manifest-pin"):
        mod = ModuleType("realdata")

        def load(manifest, given):
            if given != pin:
                raise ValueError("pin")
            return [dict(r) for r in self.rows]

        def image(row):
            return np.full(
                (H, W, 3),
                self.rows.index(next(r for r in self.rows if r["id"] == row["id"])),
                np.uint8,
            )

        mod.load, mod.image = load, image
        return mod


A = [100, 100, 120, 120]
A2 = [104, 100, 124, 120]
ON_A = ("litter", 0.9, [102, 102, 118, 118])
ON_A2 = ("litter", 0.9, [106, 102, 122, 118])
B = [300, 200, 305, 206]  # 30 px²: the tiny bin
C = [200, 150, 230, 170]
L = [50, 50, 90, 90]
UNKNOWN = {"litter": "unknown", "liquid_stain": "unknown"}


def known_answers():
    d = Data()
    # Visible, absent for 1 s (two keyframes at 2 Hz), then visible again.
    d.sequence(
        "hd10k:rec_1",
        [
            ([obj("litter", A)], [ON_A]),
            ([obj("litter", A)], [ON_A]),
            ([], [("litter", 0.8, [400, 300, 420, 320])]),  # clean with a distractor
            ([], []),
            ([obj("litter", A2)], [ON_A2]),
            ([obj("litter", A2)], [ON_A2]),
            ([obj("litter", A2), obj("litter", B)], [ON_A2]),
        ],
    )
    # Absent for only 0.5 s: never a return.
    d.sequence(
        "hd10k:rec_2",
        [
            ([obj("litter", C)], []),
            ([], []),
            ([obj("litter", C)], []),
            ([obj("litter", C)], []),
        ],
    )
    d.sequence(
        "hd10k:rec_3",
        [
            ([obj("liquid_stain", L)], [("litter", 0.7, [60, 60, 80, 80])]),
            ([obj("liquid_stain", L)], [("liquid_stain", 0.6, [55, 55, 85, 85])]),
            ([obj("liquid_stain", L)], [("mark", 0.9, [60, 60, 80, 80])]),
        ],
    )
    d.add(
        [],
        [("litter", 0.5, [10, 10, 20, 20])],
        group="taco:batch",
        present=UNKNOWN,
        source="taco",
    )
    return d


def score(d, split="test", arms=None):
    with patch.dict("sys.modules", {"realdata": d.module()}):
        frames = real_eval.real_frames(Path("manifest"), "manifest-pin", split)
        arms = arms or {"stub": real_eval.PredictorArm("stub", Stub(d.script), "t")}
        detail = io.StringIO()
        cards = real_eval.score(frames, arms, "real", detail)
    return cards, detail.getvalue()


class KnownAnswers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cards, cls.detail = score(known_answers())
        cls.card = cls.cards["stub"]

    def test_confusion_and_clean(self):
        c = self.card
        self.assertEqual(c["frames"], 15)
        self.assertEqual(c["groups"], 4)
        self.assertEqual(c["sequences"], 3)
        self.assertEqual(c["ignored_calls"], 0)
        self.assertEqual(
            c["confusion"],
            {
                "litter": {"litter": 5, "clean": 3},
                "clean": {"litter": 1, "clean": 2},
                "liquid": {"litter": 1, "abstain": 1, "mark": 1},
                "unknown": {"litter": 1},
            },
        )
        self.assertEqual(c["clean"]["frames"], 3)
        self.assertEqual(c["clean"]["alerts"], 1)
        self.assertAlmostEqual(c["clean"]["alert_rate"], 1 / 3)
        self.assertEqual(c["clean"]["alert_rate_95"], [0.0, 0.5])
        self.assertEqual(c["abstention"]["frames"], 1)
        self.assertAlmostEqual(c["abstention"]["rate"], 1 / 15)
        self.assertEqual(c["abstention"]["reasons"], {"liquid": 1})
        self.assertEqual(c["calls"], {"litter": 8, "hold": 1, "mark": 1})

    def test_classes_and_bins(self):
        litter = self.card["classes"]["litter"]
        self.assertEqual(
            {k: litter[k] for k in ("tp", "fp", "fn", "tn", "unknown")},
            dict(tp=5, fp=2, fn=4, tn=4, unknown=1),
        )
        self.assertAlmostEqual(litter["recall"], 5 / 9)
        self.assertAlmostEqual(litter["precision"], 5 / 7)
        self.assertEqual(litter["recall_95"][0], 0.0)
        self.assertAlmostEqual(litter["recall_95"][1], 5 / 6)
        bins = litter["bins"]
        self.assertEqual(bins["640"]["<64"], dict(objects=1, hits=0, recall=0.0))
        self.assertIsNone(bins["640"]["64-255"])
        self.assertEqual(bins["640"][">=256"], dict(objects=8, hits=5, recall=5 / 8))
        self.assertEqual(bins["416"]["<64"], dict(objects=1, hits=0, recall=0.0))
        self.assertEqual(bins["416"]["64-255"], dict(objects=8, hits=5, recall=5 / 8))
        self.assertIsNone(bins["416"][">=256"])

    def test_return_proxy_and_leads(self):
        litter = self.card["classes"]["litter"]
        self.assertEqual(
            litter["returns"],
            dict(
                sequences=3,
                sequences_skipped=0,
                events=1,
                unscored=0,
                reacquired=1,
                recall=1.0,
                recall_95=[1.0, 1.0],
            ),
        )
        self.assertEqual(
            litter["tracks"],
            dict(count=4, detected=2, lead_frames_median=1.5, lead_frames_mean=1.5),
        )
        liquid = self.card["classes"]["liquid_stain"]
        self.assertEqual(liquid["returns"]["events"], 0)
        self.assertIsNone(liquid["returns"]["recall"])
        self.assertEqual(liquid["tracks"]["detected"], 1)
        self.assertEqual(liquid["tracks"]["lead_frames_median"], 1.0)

    def test_return_needs_tracker_continuity(self):
        d = known_answers()
        # A jump on the second post-return frame restarts the two-hit tracker.
        d.script[5] = [("litter", 0.9, [500, 102, 516, 118])]
        litter = score(d)[0]["stub"]["classes"]["litter"]
        self.assertEqual(litter["returns"]["events"], 1)
        self.assertEqual(litter["returns"]["reacquired"], 0)

    def test_liquid_is_unsafe_never_a_hit(self):
        liquid = self.card["liquid"]
        self.assertEqual(
            liquid,
            dict(
                objects=3,
                unsafe=2,
                unsafe_rate=2 / 3,
                unsafe_95=[2 / 3, 2 / 3],
                unsafe_frames=2,
                mark_on_liquid=1,
            ),
        )
        stats = self.card["classes"]["liquid_stain"]
        self.assertEqual((stats["tp"], stats["fn"], stats["fp"]), (1, 2, 0))
        self.assertNotIn("mark", self.card["classes"])
        self.assertNotIn("clean", self.card["confusion"]["liquid"])

    def test_liquid_negative(self):
        d = Data()
        for calls in (
            [("litter", 0.9, [60, 60, 80, 80])],
            [("mark", 0.9, [60, 60, 80, 80])],
            [("loose", 0.9, [60, 60, 80, 80])],
        ):
            d.add([obj("liquid_stain", L)], calls, group="g")
        card = score(d)[0]["stub"]
        self.assertEqual(card["liquid"]["unsafe"], 3)
        self.assertEqual(card["liquid"]["mark_on_liquid"], 1)
        self.assertEqual(card["classes"]["liquid_stain"]["tp"], 0)
        self.assertEqual(card["confusion"], {"liquid": {"litter": 2, "mark": 1}})
        self.assertEqual(card["clean"]["frames"], 0)
        # Class-agnostic zero-shot boxes are unsafe on liquid as well.
        zero = real_eval.PredictorArm(
            "zero", Stub({0: [("coco_39", 0.4, [60, 60, 80, 80])]}), "zero_shot", True
        )
        card = score(d, arms={"zero": zero})[0]["zero"]
        self.assertEqual(card["liquid"]["unsafe"], 1)

    def test_ignore_boxes_are_dont_care(self):
        d = Data()
        soft = [200, 200, 240, 240]
        d.add(
            [obj("liquid_stain", L)],
            [
                ("liquid_stain", 0.9, [205, 205, 235, 235]),
                ("litter", 0.9, [210, 210, 230, 230]),
                ("liquid_stain", 0.8, [55, 55, 85, 85]),
            ],
            group="g",
        )
        d.rows[0]["ignore"] = [{"class": "liquid_stain", "box": soft}]
        card = score(d)[0]["stub"]
        self.assertEqual(card["ignored_calls"], 2)
        liquid = card["classes"]["liquid_stain"]
        self.assertEqual((liquid["tp"], liquid["fp"], liquid["fn"]), (1, 0, 0))
        litter = card["classes"]["litter"]
        # The dropped litter call leaves a known litter negative.
        self.assertEqual((litter["fp"], litter["tn"]), (0, 1))
        self.assertEqual(card["liquid"]["unsafe"], 0)
        # A soft ring's ignore box encloses its liquid core: the core still
        # scores, and a non-hold call on the core is still unsafe.
        ring = Data()
        ring.add(
            [obj("liquid_stain", L)],
            [
                ("liquid_stain", 0.9, [55, 55, 85, 85]),
                ("litter", 0.9, [60, 60, 80, 80]),
                ("liquid_stain", 0.5, [42, 42, 50, 50]),
            ],
            group="g",
        )
        ring.rows[0]["ignore"] = [{"class": "liquid_stain", "box": [40, 40, 100, 100]}]
        card = score(ring)[0]["stub"]
        self.assertEqual(card["ignored_calls"], 1)
        liquid = card["classes"]["liquid_stain"]
        self.assertEqual((liquid["tp"], liquid["fp"], liquid["fn"]), (1, 0, 0))
        self.assertEqual(card["liquid"]["unsafe"], 1)
        d.rows[0]["ignore"] = [{"class": "crumb", "box": soft}]
        with self.assertRaises(ValueError):
            score(d)

    def test_soft_only_liquid_keeps_litter_returns(self):
        d = known_answers()
        # A clean frame in the return gap whose only liquid is a soft edge.
        row = d.rows[3]
        row.update(
            present={"litter": False, "liquid_stain": "unknown"},
            clean="unknown",
            ignore=[{"class": "liquid_stain", "box": [500, 300, 540, 340]}],
        )
        card = score(d)[0]["stub"]
        litter = card["classes"]["litter"]
        self.assertEqual(litter["returns"]["sequences"], 3)
        self.assertEqual(litter["returns"]["reacquired"], 1)
        self.assertEqual(litter["tracks"]["count"], 4)
        liquid = card["classes"]["liquid_stain"]["returns"]
        self.assertEqual((liquid["sequences"], liquid["sequences_skipped"]), (2, 1))
        self.assertEqual(card["clean"]["frames"], 2)
        self.assertEqual(card["confusion"]["unknown"], {"litter": 1, "clean": 1})
        # Litter is still a known negative there; liquid is not.
        self.assertEqual(card["classes"]["litter"]["tn"], 4)
        self.assertEqual(card["classes"]["liquid_stain"]["unknown"], 2)

    def test_taco_rows_are_never_negatives(self):
        d = Data()
        present = {"litter": True, "liquid_stain": "unknown"}
        d.add(
            [obj("litter", A)],
            [ON_A, ("litter", 0.5, [400, 300, 420, 320])],
            group="taco:b",
            present=present,
            source="taco",
        )
        d.rows[0]["scene_tags"] = ["Indoor, Man-made"]
        d.add([], [ON_A], group="taco:b", present=UNKNOWN, source="taco")
        card = score(d)[0]["stub"]
        litter = card["classes"]["litter"]
        self.assertEqual((litter["tp"], litter["fp"], litter["tn"]), (1, 1, 0))
        self.assertEqual(card["clean"]["frames"], 0)
        liquid = card["classes"]["liquid_stain"]
        self.assertEqual((liquid["fp"], liquid["tn"], liquid["unknown"]), (0, 0, 2))

    def test_unmapped_class_is_refused(self):
        d = Data()
        d.add([], [("crumb", 0.9, [10, 10, 20, 20])], group="g")
        with self.assertRaises(ValueError):
            score(d)

    def test_unlabelled_train_frames_are_not_negatives(self):
        d = Data()
        d.add(
            [],
            [("litter", 0.9, [10, 10, 20, 20])],
            split="train",
            group="g",
            present=UNKNOWN,
        )
        d.add([], [], split="train", group="g", present=UNKNOWN)
        # A solid-train frame: liquid was never annotated.
        d.add(
            [obj("litter", A)],
            [("liquid_stain", 0.9, [300, 300, 320, 320])],
            split="train",
            group="g",
            present={"litter": True, "liquid_stain": "unknown"},
        )
        card = score(d, "train")[0]["stub"]
        self.assertEqual(card["clean"]["frames"], 0)
        self.assertEqual(card["clean"]["alerts"], 0)
        litter = card["classes"]["litter"]
        self.assertEqual((litter["fp"], litter["tn"], litter["unknown"]), (0, 0, 2))
        self.assertEqual(litter["fn"], 1)
        liquid = card["classes"]["liquid_stain"]
        self.assertEqual((liquid["fp"], liquid["tn"], liquid["unknown"]), (0, 0, 3))
        self.assertEqual(card["confusion"]["unknown"], {"litter": 1, "clean": 1})
        self.assertIsNone(card["classes"]["litter"]["returns"])

    def test_inconsistent_rows_are_refused(self):
        for change in (
            dict(clean=True),
            dict(present={"litter": False, "liquid_stain": False}),
            dict(objects=[obj("mark", A)]),
        ):
            d = Data()
            d.add([obj("litter", A)], group="g")
            d.rows[0].update(change)
            with self.assertRaises(ValueError):
                score(d)

    def test_detail_is_per_example(self):
        rows = [json.loads(line) for line in self.detail.splitlines()]
        self.assertEqual(len(rows), 15)
        self.assertTrue(all(r["id"].endswith(".jpg") for r in rows))

    def test_bootstrap_single_group(self):
        d = Data()
        d.add([obj("litter", A)], [ON_A], group="g")
        card = score(d)[0]["stub"]
        self.assertIsNone(card["classes"]["litter"]["recall_95"])
        self.assertEqual(card["timing"]["images"], 1)
        self.assertEqual(card["timing"]["threads"], 1)


class Freeze(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.data = known_answers()
        self.data.add([obj("litter", A)], [ON_A], split="tune", group="hd10k:tune")
        detector = ModuleType("onnx_detector")
        detector.load = lambda run, pin: Stub(self.data.script)
        self.modules = {"realdata": self.data.module(), "onnx_detector": detector}

    def args(self, name, split="test"):
        return SimpleNamespace(
            command="real",
            out=self.root / "runs" / name,
            manifest=self.root / "manifest",
            pin_manifest="manifest-pin",
            split=split,
            fixed15=False,
            model=None,
            pin=None,
            fit=None,
            fit_pin=None,
            finetuned=[["yolo_real", "run", "model-pin"]],
            zero_shot=None,
        )

    def test_test_split_is_scored_once(self):
        (self.root / "runs").mkdir()
        with patch.dict("sys.modules", self.modules):
            first = self.args("first")
            real_eval.run(first)
            audit.complete(first.out)
            names = ("settings.json", "detail.jsonl", "aggregate.json")
            before = audit.verify_run(first.out, names)
            with self.assertRaises(FileExistsError):
                real_eval.run(self.args("second"))
            self.assertFalse((self.root / "runs" / "second").exists())
            self.assertEqual(audit.verify_run(first.out, names), before)
            marker = audit.read(self.root / "runs" / "real-eval-real-test.json")
            self.assertEqual(marker["arms"], ["yolo_real"])
            self.assertEqual(marker["run"], "first")
            # Development splits may be rescored under new names.
            real_eval.run(self.args("tune1", "tune"))
            real_eval.run(self.args("tune2", "tune"))
        aggregate = audit.read(first.out / "aggregate.json", 8 * 1024**2)
        self.assertEqual(aggregate["version"], "real-eval-1")
        self.assertFalse(aggregate["motion_authorized"])
        text = json.dumps(aggregate)
        for row in self.data.rows:
            for key in ("id", "path", "file", "sha256", "group", "sequence"):
                if row[key]:
                    self.assertNotIn(row[key], text)
        self.assertNotIn("manifest-pin", text)
        self.assertNotIn("model-pin", text)
        card = aggregate["cards"]["yolo_real"]
        self.assertEqual(card["classes"]["litter"]["tp"], 5)
        self.assertEqual(set(card["sources"]), {"hd10k", "taco"})
        self.assertEqual(card["sources"]["taco"]["frames"], 1)
        self.assertEqual(
            aggregate["correspondence"]["predicted"]["liquid_stain"], "hold"
        )
        settings = audit.read(first.out / "settings.json")
        self.assertEqual(settings["threads"], 1)
        self.assertFalse(settings["opencl"])

    def test_schema_rejects_private_fields(self):
        (self.root / "runs").mkdir()
        with patch.dict("sys.modules", self.modules):
            args = self.args("first")
            real_eval.run(args)
        good = audit.read(args.out / "aggregate.json", 8 * 1024**2)
        real_eval.check_public(good)
        card = good["cards"]["yolo_real"]
        for bad in (
            dict(good, id="hd10k:private"),
            dict(good, extra=1),
            dict(good, caveats=["see private/0001.jpg"]),
            dict(good, caveats=["f" * 64]),
            dict(good, caveats=["image 0001.png"]),
            dict(good, cards={"yolo_real": dict(card, examples=[1])}),
            dict(good, cards={"yolo_real": dict(card, frames_list=[{"truth": 1}])}),
            dict(good, cards={"yolo_real": dict(card, sha256="0")}),
            dict(good, cards={"yolo_real": dict(card, path="x")}),
            dict(good, cards={"a/b/c": card}),
        ):
            with self.assertRaises(ValueError):
                real_eval.check_public(bad)


class ByPixels:
    """A predictor scripted per decoded image, for manifests built by realdata."""

    def __init__(self, script):
        self.script = script

    def predict(self, bgr):
        return self.script.get(hashlib.sha256(bgr.tobytes()).hexdigest(), [])


class RealManifest(unittest.TestCase):
    """The merged realdata module builds the manifest from synthetic archives."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        (self.root / "runs").mkdir()

    def build(self, source, members, **kw):
        path = self.root / f"{source}.zip"
        pin = synth.write_zip(path, members)
        unpinned = registry.SOURCES[source]._replace(sha256="")
        with (
            patch.dict(registry.SOURCES, {source: unpinned}),
            patch("sys.stdout", io.StringIO()),
        ):
            return realdata.build(source, path, pin, self.root / source, **kw)

    def evaluate(self, manifest, pin, calls, name, split="test"):
        rows = [r for r in realdata.load(manifest, pin) if r["split"] == split]
        script = {}
        for row in rows:
            key = hashlib.sha256(realdata.image(row).tobytes()).hexdigest()
            script[key] = calls(row)
        detector = ModuleType("onnx_detector")
        detector.load = lambda run, given: ByPixels(script)
        args = SimpleNamespace(
            command="real",
            out=self.root / "runs" / name,
            manifest=manifest,
            pin_manifest=pin,
            split=split,
            fixed15=False,
            model=None,
            pin=None,
            fit=None,
            fit_pin=None,
            finetuned=[["yolo_real", "run", "model-pin"]],
            zero_shot=None,
        )
        with patch.dict("sys.modules", {"onnx_detector": detector}):
            real_eval.run(args)
        result = audit.read(args.out / "aggregate.json", 8 * 1024**2)
        return rows, result["cards"]["yolo_real"]

    def test_hd10k_soft_edges_and_sequences(self):
        members = synth.hd10k_members()
        rec, chunk = synth.TEST[0][:2]
        stems = [synth.name(rec, chunk, synth.NS + 500_000_000 * k) for k in range(3)]
        mask = np.zeros((synth.H, synth.W, 3), np.uint8)
        mask[28:47, 28:42, 2] = 60  # soft ring
        mask[30:45, 30:40, 2] = 255  # liquid core
        members[f"{synth.TOP}test/liquid_dirts_masks/scene_1/{stems[1]}.png"] = (
            synth.png(mask)
        )
        other = synth.name("2022-2-17-9-0-0", 1, synth.NS)
        soft = np.zeros((synth.H, synth.W, 3), np.uint8)
        soft[70:75, 70:75, 2] = 100  # soft-only liquid
        members[f"{synth.TOP}test/liquid_dirts_masks/scene_2/{other}.png"] = synth.png(
            soft
        )
        manifest, pin = self.build("hd10k", members, allow_unlicensed=["hd10k"])

        def calls(row):
            stem = Path(row["path"]).stem
            if stem == stems[1]:
                return [
                    ("liquid_stain", 0.8, [32, 33, 38, 43]),  # on the core
                    ("litter", 0.6, [28, 28, 30, 30]),  # soft ring only
                ]
            if stem == stems[2]:
                return [("litter", 0.9, row["objects"][0]["box"])]
            if stem == other:
                return [("litter", 0.7, [100, 10, 110, 20])]
            return []

        rows, card = self.evaluate(manifest, pin, calls, "hd10k")
        by_stem = {Path(r["path"]).stem: r for r in rows}
        self.assertEqual(
            by_stem[stems[1]]["ignore"][0]["box"], [28.0, 28.0, 42.0, 47.0]
        )
        self.assertEqual(by_stem[other]["present"]["liquid_stain"], "unknown")
        self.assertTrue(all(r["scene_tags"] == [] for r in rows))
        self.assertEqual(card["frames"], 4)
        self.assertEqual(card["sequences"], 2)
        self.assertEqual(card["ignored_calls"], 1)
        self.assertEqual(
            card["confusion"],
            {
                "clean": {"clean": 1},
                "liquid": {"abstain": 1},
                "litter": {"litter": 1},
                "unknown": {"litter": 1},
            },
        )
        self.assertEqual((card["clean"]["frames"], card["clean"]["alerts"]), (1, 0))
        litter = card["classes"]["litter"]
        self.assertEqual((litter["tp"], litter["fp"], litter["fn"]), (1, 1, 0))
        self.assertEqual(litter["returns"]["sequences"], 2)
        liquid = card["classes"]["liquid_stain"]
        self.assertEqual((liquid["tp"], liquid["fp"], liquid["unknown"]), (1, 0, 1))
        self.assertEqual(
            (liquid["returns"]["sequences"], liquid["returns"]["sequences_skipped"]),
            (1, 1),
        )
        self.assertEqual(card["liquid"]["unsafe"], 0)
        self.assertEqual(set(card["sources"]), {"hd10k"})

    def test_taco_rows_are_never_negatives(self):
        manifest, pin = self.build("taco", synth.coco_members(), test_fraction=0.5)
        rows = [r for r in realdata.load(manifest, pin) if r["split"] == "test"]
        self.assertTrue(rows)
        stray = [("litter", 0.9, [100, 70, 110, 80])]
        _, card = self.evaluate(manifest, pin, lambda row: stray, "taco")
        self.assertEqual(card["frames"], len(rows))
        self.assertEqual(card["clean"]["frames"], 0)
        litter = card["classes"]["litter"]
        # Annotated images are labelled, so a call off every box is a false
        # positive there; unannotated images are unknown and give nothing.
        annotated = sum(r["present"]["litter"] is True for r in rows)
        self.assertTrue(annotated)
        self.assertEqual((litter["tn"], litter["fp"]), (0, annotated))
        self.assertEqual(litter["unknown"], len(rows) - annotated)
        self.assertEqual(card["classes"]["liquid_stain"]["unknown"], len(rows))
        self.assertIsNone(card["classes"]["litter"]["returns"])
        self.assertEqual(card["sequences"], 0)


class Pack(unittest.TestCase):
    """The prior adapters reproduce fresh_pack's native card on generated plans."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.tmp = tmp
        cls.root = root = Path(tmp.name).resolve()
        key = family_pack.save_manifest(root / "pack.json", test_family.synthetic(root))
        cls.plan = root / "plan"
        with run_dir(cls.plan) as out:
            cls.pin = generate_family.build(root, key, out, 60, 2)
        cls.sizes = (30, 60)
        with patch.object(train_family, "SIZES", cls.sizes):
            with run_dir(root / "fit") as out:
                cls.fit_pin = train_family.train(cls.plan, cls.pin, out, cls.sizes)
            cls.model = train_family.load(out, cls.fit_pin, 60)
        cls.fit = out

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_native_card_matches_fresh_pack(self):
        info, _ = generate_family.open_plan(self.plan, self.pin)
        fixed23 = Model(self.model.forests, floor_policy.THRESHOLDS)
        args = SimpleNamespace(plan=self.plan, plan_pin=self.pin, detector=None)
        with patch.object(hazards, "Detector", return_value=fake.Detector(None)):
            expected = fresh_pack.run(args, info, dict(fixed15=None, fixed23=fixed23))
        ref = real_eval.target_tracking.Reference.build(
            real_eval.fixtures.scene(), None
        )
        arms = {
            "fixed15": real_eval.PriorArm("fixed15", None, ref),
            "fixed23": real_eval.PriorArm("fixed23", fixed23, ref),
        }
        native = real_eval.NativeCard(fake.Detector(None))
        frames = real_eval.pack_frames(self.plan, self.pin)
        cards = real_eval.score(frames, arms, "pack", io.StringIO(), native)
        got = native.cards()
        for arm in arms:
            self.assertEqual(got[arm], expected["cards"]["native"][arm])
        self.assertEqual(got["fixed23"]["views"], 4)
        card = cards["fixed23"]
        self.assertEqual(card["frames"], 4)
        self.assertIsNone(card["classes"]["loose"]["returns"])
        self.assertEqual(set(card["classes"]["loose"]["bins"]), {"native"})
        self.assertNotIn("liquid", card)
        # Native truth: clean, mixed, hazard and unknown originals.
        self.assertEqual(sum(card["confusion"].get("unknown", {}).values()), 1)
        self.assertEqual(sum(card["confusion"].get("loose+mark", {}).values()), 1)
        mixed = card["classes"]["loose"]
        self.assertEqual(mixed["tp"] + mixed["fn"], 1)
        real_eval.check_public(real_eval.public("pack", "test", arms, cards, native))

    def test_pack_command_loads_prior_arms(self):
        weights = self.root / "detector.onnx"
        weights.write_bytes(b"stand-in")
        args = SimpleNamespace(
            command="pack",
            out=self.root / "pack-runs" / "first",
            plan=self.plan,
            plan_pin=self.pin,
            detector=weights,
            fixed15=True,
            model=self.fit,
            pin="fixed23-pin",
            fit=self.fit,
            fit_pin=self.fit_pin,
            finetuned=None,
            zero_shot=None,
        )
        args.out.parent.mkdir()
        fixed23 = Model(self.model.forests, floor_policy.THRESHOLDS)
        with (
            patch.object(train_family, "SIZES", self.sizes),
            patch.object(hazards, "SHA", audit.digest(weights)),
            patch.object(hazards, "Detector", return_value=fake.Detector(None)),
            patch.object(target_compare, "checkpoint", return_value=fixed23),
        ):
            real_eval.run(args)
            with self.assertRaises(FileExistsError):
                real_eval.run(
                    SimpleNamespace(**dict(vars(args), out=args.out.parent / "b"))
                )
        result = audit.read(args.out / "aggregate.json", 8 * 1024**2)
        self.assertEqual(
            set(result["cards"]),
            {
                "fixed15",
                "fixed23",
                "family30_tune",
                "family30_common",
                "family60_tune",
                "family60_common",
            },
        )
        self.assertEqual(set(result["native_card"]), set(result["cards"]))
        self.assertIsNone(result["native_card"]["fixed15"]["mark"])


if __name__ == "__main__":
    unittest.main()
