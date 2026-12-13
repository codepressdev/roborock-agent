"""Generated fixtures only. No credentials, recordings or external assets."""

import argparse
import io
import json
import tempfile
import unittest
from collections import Counter
from itertools import chain, repeat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import debris_model
import family_pack
import floor_policy
import fresh_compare
import fresh_match
import fresh_real
import fresh_pack
import fresh_replay
import generate_family
import guidance_score
import hazards
import review_packet as audit
import target_tracking
import test_family
import test_guidance as fake
import test_target_compare
import train_family
from fixtures import jpeg, scene
from localio import STEP, Frame, np, run_dir, write_json
from replay import MAX_AGE


def play(modes, changes=None, skip=False, delay=None, problem=None):
    times = iter([0])
    matcher = fake.Controlled(modes)
    matcher.costs = {}
    rows = fake.frames(len(modes), changes or {})

    def frames():
        nonlocal times
        for i, row in enumerate(rows):
            end = (delay or {}).get(i, 10)
            # The tick starts at 0 and every later clock read returns `end`.
            times = chain([0], repeat(end))
            yield row

    with patch.object(fresh_replay, "CLOCK", side_effect=lambda: next(times)):
        return list(
            fresh_replay.sequence(
                frames(),
                "prefix",
                {i * STEP: i + 1 for i in range(len(modes))},
                "mock",
                matcher,
                fake.Detector(problem),
                skip,
            )
        )


class Replay(unittest.TestCase):
    def test_skip_and_completion(self):
        for skip in (True, False):
            events = play(["vacuum"] * 5, skip=skip, delay={0: STEP + MAX_AGE + 1})
            self.assertEqual(events[0]["invalid"], "expired")
            self.assertEqual(events[1]["invalid"], "skip" if skip else "expired")
            self.assertEqual(events[1]["costs"]["decode"], 0 if skip else 10)
            self.assertEqual([e["track"] for e in events], [0, 0, 1, 2, 3])
        events = play(["vacuum"] * 4, {1: "boundary"}, delay={1: MAX_AGE})
        self.assertEqual(events[1]["invalid"], "expired")
        self.assertFalse(events[2]["pause"])
        self.assertTrue(events[3]["pause"])

    def test_breaks(self):
        for issue in ("gap", "stale", "duplicate", "decode", "frozen"):
            events = play(["vacuum"] * 4, {1: issue})
            self.assertEqual(events[1]["invalid"], issue)
            self.assertIsNone(events[2]["raw_mode"])
            self.assertEqual(events[2]["track"], 1)
        failed = play(["vacuum"] * 3, problem="failed_model")
        self.assertTrue(
            all(e["invalid"] == "failure" and e["track"] == 0 for e in failed)
        )

    def test_hold(self):
        events = play(
            [
                "clean",
                "clean",
                "vacuum",
                "vacuum",
                "lost",
                "vacuum",
                "vacuum",
                "mixed",
                "vacuum",
                "vacuum",
            ],
            {0: "floor", 1: "floor", 8: "cable"},
        )
        self.assertTrue(events[3]["pause"] and events[6]["pause"])
        self.assertFalse(events[5]["pause"])
        self.assertTrue(all(e["raw_mode"] is None for e in events[7:]))
        labels = fake.labels(events)
        for label in labels.values():
            label["possible_liquid"] = "yes"
        for judgments in (labels, {}):
            stats, _ = guidance_score.clearance(
                events, judgments, guidance_score.Discard()
            )
            self.assertEqual(stats["authorized"] + stats["shown"], 0)

    def test_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            inputs = test_target_compare.generated(root, short=True)
            original = audit.read(inputs)
            original.pop("photo")
            prior = root / "original.json"
            write_json(prior, original)
            audit.audit(prior, root / "review")
            args = SimpleNamespace(
                inputs=inputs,
                audit_inputs=prior,
                audit=root / "review",
                detector=inputs,
                prefix_labels=None,
                return_labels=None,
                pin="private",
            )
            rng = np.random.default_rng(42)
            x = rng.normal(size=(100, len(debris_model.SCHEMA))).astype(np.float32)
            forest, _ = train_family.fit(
                x, np.arange(100, dtype=np.int32) % 2, [("mock", 0)] * 100, 500, 0
            )
            model = debris_model.Model([forest, forest], floor_policy.THRESHOLDS)
            arms = dict(fixed15=None, fixed23=model, grid_on=model, grid_off=model)
            args.command = "source"
            args.out = root / "comparison"
            with (
                patch.object(hazards, "Detector", return_value=fake.Detector(None)),
                patch.object(
                    fresh_compare, "inputs", return_value=({"recipes": []}, {}, arms)
                ),
            ):
                fresh_compare.run(args)
            audit.complete(args.out)
            result = audit.read(args.out / "aggregate.json", 8 * 1024**2)
            self.assertEqual(len(result["runs"]), 16)
            self.assertEqual(len(list(args.out.glob("partial-*.json"))), 16)
            self.assertNotIn("private", json.dumps(result))
            args.out = root / "interrupted"
            with (
                patch.object(
                    fresh_compare, "inputs", return_value=({"recipes": []}, {}, arms)
                ),
                patch.object(
                    fresh_replay,
                    "run_window",
                    side_effect=[
                        (
                            result["runs"][0]["windows"][w],
                            [{"costs": Counter(), "invalid": None, "backlog_ns": 0}],
                            1,
                        )
                        for w in audit.WINDOWS
                    ]
                    + [KeyboardInterrupt()],
                ),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    fresh_compare.run(args)
            self.assertTrue((args.out / "partial-01.json").is_file())
            self.assertTrue((args.out / "INCOMPLETE").is_file())
            self.assertFalse((args.out / "COMPLETE").exists())
            for item in result["runs"]:
                table = item["windows"]["return"]
                self.assertEqual(table["trained_both"]["proxy"]["checks"], 3)
                self.assertEqual(item["timing"]["ticks"], 879)
                self.assertEqual(item["vs_sequential23"]["status"], "failed")
                self.assertEqual(sum(table["check_losses"].values()), 3)
                self.assertFalse(table["timing"]["invalid"].get("failure"))
                if item["arm"] == "fixed15":
                    self.assertEqual(
                        table["modes"]["classes"]["mark"]["unavailable"], 378
                    )
                self.assertEqual(table["timing"]["ticks"], 379)
                self.assertEqual(table["clearance"]["authorized"], 0)
                self.assertEqual(table["trained_both"]["exact"]["unknown"], 378)


class Pack(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name).resolve()
        key = family_pack.save_manifest(root / "pack.json", test_family.synthetic(root))
        self.plan = root / "plan"
        with run_dir(self.plan) as out:
            self.pin = generate_family.build(root, key, out, 60, 2)
        self.args = SimpleNamespace(
            command="qa",
            plan=self.plan,
            plan_pin=self.pin,
            out=root / "qa",
            detector=None,
        )

    def test_blind(self):
        (self.root / "test1.png").unlink()
        fresh_compare.run(self.args)
        audit.complete(self.args.out)
        report = audit.read(self.args.out / "aggregate.json")
        self.assertEqual(report["related"], 8)
        self.assertEqual(report["excluded_tracks"]["test"], 5)
        with self.assertRaises(FileExistsError):
            fresh_compare.run(self.args)
        self.args.out = self.root / "failed"
        self.args.plan_pin = "0" * 64
        with self.assertRaises(ValueError):
            fresh_compare.run(self.args)
        self.assertTrue((self.args.out / "INCOMPLETE").exists())

    def test_cards(self):
        sizes = (30, 60)
        with patch.object(train_family, "SIZES", sizes):
            with run_dir(self.root / "fit") as out:
                key = train_family.train(self.plan, self.pin, out, sizes)
            model = train_family.load(out, key, 60)
        info, _ = generate_family.open_plan(self.plan, self.pin)
        arms = dict(fixed15=None, forest=model, grid_on=model, grid_off=model)
        with patch.object(hazards, "Detector", return_value=fake.Detector(None)):
            result = fresh_pack.run(self.args, info, arms)
        self.assertNotIn("test1", json.dumps(result))
        cards = result["cards"]
        self.assertIsNone(cards["native"]["forest"]["loose"]["tiny"]["recall"])
        self.assertEqual(cards["scaled"]["forest"]["loose"]["tiny"]["regions"], 1)
        self.assertEqual(cards["scaled"]["forest"]["loose"]["visibility_loss"], 1)
        self.assertEqual(cards["return"]["grid_off"]["links"], 0)
        self.assertEqual(len(result["families"]), 1)
        self.assertEqual(cards["return"]["forest"]["loose"]["returns"], 1)
        self.assertTrue(
            any(
                key.startswith("none/")
                for key in cards["scaled"]["forest"]["confusion"]
            )
        )
        for arm in arms:
            self.assertEqual(cards["native"][arm]["holds"], 4)
            self.assertEqual(cards["return"][arm]["views"], 8)
        ref = target_tracking.Reference.build(scene(), None)
        on, off = [
            fresh_match.TimedMatcher(k, model, ref) for k in ("grid_on", "grid_off")
        ]
        for i in range(2):
            a, b = on.match(scene(i=i)), off.match(scene(i=i))
            self.assertEqual(a["proposals"], b["proposals"])
            self.assertEqual(a["raw"], b["raw"])


PRIOR = ("fixed15", "fixed23", "grid_on", "grid_off")
BOX = [40, 50, 70, 70]
LIQUID = [80, 20, 110, 40]


class Clock:
    """Advances `step` per read and on demand, shared by every timed module."""

    def __init__(self, step=0):
        self.now, self.step = 0, step

    def __call__(self):
        self.now += self.step
        return self.now

    def advance(self, ns):
        self.now += ns


class Hazards:
    """Stands in for the YOLOX-S hazard model: no objects, 1 ms of work."""

    def __init__(self, clock):
        self.clock, self.problem = clock, None

    def infer(self, image):
        self.clock.advance(1_000_000)
        return [], None


class Stub:
    """A stub ONNX predictor with the onnx_detector.load contract."""

    def __init__(self, clock, classes, rows, delay=2_000_000):
        self.clock, self.classes, self.rows, self.delay = clock, classes, rows, delay
        self.calls = 0

    def predict(self, bgr):
        if bgr.ndim != 3 or bgr.dtype != np.uint8:
            raise ValueError("BGR uint8 required")
        self.calls += 1
        self.clock.advance(self.delay)
        return [(c, s, list(b)) for c, s, b in self.rows]


def prior_model():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(100, len(debris_model.SCHEMA))).astype(np.float32)
    forest, _ = train_family.fit(
        x, np.arange(100, dtype=np.int32) % 2, [("mock", 0)] * 100, 500, 0
    )
    return debris_model.Model([forest, forest], floor_policy.THRESHOLDS)


def source_args(root):
    inputs = test_target_compare.generated(root, short=True)
    original = audit.read(inputs)
    original.pop("photo")
    prior = root / "original.json"
    write_json(prior, original)
    audit.audit(prior, root / "review")
    return SimpleNamespace(
        command="source",
        inputs=inputs,
        audit_inputs=prior,
        audit=root / "review",
        detector=inputs,
        prefix_labels=None,
        return_labels=None,
        pin="private",
    )


class RealArms(unittest.TestCase):
    """Version real-1 detector arms on the generated recording."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = root = Path(tmp.name).resolve()
        cls.args = source_args(root)
        model = prior_model()
        cls.arms = dict(fixed15=None, fixed23=model, grid_on=model, grid_off=model)
        cls.without = cls.source("without", None)
        clock = Clock(1000)
        cls.stubs = {
            "real": Stub(clock, ("litter", "liquid_stain"), [("litter", 0.9, BOX)]),
            "liquid": Stub(
                clock,
                ("loose", "mark", "liquid_stain"),
                [("loose", 0.9, BOX), ("liquid_stain", 0.6, LIQUID)],
            ),
            "slow": Stub(
                clock, ("litter", "liquid_stain"), [("litter", 0.9, BOX)], 10**9
            ),
        }
        cls.runs = [
            ("yolo_real", Path("/runs/real"), "a" * 64),
            ("yolo_fict", Path("/runs/liquid"), "b" * 64),
            ("yolo_real_fict", Path("/runs/slow"), "c" * 64),
            ("nano0", Path("/weights/nano.onnx"), "d" * 64),
        ]
        cls.out = cls.source("with", cls.runs, clock)

    @classmethod
    def source(cls, name, runs, clock=None):
        clock = clock or Clock(1000)
        args = SimpleNamespace(**vars(cls.args), out=cls.root / name)
        if runs:
            args.detector_run = runs

        def finetuned(path, pin):
            return cls.stubs[path.name]

        def run_info(path):
            return path, {"thresholds": {c: 0.5 for c in cls.stubs[path.name].classes}}

        def zero(*a, **k):
            raise ValueError("SHA-256 mismatch")

        with (
            patch.object(hazards, "Detector", return_value=Hazards(clock)),
            patch.object(fresh_replay, "CLOCK", clock),
            patch.object(fresh_match, "CLOCK", clock),
            patch.object(fresh_real, "CLOCK", clock),
            patch.object(fresh_real.onnx_detector, "load", side_effect=finetuned),
            patch.object(fresh_real.onnx_detector, "read_run", side_effect=run_info),
            patch.object(fresh_real.zero_shot, "load", side_effect=zero),
            patch.object(
                fresh_compare, "inputs", return_value=({"recipes": []}, {}, cls.arms)
            ),
        ):
            fresh_compare.run(args)
        audit.complete(args.out)
        return audit.read(args.out / "aggregate.json", 32 * 1024**2)

    def entries(self, arm):
        return [r for r in self.out["real"]["runs"] if r["arm"] == arm]

    def test_prior_arms_identical(self):
        self.assertNotIn("real", self.without)
        prior = [r for r in self.out["runs"] if r["arm"] in PRIOR]
        self.assertEqual(len(prior), len(self.without["runs"]))
        for a, b in zip(prior, self.without["runs"], strict=True):
            self.assertEqual(json.dumps(a), json.dumps(b))
        for key in self.without:
            if key != "runs":
                self.assertEqual(
                    json.dumps(self.out[key]), json.dumps(self.without[key])
                )
        new = {r["arm"] for r in self.out["runs"] if r["arm"] not in PRIOR}
        self.assertEqual(new, {"yolo_real", "yolo_fict", "yolo_real_fict"})
        for r in self.out["runs"]:
            if r["arm"] in new:
                self.assertEqual(r["version"], "real-1")
                self.assertIn(
                    r["vs_sequential23"]["status"], ("met", "failed", "unverified")
                )
        self.assertNotIn("private", json.dumps(self.out))
        self.assertNotIn("a" * 64, json.dumps(self.out))

    def test_unavailable(self):
        arms = self.out["real"]["arms"]
        self.assertEqual(arms["nano0"]["status"], "unavailable")
        self.assertEqual(arms["nano0"]["reason"], "load_failed")
        self.assertEqual(arms["nano0"]["error"], "ValueError")
        self.assertFalse(self.entries("nano0"))
        self.assertEqual(
            arms["yolo_real"]["slots"], {"litter": "loose", "liquid_stain": "hold"}
        )
        _, status = fresh_real.load(None)
        self.assertEqual(
            {k: (v["status"], v["reason"]) for k, v in status.items()},
            {k: ("unavailable", "not_supplied") for k in fresh_real.NAMES},
        )
        parser = argparse.ArgumentParser()
        parser.add_argument("--d", type=fresh_real.spec, action="append")
        self.assertEqual(
            parser.parse_args(["--d", "nano0=/w/a:b.onnx:" + "e" * 64]).d,
            [("nano0", Path("/w/a:b.onnx"), "e" * 64)],
        )
        for bad in ("other=/x:1", "nano0=/x", "nano0=:1", "yolo_real"):
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                parser.parse_args(["--d", bad])

    def test_slow_predictor_expires(self):
        self.assertEqual(MAX_AGE, 400 * 10**6)
        self.assertEqual(fresh_real.MAX_AGE, MAX_AGE)
        self.assertEqual(self.out["real"]["limit_ms"], 400)
        entries = self.entries("yolo_real_fict")
        self.assertEqual(len(entries), 4)
        for entry in entries:
            att = entry["attribution"]
            self.assertEqual(att["outcomes"]["missed"], 0)
            self.assertEqual(att["outcomes"]["detected"], 0)
            self.assertEqual(att["outcomes"]["vetoed"], 0)
            expired = (
                att["outcomes"]["expired_after_decision"]
                + att["outcomes"]["expired_before_decode"]
            )
            self.assertGreater(expired, 0)
            self.assertEqual(expired + att["outcomes"]["invalid_input"], att["samples"])
            self.assertFalse(att["would_hit_granted"])
            if entry["schedule"] == "skip":
                self.assertGreater(att["outcomes"]["expired_before_decode"], 0)
            else:
                self.assertEqual(att["outcomes"]["expired_before_decode"], 0)
            profile = entry["profile"]
            self.assertGreaterEqual(profile["over_limit"], expired)
            self.assertEqual(
                profile["over_limit"] / profile["age_ticks"],
                profile["over_limit_share"],
            )
            self.assertGreaterEqual(profile["stages"]["detector"]["median_ms"], 500)
        # The same box without the delay is detected or vetoed, never expired.
        for entry in self.entries("yolo_real"):
            att = entry["attribution"]["outcomes"]
            self.assertEqual(att["expired_after_decision"], 0)
            self.assertEqual(att["expired_before_decode"], 0)

    def test_liquid_holds_and_nothing_authorized(self):
        for entry in self.entries("yolo_fict"):
            att = entry["attribution"]
            self.assertEqual(att["outcomes"]["detected"], 0)
            self.assertEqual(att["hits"], 0)
            self.assertEqual(att["vetoed_by"]["liquid"], att["outcomes"]["vetoed"])
            self.assertGreater(att["outcomes"]["vetoed"], 0)
        for r in self.out["runs"]:
            for w in audit.WINDOWS:
                table = r["windows"][w]
                self.assertEqual(table["clearance"]["authorized"], 0)
                self.assertEqual(table["clearance"]["shown"], 0)
                if r["arm"] == "yolo_fict":
                    self.assertEqual(table["trained_both"]["proxy"]["stable_hits"], 0)
                    self.assertFalse(table["trained_both"]["proxy"]["pause"])
        for entry in self.out["real"]["runs"]:
            self.assertEqual(entry["authorized"], 0)
        self.assertFalse(self.out["real"]["motion_authorized"])
        self.assertNotIn('"motion_authorized": true', json.dumps(self.out))
        ref = target_tracking.Reference.build(scene(), None)
        image = scene()[155:251, 250:378].copy()
        arm = fresh_real.real_eval.PredictorArm("x", self.stubs["liquid"], "finetuned")
        matcher = fresh_real.DetectorMatcher(arm, ref)
        sample = dict(width=128, height=96)
        for _ in range(3):
            result = matcher.match(image)
            self.assertIsNone(result["target"])
            self.assertEqual((result["track"], result["pause"]), (0, False))
            self.assertEqual(result["reason"], "liquid_hold")
            self.assertIsNone(fresh_replay.guidance_replay.candidate(result))
        arm = fresh_real.real_eval.PredictorArm("x", self.stubs["real"], "finetuned")
        matcher = fresh_real.DetectorMatcher(arm, ref)
        # Textured ground so the motion rule can register consecutive views.
        textured = test_target_compare.moving(1.0, 0, 0)
        tracks = [matcher.match(textured) for _ in range(2)]
        self.assertEqual([t["track"] for t in tracks], [1, 2])
        self.assertTrue(tracks[1]["pause"])
        self.assertEqual(tracks[1]["target"], BOX)
        self.assertTrue(fresh_replay.guidance_replay.bounded(BOX, sample))

    def test_profile(self):
        real = self.out["real"]
        self.assertEqual(real["threads"]["setting"], "setNumThreads(0)")
        arms = {r["arm"] for r in real["runs"]}
        self.assertEqual(
            arms, set(PRIOR) | {"yolo_real", "yolo_fict", "yolo_real_fict"}
        )
        self.assertEqual(len(real["runs"]), len(self.out["runs"]))
        for entry in real["runs"]:
            self.assertEqual(entry["threads"], [1])
            self.assertGreater(entry["peak_rss_mib"], 0)
            self.assertGreaterEqual(entry["startup_ms"], 0)
            self.assertEqual(entry["checks"]["return_checks"]["of"], 3)
            self.assertIn("vs_sequential23", entry)
            self.assertEqual(entry["attribution"]["samples"], 878)
            tables = [
                entry["profile"],
                *(w["profile"] for w in entry["windows"].values()),
            ]
            for p in tables:
                stages = p["stages"]
                self.assertEqual(set(stages), set(real["stages"]))
                for k in ("hazard_model", "floor_geometry", "read_decode", "total"):
                    for stat in ("median_ms", "p95_ms", "max_ms"):
                        self.assertIsNotNone(stages[k][stat])
                self.assertGreaterEqual(stages["hazard_model"]["median_ms"], 1.0)
                parts = sum(
                    stages[k]["mean_ms"] for k in real["stages"] if k != "total"
                )
                total = stages["total"]["mean_ms"]
                self.assertAlmostEqual(parts + p["unattributed"]["mean_ms"], total, 6)
                # Unmeasured gaps are a few clock reads, far below 2% of a tick.
                self.assertGreaterEqual(p["unattributed"]["max_ms"], 0)
                self.assertLess(p["unattributed"]["mean_ms"], 0.02 * total)
            self.assertEqual(
                sum(w["attribution"]["samples"] for w in entry["windows"].values()), 878
            )
            att = entry["attribution"]
            self.assertEqual(sum(att["outcomes"].values()), 878)
            for truth in att["by_truth"].values():
                self.assertEqual(set(truth), set(fresh_real.OUTCOMES))
        for entry in self.entries("yolo_real"):
            self.assertGreaterEqual(
                entry["profile"]["stages"]["detector"]["median_ms"], 2.0
            )


def textured(n):
    """Distinct textured frames that the motion rule can register."""
    base = test_target_compare.moving(1.0, 0, 0)
    for i in range(n):
        image = base.copy()
        image[:10, :10] = i * 10
        data = jpeg(image)
        key = {
            "frame": i + 1,
            "latest": i + 1,
            "tick_ns": i * STEP,
            "receipt_ns": i * STEP,
        }
        yield key, Frame(i + 1, i * STEP, 0, len(data)), False, io.BytesIO(data)


class Attribution(unittest.TestCase):
    """One detector arm over distinct frames, through the replay's own sequence."""

    def play(self, delay, skip, n=8, rows=None):
        clock = Clock(1000)
        stub = Stub(
            clock,
            ("litter", "liquid_stain"),
            rows or [("litter", 0.9, target_box())],
            delay,
        )
        arm = fresh_real.real_eval.PredictorArm("yolo_real", stub, "finetuned")
        ref = target_tracking.Reference.build(scene(), None)
        matcher = fresh_real.DetectorMatcher(arm, ref)
        with (
            patch.object(fresh_replay, "CLOCK", clock),
            patch.object(fresh_real, "CLOCK", clock),
        ):
            events = list(
                fresh_replay.sequence(
                    textured(n),
                    "prefix",
                    {i * STEP: i + 1 for i in range(n)},
                    "mock",
                    matcher,
                    Hazards(clock),
                    skip,
                )
            )
        labs = [SimpleNamespace(ns=i * STEP, box=target_box()) for i in range(n)]
        return events, fresh_real.attribute(events, "prefix", labs)

    def test_detected_then_expired(self):
        events, att = self.play(2_000_000, False)
        self.assertEqual(att["outcomes"]["missed"], 1)
        self.assertEqual(att["outcomes"]["detected"] + att["outcomes"]["vetoed"], 7)
        self.assertEqual(att["by_truth"]["present"]["missed"], 1)
        self.assertEqual(att["hits"], 7)
        self.assertTrue(events[1]["pause"])
        for skip in (False, True):
            events, att = self.play(10**9, skip)
            out = att["outcomes"]
            self.assertEqual(out["missed"] + out["detected"] + out["vetoed"], 0)
            self.assertEqual(
                out["expired_after_decision"] + out["expired_before_decode"], 8
            )
            self.assertEqual(out["expired_before_decode"] > 0, skip)
            self.assertEqual(att["would_hit_if_not_expired"], 0)
            self.assertFalse(att["would_hit_granted"])
            self.assertTrue(all(e["track"] == 0 and not e["pause"] for e in events))

    def test_would_hit_is_diagnostic(self):
        events, att = self.play(100_000_000, False)
        self.assertEqual(att["outcomes"]["expired_after_decision"], 0)
        self.assertEqual(att["hits"], 7)
        # The third prediction takes 1 s. Its backlog also expires the fourth.
        with patch.object(Stub, "predict", slow_third):
            events, att = self.play(100_000_000, False)
        self.assertEqual(
            [e["invalid"] for e in events[2:5]], ["expired", "expired", None]
        )
        self.assertEqual(events[2]["pre_expiry"]["track"], 3)
        self.assertEqual(events[3]["pre_expiry"]["track"], 1)
        self.assertEqual([e["track"] for e in events], [1, 2, 0, 0, 1, 2, 3, 4])
        self.assertEqual(att["outcomes"]["expired_after_decision"], 2)
        self.assertEqual(att["outcomes"]["missed"], 2)
        # Counted apart and never granted: the hit total excludes it.
        self.assertEqual(att["would_hit_if_not_expired"], 1)
        self.assertEqual(att["hits"], 4)

    def test_liquid_vetoes(self):
        rows = [
            ("litter", 0.9, target_box()),
            ("liquid_stain", 0.5, [100, 300, 160, 340]),
        ]
        events, att = self.play(2_000_000, False, rows=rows)
        self.assertEqual(att["outcomes"]["vetoed"], 8)
        self.assertEqual(att["vetoed_by"]["liquid"], 8)
        self.assertEqual(att["hits"], 0)
        self.assertTrue(
            all(e["candidate"] is None and e["raw_box"] is None for e in events)
        )
        self.assertTrue(all(e["motion_authorized"] is False for e in events))


def target_box():
    return [270, 205, 370, 240]


def slow_third(self, bgr):
    self.calls += 1
    self.clock.advance(self.delay if self.calls != 3 else 10**9)
    return [(c, s, list(b)) for c, s, b in self.rows]


class CountingHazard:
    """Simulated 640px YOLOX-S hazard detector recording invocations and CPU cost."""

    def __init__(self, clock, delay_ns=224_000_000, objects=(), problem=None):
        self.clock = clock
        self.delay_ns = delay_ns
        self.objects = list(objects)
        self.problem = problem
        self.calls = 0

    def infer(self, image):
        self.calls += 1
        self.clock.advance(self.delay_ns)
        if self.problem:
            return [], self.problem
        return [dict(o) for o in self.objects], None


class SequenceStub:
    """Stub predictor whose per-tick detections follow a scripted schedule."""

    def __init__(self, clock, classes, schedule, delay_ns=35_000_000):
        self.clock = clock
        self.classes = classes
        self.schedule = list(schedule)
        self.delay_ns = delay_ns
        self.calls = 0

    def predict(self, bgr):
        idx = self.calls
        self.calls += 1
        self.clock.advance(self.delay_ns)
        return [(c, s, list(b)) for c, s, b in self.schedule[idx]]


def textured_long(n):
    """Distinct textured frames for arbitrary sequence lengths (no uint8 overflow)."""
    base = test_target_compare.moving(1.0, 0, 0)
    for i in range(n):
        image = base.copy()
        image[:10, :10] = ((i * 7) % 256, (i * 13) % 256, (i * 29) % 256)
        data = jpeg(image)
        key = {
            "frame": i + 1,
            "latest": i + 1,
            "tick_ns": i * STEP,
            "receipt_ns": i * STEP,
        }
        yield key, Frame(i + 1, i * STEP, 0, len(data)), False, io.BytesIO(data)


class LazyHazardGating(unittest.TestCase):
    """Two-stage candidate-first lazy hazard gating vs unconditional 640px hazard."""

    def _run(self, schedule, *, lazy_hazard, floor_v2=False, hazard_objects=(), hazard_problem=None):
        clock = Clock(1000)
        stub = SequenceStub(clock, ("litter", "liquid_stain"), schedule, delay_ns=35_000_000)
        arm = fresh_real.real_eval.PredictorArm("yolo_real", stub, "finetuned")
        ref = target_tracking.Reference.build(scene(), None)
        matcher = fresh_real.DetectorMatcher(arm, ref)
        hazard = CountingHazard(
            clock, delay_ns=224_000_000, objects=hazard_objects, problem=hazard_problem
        )
        n = len(schedule)
        with (
            patch.object(fresh_replay, "CLOCK", clock),
            patch.object(fresh_real, "CLOCK", clock),
        ):
            events = list(
                fresh_replay.sequence(
                    textured_long(n),
                    "prefix",
                    {i * STEP: i + 1 for i in range(n)},
                    "mock",
                    matcher,
                    hazard,
                    skip=False,
                    lazy_hazard=lazy_hazard,
                    floor_v2=floor_v2,
                )
            )
        return events, hazard, fresh_real.profile(events)

    def test_lazy_hazard_skips_90_percent_empty_ticks_and_cuts_median_cpu_over_3x(self):
        # 100 ticks: 90% empty, 10% candidate ticks (five 2-tick candidate streaks).
        candidate_indices = {8, 9, 28, 29, 48, 49, 68, 69, 88, 89}
        schedule = [
            [("litter", 0.9, target_box())] if i in candidate_indices else []
            for i in range(100)
        ]

        v1_events, v1_hazard, v1_prof = self._run(schedule, lazy_hazard=False)
        v2_events, v2_hazard, v2_prof = self._run(schedule, lazy_hazard=True, floor_v2=True)

        # Unconditional v1 calls hazard on every tick and never records hazard_skipped.
        self.assertEqual(v1_hazard.calls, 100)
        self.assertTrue(all("hazard_skipped" not in e for e in v1_events))
        self.assertNotIn("hazard_skipped", v1_prof)

        # Two-stage v2 calls hazard ONLY on the 10 candidate ticks.
        self.assertEqual(v2_hazard.calls, 10)
        self.assertEqual(v2_prof["hazard_skipped"], 90)
        for i, ev in enumerate(v2_events):
            if i in candidate_indices:
                self.assertFalse(ev["hazard_skipped"])
                self.assertGreaterEqual(ev["costs"]["hazard_model"], 224_000_000)
            else:
                self.assertTrue(ev["hazard_skipped"])
                self.assertEqual(ev["costs"]["hazard_model"], 0)
                self.assertEqual(ev["costs"]["floor"], 0)
                self.assertIsNone(ev["candidate"])
                self.assertFalse(ev["motion_authorized"])

        # Median per-tick CPU time drops by >3x (~259 ms -> ~35 ms, >7x speedup).
        v1_median_ms = v1_prof["stages"]["total"]["median_ms"]
        v2_median_ms = v2_prof["stages"]["total"]["median_ms"]
        self.assertGreater(v1_median_ms / v2_median_ms, 3.0)
        self.assertEqual(v2_prof["stages"]["hazard_model"]["median_ms"], 0.0)
        self.assertGreaterEqual(v1_prof["stages"]["hazard_model"]["median_ms"], 224.0)

        # Candidate ticks with 2-hit streaks still detect cleanly with floor_v2.
        detected_ticks = [
            i for i, e in enumerate(v2_events) if fresh_real.outcome(e) == ("detected", None)
        ]
        self.assertEqual(detected_ticks, [9, 29, 49, 69, 89])

    def test_lazy_hazard_runs_checks_on_candidates_liquid_holds_and_failures(self):
        # Empty tick skips, liquid hold runs & vetoes, candidate tick with obstacle vetoes.
        schedule = [
            [],
            [("liquid_stain", 0.8, LIQUID)],
            [("litter", 0.9, target_box())],
            [("litter", 0.9, target_box())],
        ]
        obstacle = [{"kind": "chair", "box": [280, 210, 340, 235]}]
        events, hazard, _ = self._run(
            schedule, lazy_hazard=True, floor_v2=True, hazard_objects=obstacle
        )
        self.assertEqual(hazard.calls, 3)
        self.assertTrue(events[0]["hazard_skipped"])
        self.assertFalse(events[1]["hazard_skipped"])
        self.assertEqual(fresh_real.outcome(events[1]), ("vetoed", "liquid"))
        self.assertEqual(fresh_real.outcome(events[3]), ("vetoed", "hazard_model"))

        # Model failure fails closed on candidate ticks while empty ticks stay non-authorizing.
        failed_events, failed_hazard, _ = self._run(
            [[], [("litter", 0.9, target_box())]],
            lazy_hazard=True,
            hazard_problem="failed_model",
        )
        self.assertEqual(failed_hazard.calls, 1)
        self.assertTrue(failed_events[0]["hazard_skipped"])
        self.assertEqual(failed_events[1]["invalid"], "failure")

    def test_fast_hazard_spec_parsing(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--fast-hazard", type=fresh_real.fast_hazard_spec)
        parsed = parser.parse_args(
            ["--fast-hazard", "yolox_nano=/w/yolox_nano.onnx:" + "a" * 64]
        )
        self.assertEqual(
            parsed.fast_hazard, ("yolox_nano", Path("/w/yolox_nano.onnx"), "a" * 64)
        )
        for bad in ("unknown=/x:1", "yolox_nano=/x", "yolox_nano=:1"):
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                parser.parse_args(["--fast-hazard", bad])
