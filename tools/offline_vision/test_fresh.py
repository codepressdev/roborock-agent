"""Generated fixtures only. No credentials, recordings or external assets."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import debris_model
import family_pack
import floor_policy
import fresh_compare
import fresh_match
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
from fixtures import scene
from localio import STEP, np, run_dir, write_json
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
            times = iter([0, end, end, end])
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
