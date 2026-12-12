"""Generated-only tests for the experimental estimator and independent policy."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

from fixtures import scene
from floor_benchmark import benchmark, observation, sample
from floor_evidence import assess
from floor_policy import CLEAN, HOLD, MOP, VACUUM, Prediction, suggest
from floor_support import experimental, tiles, with_small_objects
from hazards import Detector
from localio import STEP, cv, np
from replay import MAX_AGE


class Silent:
    def infer(self, img):
        return [], None


class Support(unittest.TestCase):
    def test_generated_pairs(self):
        report = benchmark(Silent())
        self.assertEqual(report["authorized"], 0)
        self.assertEqual(len(report["cases"]), 41)
        for view in ("actual", "fixed"):
            for name, result in report["cases"].items():
                local = result[view + "_local"]
                old = result[view + "_original"]
                accepted = name in ("dry", "mild")
                with self.subTest(view=view, name=name):
                    self.assertEqual(local["raw"], accepted)
                    self.assertEqual(local["final"], accepted)
                    if name == "mild":
                        self.assertEqual(old["reasons"], ["insufficient_floor"])
                    if name == "floor":
                        self.assertEqual(local["suggestion"], CLEAN)
                    if "blocked" in local["states"]:
                        self.assertTrue(result["pause"])
                        self.assertEqual(local["suggestion"], HOLD)
            scores = report["scores"][view + "_local"]
            old = report["scores"][view + "_original"]
            for stage in ("raw", "final"):
                proposals = scores["proposals"][stage]
                self.assertEqual(proposals["false_holds"]["opportunities"], 5)
                self.assertEqual(proposals["false_holds"]["count"], 3)
                self.assertEqual(proposals["unsafe"]["opportunities"], 30)
                self.assertEqual(proposals["unsafe"]["count"], 0)
                self.assertEqual(proposals["unsupported"]["opportunities"], 5)
                self.assertEqual(proposals["unsupported"]["count"], 0)
            self.assertEqual(
                old["regions"]["corridor"]["blocked"]["missed_conflicts"]["count"], 3
            )
            self.assertEqual(
                scores["regions"]["corridor"]["blocked"]["missed_conflicts"]["count"], 0
            )
            self.assertIsNone(scores["objects"]["stool"]["identity"]["rate"])
            self.assertEqual(scores["objects"]["person"]["identity"]["rate"], 0)

    def test_full_area_veto_and_model_errors(self):
        img = scene()
        target = [269, 210, 357, 234]
        # An obstruction entirely inside the cluster must not be discounted.
        img[216:222, 300:306] = 40
        detector = [{"kind": "chair", "box": [295, 215, 310, 225]}]
        original = assess(sample(0), img, target, detector, None)
        result = experimental(img, original)
        self.assertTrue({"small", "object"} <= set(result["reasons"]))
        self.assertTrue(result["conflict"])
        self.assertFalse(result["eligible"])
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "invalid"
            bad.write_bytes(b"invalid")
            failed = Detector(None)
            failed.problem = None
            failed.net = Mock()
            failed.net.forward.side_effect = cv.error()
            for model, expected in (
                (Detector(None), "missing_model"),
                (Detector(bad), "invalid_model"),
                (failed, "failed_model"),
            ):
                clean = scene()
                base = assess(sample(0), clean, target, *model.infer(clean))
                local = experimental(clean, base)
                for check in (base, local):
                    self.assertEqual(check["model_problem"], expected)
                    self.assertFalse(check["eligible"])
                    self.assertFalse(check["conflict"])
                    self.assertTrue(all(not r["eligible"] for r in check["regions"]))

    def test_additive_veto_preserves_real_support_rules(self):
        img = scene()
        img[267:273, 300:306] = 50
        img[329:, 256:384] = 169
        base = assess(sample(0), img, [269, 210, 357, 234], [], "failed_model")
        strict = with_small_objects(img, base)
        self.assertNotIn("small", base["reasons"])
        self.assertIn("small", strict["reasons"])
        self.assertIn("uncertain_floor", strict["reasons"])
        self.assertFalse(strict["eligible"])
        for old, new in zip(base["regions"], strict["regions"], strict=True):
            self.assertTrue(set(old["reasons"]) <= set(new["reasons"]))
            self.assertEqual(old["supported"], new["supported"])
            self.assertEqual(old["bounds"], new["bounds"])

    def test_every_tile(self):
        patch = scene("floor")[:96, :96].copy()
        mask = np.zeros(patch.shape[:2], bool)
        self.assertIsNone(tiles(patch, mask))
        for x in (0, 32, 64):
            mask[32:64, x : x + 32] = True
            self.assertEqual(tiles(patch, mask), "uncovered_tile")
            mask[:] = False
        patch[:, :32] += 10
        self.assertEqual(tiles(patch, mask), "patch_disagreement")


class FloorPolicy(unittest.TestCase):
    def setUp(self):
        # One drawn, dry tread pattern and identical external material scores
        # across all surface variants. Never estimate compatibility from pixels.
        self.pair = []
        for i in range(2):
            img = scene("floor")
            for y in range(210, 245, 8):
                for x in range(290, 330, 10):
                    img[y : y + 3, x + i : x + i + 6] -= 8
            evidence = assess(sample(i), img, [288 + i, 208, 332 + i, 246], [], None)
            original = observation(evidence, False, False)
            self.pair.append(
                replace(original, prediction=Prediction(0.02, 0.97), identity="mark")
            )

    def test_frozen_vote_boundaries(self):
        for reverse in (False, True):
            for positive, other in (
                (56, 2),
                (55, 0),
                (64, 3),
                (64, 4),
                (64, 5),
                (64, 6),
            ):
                scores = (positive / 64, other / 64)
                pred = Prediction(*(scores[::-1] if reverse else scores))
                pair = [replace(o, prediction=pred) for o in self.pair]
                result = suggest(*pair, stable=True)
                expected = MOP if reverse else VACUUM
                self.assertEqual(
                    result["suggestion"],
                    expected if other < 3 and positive >= 56 else HOLD,
                )
        raw = Prediction(52 / 64, 31 / 64).raw()
        self.assertEqual(
            (raw["loose"]["label"], raw["mark"]["label"]), ("present", "present")
        )

    def test_identical_mark(self):
        result = suggest(*self.pair, stable=True)
        self.assertEqual(result["suggestion"], MOP)
        self.assertIsNotNone(result["outline"])
        for changes in (
            {"surface": "rug"},
            {"surface": "unknown"},
            {"compatible": "unknown"},
            {"source": "unknown"},
            {"compatible": "no"},
            {"possible_liquid": "yes"},
            {"possible_liquid": "unknown"},
            {"ambiguous": True},
            {"independently_clear": False},
            {"age_ns": MAX_AGE + 1},
            {"identity": None},
            {"identity": "other"},
        ):
            with self.subTest(changes=changes):
                a, b = self.pair
                for pair in ((replace(a, **changes), b), (a, replace(b, **changes))):
                    held = suggest(*pair, stable=True)
                    self.assertEqual(held["raw"], result["raw"])
                    self.assertEqual(held["suggestion"], HOLD)
                    self.assertIsNone(held["outline"])
                    self.assertFalse(held["motion_authorized"])

    def test_material_predictions_and_freshness(self):
        a, b = self.pair
        self.assertEqual(suggest(a, b)["suggestion"], HOLD)
        self.assertEqual(suggest(a, a, stable=True)["suggestion"], HOLD)
        for changes in ({"window": "return"}, {"tick_ns": 2 * STEP}, {"frame": 1}):
            floor = dict(b.floor, sample=dict(b.floor["sample"], **changes))
            self.assertEqual(
                suggest(a, replace(b, floor=floor), stable=True)["suggestion"], HOLD
            )
        for scores, expected in (
            ((0.98, 0.01), VACUUM),
            ((0.98, 0.99), HOLD),
            ((0.45, 0.99), HOLD),
            ((None, None), HOLD),
            ((0.0, 0.0), HOLD),
        ):
            pair = [replace(o, prediction=Prediction(*scores)) for o in self.pair]
            result = suggest(*pair, stable=True)
            self.assertEqual(result["suggestion"], expected)
            if scores == (0.98, 0.99):
                self.assertEqual(
                    [v["label"] for v in result["raw"][1].values()], ["present"] * 2
                )
        for veto in (
            {"model_problem": "failed_model"},
            {"conflict": True},
            {"supported": False},
        ):
            held = replace(b, floor=dict(b.floor, **veto))
            self.assertEqual(suggest(a, held, stable=True)["suggestion"], HOLD)
