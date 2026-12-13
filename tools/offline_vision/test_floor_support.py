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
from floor_support import assess_v2, experimental, geometry_v2, tiles, with_small_objects
from hazards import Detector, geometry as geometry_v1, regions as hazard_regions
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


def wood_floor(
    seed=0,
    base_bgr=(96, 132, 174),
    grad_y=36.0,
    grad_x=14.0,
    vertical_planks=False,
    plank_span=12.0,
    box=(270, 206, 356, 238),
    add_crumbs=True,
):
    """Synthetic textured wood-grain floor with perspective lighting falloff."""
    h, w = 360, 640
    rng = np.random.default_rng(seed)
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    img = np.empty((h, w, 3), dtype=np.float32)
    for c, val in enumerate(base_bgr):
        img[..., c] = val + 0.5 * grad_y * yy + 0.5 * grad_x * xx
    # Plank tone variation + subtle seams + directional wood grain.
    if vertical_planks:
        plank_w = 48
        for x0 in range(0, w, plank_w):
            shift = rng.uniform(-plank_span, plank_span)
            img[:, x0 : x0 + plank_w] += shift
            img[:, x0 : x0 + 1] -= 10.0
        grain = np.sin(np.linspace(0, 38 * np.pi, w, dtype=np.float32))[None, :] * 3.5
    else:
        plank_h = 34
        for y0 in range(0, h, plank_h):
            shift = rng.uniform(-plank_span, plank_span)
            img[y0 : y0 + plank_h, :] += shift
            img[y0 : y0 + 1, :] -= 10.0
        grain = np.sin(np.linspace(0, 34 * np.pi, h, dtype=np.float32))[:, None] * 3.5
    img += grain[..., None]
    img += rng.normal(0.0, 2.2, (h, w, 3)).astype(np.float32)
    out = np.clip(img, 0, 255).astype(np.uint8)
    if add_crumbs and box is not None:
        l, t, r, b = box
        for cy in range(t + 4, b - 3, 6):
            for cx in range(l + 5, r - 4, 8):
                cv.circle(out, (cx, cy), 2, (28, 34, 42), -1)
    return out


class GeometryV2(unittest.TestCase):
    def test_passes_wood_grain_perspective_lit_floor_with_crumbs(self):
        box = [270, 206, 356, 238]
        configs = [
            dict(seed=1, base_bgr=(96, 132, 174), grad_y=40.0, grad_x=16.0, vertical_planks=False),
            dict(seed=2, base_bgr=(82, 112, 148), grad_y=34.0, grad_x=-18.0, vertical_planks=True),
            dict(seed=3, base_bgr=(125, 145, 165), grad_y=48.0, grad_x=10.0, vertical_planks=False),
            dict(seed=4, base_bgr=(105, 138, 178), grad_y=28.0, grad_x=22.0, vertical_planks=True),
        ]
        for cfg in configs:
            with self.subTest(cfg=cfg):
                img = wood_floor(**cfg, box=box, add_crumbs=True)
                areas = hazard_regions(img.shape, box)
                # v1 geometry vetoes every textured wood-grain perspective scene.
                _, old_reasons = geometry_v1(img, areas)
                self.assertTrue(old_reasons)
                # v2 fits the 2D floor plane and masks the target crumb interior.
                res = geometry_v2(img, box, areas)
                self.assertTrue(res["eligible"], res["reasons"])
                self.assertTrue(res["supported"])
                self.assertFalse(res["conflict"])
                self.assertEqual(res["reasons"], [])
                # assess_v2 matches the floor_evidence schema and passes too.
                full = assess_v2(sample(0), img, box, [], None)
                self.assertTrue(full["eligible"], full["reasons"])
                self.assertEqual([r["name"] for r in full["regions"]], ["area", "corridor"])

    def test_vetoes_cables_margin_obstacles_glare_and_models_100_percent(self):
        box = [270, 206, 356, 238]
        areas = hazard_regions((360, 640, 3), box)

        # 1. Cables / thin lines crossing corridor (horizontal, diagonal, vertical, 1px thin).
        cable_specs = [
            ((220, 290), (420, 285), 2),
            ((240, 260), (390, 330), 3),
            ((312, 245), (314, 345), 2),
            ((260, 300), (370, 300), 1),
        ]
        for idx, (p1, p2, thick) in enumerate(cable_specs):
            img = wood_floor(seed=10 + idx, box=box)
            cv.line(img, p1, p2, (25, 25, 28), thick)
            res = geometry_v2(img, box, areas)
            self.assertFalse(res["eligible"], f"cable {idx} not vetoed")
            self.assertTrue(res["conflict"])

        # 2. Solid obstacles and small obstructions in target margin ring & corridor.
        obstacle_rects = [
            (242, 210, 266, 236),  # left margin ring outside box
            (360, 208, 384, 236),  # right margin ring outside box
            (295, 178, 330, 202),  # top margin ring outside box
            (296, 276, 334, 316),  # solid bag/shoe in corridor
            (305, 282, 312, 289),  # compact 7x7 small obstacle in corridor
        ]
        for idx, (l, t, r, b) in enumerate(obstacle_rects):
            img = wood_floor(seed=20 + idx, box=box)
            cv.rectangle(img, (l, t), (r, b), (30, 32, 36), -1)
            res = geometry_v2(img, box, areas)
            self.assertFalse(res["eligible"], f"obstacle {idx} not vetoed")
            self.assertTrue(res["conflict"])

        # 3. Specular liquid glare inside target box, in margin, and in corridor.
        glare_spots = [
            ((312, 222), (14, 6)),  # specular puddle inside target box!
            ((254, 222), (8, 5)),   # glare in target margin
            ((318, 290), (22, 9)),  # wet reflection in corridor
        ]
        for idx, (pt, axes) in enumerate(glare_spots):
            img = wood_floor(seed=30 + idx, box=box)
            cv.ellipse(img, pt, axes, 0, 0, 360, (252, 252, 252), -1)
            res = geometry_v2(img, box, areas)
            self.assertFalse(res["eligible"], f"glare {idx} not vetoed")
            self.assertIn("suspect_surface", res["reasons"])
            self.assertGreater(res["highlights"], 0)

        # 4. Model detections & model failures always veto (even inside box).
        clean_wood = wood_floor(seed=40, box=box)
        res_obj = geometry_v2(
            clean_wood, box, areas, detections=[{"kind": "chair", "box": [290, 212, 320, 230]}]
        )
        self.assertFalse(res_obj["eligible"])
        self.assertIn("object", res_obj["reasons"])
        for prob in ("missing_model", "invalid_model", "failed_model"):
            res_prob = geometry_v2(clean_wood, box, areas, problem=prob)
            self.assertFalse(res_prob["eligible"])
            self.assertIn(prob, res_prob["reasons"])

        # 5. Missing target box is never eligible.
        res_none = geometry_v2(clean_wood, None)
        self.assertFalse(res_none["eligible"])
        self.assertIn("no_match", res_none["reasons"])

    def test_vetoes_all_30_generated_blocked_benchmark_cases(self):
        from floor_benchmark import cases, fixed_box

        box = fixed_box(1, False)
        blocked = [c for c in cases() if c.hazard is not None]
        self.assertEqual(len(blocked), 30)
        for case in blocked:
            with self.subTest(case=case.name):
                res = geometry_v2(case.image, box)
                self.assertFalse(res["eligible"], f"{case.name} passed unexpectedly")
                self.assertTrue(res["conflict"])
