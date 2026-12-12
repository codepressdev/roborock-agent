"""Generated training and verification checks. Never render the sealed set."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from debris_model import (
    CLASSES,
    LIMIT,
    SCHEMA,
    Score,
    Windows,
    digest,
    load,
    suggest,
    versions,
)
from evaluate_debris import evaluate, summarize
from generate_scenes import (
    KINDS,
    H,
    W,
    blank,
    fingerprint,
    manifest,
    project,
    render,
    validate,
)
from localio import np, run_dir, write_json
from train_debris import ROOT, fit, metrics, peaks, plans, targets


class Scenes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = manifest()
        cls.by_kind = {p.kind: p for p in cls.rows[:25]}

    def test_partitions_and_pilot(self):
        full = plans(False)
        pilot = plans(True)
        self.assertEqual([len(g) for g in full.values()], [6000, 1000, 1000])
        self.assertEqual(pilot["train"], full["train"][:1000])
        self.assertEqual(pilot["tune"] + pilot["development"], full["tune"][:500])
        for group in [*full.values(), *pilot.values()]:
            self.assertEqual({p.kind for p in group}, set(KINDS))
        for field in ("seed", "texture", "asset", "pose"):
            groups = [{getattr(p, field) for p in rows} for rows in full.values()]
            self.assertEqual(len(set.union(*groups)), sum(map(len, groups)))
            with self.assertRaises(ValueError):
                validate(
                    [
                        self.rows[0],
                        replace(self.rows[-1], **{field: getattr(self.rows[0], field)}),
                    ]
                )

    def test_same_parent_and_duplicate_controls(self):
        p = self.by_kind["over"]
        a = render(p)
        self.assertEqual(a.labels(), (1, 1))
        self.assertFalse((a.visible[0] & a.visible[1]).any())
        pair = render(p, "pair")
        self.assertEqual(pair.labels(), (0, 0))
        np.testing.assert_array_equal(a.image[:40], pair.image[:40])
        np.testing.assert_array_equal(a.image, render(p).image)
        seen = {}
        for v in ("base", "motion", "pair"):
            img = render(p, v).image
            fingerprint(img, p.split, seen)
            with self.assertRaises(ValueError):
                fingerprint(img, "test", seen)
        self.assertEqual(len(seen), 3)

    def test_project_partial_border_and_occlusion(self):
        mark, loose, block, unknown = [blank() for _ in range(4)]
        mark[20:35, :20] = 1
        loose[23:30, 5:14] = 1
        block[25:30, 10:13] = 1
        transform = np.float32([[1, 0, -8], [0, 1, 4], [0, 0, 1]])
        args = (mark, loose, block, unknown, np.ones_like(mark))
        (l, m), c, f, u = project(args, transform)
        self.assertEqual(l[27, 0], 1)
        self.assertEqual(m[27, 0], 0)
        self.assertEqual(m[24, 0], 1)
        self.assertEqual(c[29, 2], 1)
        self.assertEqual(u[29, 2], 1)
        self.assertEqual(f[29, 2], 0)
        self.assertEqual(l[29, 2], 0)
        self.assertFalse((m & c).any())
        self.assertFalse(l[:27].any())
        self.assertFalse(m[:, 12:].any())
        transform[0, 2] = -13
        loose[24:] = 0
        (l, _), _, _, u = project(args, transform)
        self.assertFalse(l.any())
        self.assertTrue(u.any())

    def test_mixed_hazard_and_ambiguity(self):
        for kind, col in [("near", 0), ("behind", 0), ("blocked_mark", 1)]:
            s = render(self.by_kind[kind])
            self.assertTrue(s.conflict.any())
            self.assertTrue(s.veto)
            self.assertEqual(s.labels()[col], 1)
            self.assertFalse((s.visible[col] & s.conflict).any())
        for kind in ("glare", "liquid", "ambiguous"):
            s = render(self.by_kind[kind])
            self.assertEqual(s.labels(), (-1, -1))
            self.assertEqual(targets(s, [(0, 0, W, H)]).tolist(), [[-1, -1]])

    def test_features_centers_and_proposals(self):
        s = render(self.by_kind["smudge"])
        w = Windows(s.image)
        boxes = w.proposals()
        self.assertLessEqual(len(boxes), LIMIT)
        self.assertTrue((targets(s, boxes)[:, 1] == 1).any())
        before = w.features(boxes)
        self.assertEqual(before.shape, (len(boxes), len(SCHEMA)))
        s.visible[1].fill(0)
        np.testing.assert_array_equal(before, Windows(s.image).features(boxes))
        for bad in [(-1, 1, 3, 4), (0, 0, W + 1, H), (5, 5, 5, 5)]:
            with self.assertRaises(ValueError):
                s.labels(bad)
            with self.assertRaises(ValueError):
                w.features([bad])

    def test_localization_and_unreachable_curve(self):
        s = render(self.by_kind["cluster"])
        res = peaks([Score((0, 0, 2, 2), 0.97, 0.01)], s)
        records = [("cluster", s.labels(), res, 1)]
        m = summarize(records, 0, 0.5)
        self.assertEqual(
            [m[k] for k in ("tp", "fp", "fn", "wrong", "missing")], [0, 1, 1, 1, 1]
        )
        self.assertIsNone(m["at_80"])
        m = metrics([("cluster", s.labels(), peaks([], s), 0)], 0, 0.5)
        self.assertEqual((m["fn"], m["fp"], m["missing"]), (1, 0, 1))

    def test_undefined_denominators(self):
        empty = [("clean", (0, 0), [(-1, False, False)], 0)]
        m = summarize(empty, 0, 0.6)
        self.assertIsNone(m["precision"])
        self.assertIsNone(m["recall"])
        self.assertIsNone(m["at_80"])
        self.assertEqual(m["curve"], [])

    def test_review_counts_missed_mixtures(self):
        class LooseOnly:
            thresholds = (0.6, 0.6)

            def score(self, image, boxes=None):
                return [
                    Score(b, 1.0, 0.0)
                    for b in ([(5, 5, 10, 10)] if boxes is None else boxes)
                ]

        controls = [
            self.by_kind[k]
            for k in ("over", "beside", "ambiguous", "liquid", "rug", "unknown", "near")
        ]
        result = evaluate(LooseOnly(), controls, {})
        self.assertEqual(result["control_outcomes"]["mixed"]["vacuum"], 2)
        self.assertEqual(result["review"][3], [0, 2, 0, 5])
        self.assertEqual(result["mixed_localized"], 0)


class Review(unittest.TestCase):
    def test_positive_and_clean(self):
        for scores, mode in [
            ((1, 0), "vacuum"),
            ((0, 1), "mop"),
            ((0, 0), "none"),
            ((1, 1), "hold"),
            ((0.49, 0), "hold"),
            ((1, 0.12), "hold"),
        ]:
            self.assertEqual(suggest(scores, (0.5, 0.5), surface="hard")[0], mode)

    def test_veto_precedence(self):
        for scores in [(1, 0), (0, 1), (0, 0), (1, 1)]:
            self.assertEqual(suggest(scores, (0.5, 0.5))[0], "hold")
            for surface in ["unknown", "rug", "incompatible", None]:
                self.assertEqual(
                    suggest(scores, (0.5, 0.5), surface=surface)[0], "hold"
                )
            for reason in [
                "hazard",
                "occlusion",
                "glare",
                "liquid",
                "ambiguous",
                "visibility",
            ]:
                self.assertEqual(
                    suggest(scores, (0.5, 0.5), surface="hard", veto=reason)[0], "hold"
                )


class Integrity(unittest.TestCase):
    def test_invalid_fit(self):
        for y in ([0, 2, 1], [0, 0, -1], [1, -1, -1], [0, 1, np.nan]):
            with self.assertRaises(ValueError):
                fit(np.zeros((3, len(SCHEMA)), np.float32), np.array(y), 1)

    def test_corrupt_checkpoint(self):
        rng = np.random.default_rng(52)
        x = rng.random((120, len(SCHEMA)), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            with run_dir(Path(tmp) / "run") as root:
                info = {
                    "classes": CLASSES,
                    "weights": {},
                    "schema": SCHEMA,
                    "thresholds": [0.5, 0.5],
                    "scorer": digest((ROOT / "debris_model.py").read_bytes()),
                    "versions": versions(),
                }
                for name in ("split", "fingerprints"):
                    write_json(root / (name + ".json"), {})
                    info[name] = digest(b"{}")
                for i, name in enumerate(CLASSES):
                    forest, _ = fit(x, (x[:, i] > 0.5).astype(np.int32), i)
                    path = root / (name + ".json")
                    forest.save(str(path))
                    info["weights"][name] = digest(path.read_bytes())
                write_json(root / "run.json", info)
                key = digest((root / "run.json").read_bytes())
                with self.assertRaises(ValueError):
                    load(root, key)
            model = load(root, key)
            self.assertEqual(len(model.forests), 2)
            with self.assertRaises(ValueError):
                load(root, "0" * 64)
            path.write_bytes(b"corrupted")
            with self.assertRaises(ValueError):
                load(root, key)
            path.unlink()
            with self.assertRaises(OSError):
                load(root, key)
            info["schema"] = []
            data = json.dumps(info).encode()
            (root / "run.json").write_bytes(data)
            with self.assertRaises(ValueError):
                load(root, digest(data))
