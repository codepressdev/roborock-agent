"""Fictional in-memory drawings only. No private pack or existing run needed."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import train_family
from debris_model import digest
from family_pack import check_records, directory, inspect_pack, save_manifest
from generate_family import (
    PHASES,
    H,
    Renderer,
    W,
    blank,
    build,
    project,
    recipes,
    stream,
)
from localio import cv, np, run_dir
from train_family import targets


def synthetic(root):
    rows = []
    for s, split in enumerate(("train", "tune", "test")):
        for j, kind in enumerate(("clean", "mixed", "hazard", "unknown", "reject")):
            name = split + str(j)
            rng = np.random.default_rng(s * 10 + j)
            image = rng.integers(
                55 + s * 55 + j * 7, 70 + s * 55 + j * 7, (H, W, 3), np.uint8
            )
            row = dict(
                id=name,
                sheet=split,
                split=split,
                floor=split,
                subject=split,
                prompt_family=split,
                prompt="fictional " + split,
                kind=kind,
                reviewed_full=True,
                reviewed_model=True,
                surface="supported",
            )
            if kind == "mixed":
                row.update(loose=[[70, 84, 80, 92]], mark=[[143, 87, 171, 107]])
                image[84:92, 70:80] = 15
                image[87:107, 143:171] -= 27
            if kind == "reject":
                row["reason"] = "misaligned"
            data = cv.imencode(".png", image)[1].tobytes()
            (root / (name + ".png")).write_bytes(data)
            rows.append(dict(row, sha256=digest(data)))
    return dict(version=1, originals=rows)


class Family(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.doc = synthetic(self.root)
        self.rows = self.doc["originals"]
        self.pin = save_manifest(self.root / "pack.json", self.doc)

    def test_split(self):
        original = self.rows[6]
        for k in ("floor", "subject", "sheet", "prompt_family", "prompt", "id"):
            with self.subTest(k=k), self.assertRaises(ValueError):
                check_records(self.rows[:6] + [{**original, k: self.rows[1][k]}])
        for change in (
            dict(reviewed_full=False),
            dict(reviewed_model=False),
            dict(parents=["train1"]),
            dict(kind="clean"),
            dict(
                preview=True,
                split="test",
                sheet="test",
                floor="test",
                subject="test",
                prompt_family="test",
                prompt="test",
            ),
        ):
            with self.assertRaises(ValueError):
                check_records(self.rows[:6] + [{**original, **change}])
        with self.assertRaises(ValueError):
            Renderer(self.root, self.rows).render(
                dict(
                    source="train0",
                    donor="test1",
                    split="train",
                    group="augmented",
                    seed=1,
                )
            )

    def test_default_schedule(self):
        rows, summary = inspect_pack(self.root, self.pin)
        renderer = Renderer(self.root, rows)
        for split, n in [("train", 40), ("tune", 5), ("test", 5)]:
            self.assertEqual(summary[split]["accepted"], 4)
            self.assertEqual(summary[split]["rejected"], 1)
            self.assertEqual(summary[split]["families"]["sheet"], 1)
            amount = 2000 if split == "train" else 0
            schedule = list(recipes(rows, split, renderer, amount, n))
            aug = [p for p in schedule if p["group"] == "augmented"]
            self.assertEqual(len(aug), amount)
            for p in aug:
                self.assertEqual(set(p), {"split", "source", "group", "seed"})
            diagnostic = [p for p in schedule if p["group"] == "diagnostic"]
            self.assertEqual(len(diagnostic), 9 * n)
            for j in range(n):
                track = [p for p in diagnostic if p.get("track") == j]
                self.assertEqual(
                    tuple(p["phase"] for p in track if not p["twin"]), PHASES
                )
                self.assertEqual(len({(p["source"], p["donor"]) for p in track}), 1)

    def test_training_rejects_composite_metadata(self):
        info = {"rows": self.rows}
        for group in ("native", "augmented"):
            for field, value in (("track", 0), ("donor", "train1"), ("twin", False)):
                recipe = dict(
                    split="train", group=group, source="train0", checksum="unused"
                )
                if group == "augmented":
                    recipe["seed"] = 1
                recipe[field] = value
                batches = (
                    [[(recipe, None)]] if group == "native" else [[], [(recipe, None)]]
                )
                with (
                    self.subTest(group=group, field=field),
                    patch.object(train_family, "stream", side_effect=batches),
                    self.assertRaisesRegex(ValueError, "single-source"),
                ):
                    train_family.samples(None, None, info)

    def test_sheet_and_edit_counts(self):
        self.rows[2]["parents"] = ["train0", "train1"]
        self.rows[2]["sheet"] = "edit"
        (self.root / "pack.json").unlink()
        pin = save_manifest(self.root / "pack.json", self.doc)
        rows, summary = inspect_pack(self.root, pin)
        self.assertEqual(summary["train"]["accepted"], 3)
        self.assertEqual(summary["train"]["edits"], 1)
        self.assertEqual(summary["train"]["families"]["sheet"], 1)
        schedule = recipes(rows, "train", Renderer(self.root, rows), 20, 0)
        self.assertNotIn(
            "train2", [p["source"] for p in schedule if p["group"] == "augmented"]
        )
        data = cv.imencode(".png", np.zeros((H + 1, W, 3), np.uint8))[1].tobytes()
        (self.root / "train0.png").write_bytes(data)
        self.rows[0]["sha256"] = digest(data)
        (self.root / "pack.json").unlink()
        pin = save_manifest(self.root / "pack.json", self.doc)
        with self.assertRaisesRegex(ValueError, "misaligned"):
            inspect_pack(self.root, pin)

    def test_duplicates(self):
        data = (self.root / "train0.png").read_bytes()
        for variant in (
            data,
            cv.imencode(".png", cv.imdecode(np.frombuffer(data, np.uint8), 1) + 1)[
                1
            ].tobytes(),
        ):
            (self.root / "tune0.png").write_bytes(variant)
            self.rows[5]["sha256"] = digest(variant)
            (self.root / "pack.json").unlink()
            key = save_manifest(self.root / "pack.json", self.doc)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                inspect_pack(self.root, key)

    def test_project(self):
        loose, mark, ul, um, block = [blank() for _ in range(5)]
        loose[32:44, :24] = 1
        mark[20:44, :40] = 1
        block[:, 6:10] = 1
        um[22:26, 21:25] = 1
        view = project(
            np.zeros((H, W, 3), np.uint8),
            (loose, mark, ul, um),
            np.float32([[1, 0, -8], [0, 1, 0], [0, 0, 1]]),
            "supported",
            False,
            block,
        )
        self.assertEqual(view.labels(), (1, 1))
        self.assertEqual(view.decision(), "hold")
        self.assertEqual(
            targets(view, [(0, 34, 1, 35), (7, 34, 8, 35), (14, 23, 15, 24)]).tolist(),
            [[1, 0], [-1, -1], [0, -1]],
        )
        self.assertEqual(view.visible[0].sum(), 12 * 12)

    def test_pairs(self):
        plan = self.root / "plan"
        with run_dir(plan) as out:
            key = build(self.root, self.pin, out, 20, 2)
        items = list(stream(plan, key, "train", "augmented"))
        self.assertEqual(len(items), 20)
        native = [v for _, v in stream(plan, key, "train", "native")]
        self.assertEqual(
            [v.decision() for v in native], ["none", "hold", "hold", "hold"]
        )
        self.assertEqual(native[-1].labels(), (-1, -1))
        self.assertEqual(len(list(stream(plan, key, "test", "diagnostic"))), 45)
        diagnostic = list(stream(plan, key, "train", "diagnostic"))
        self.assertEqual(len(diagnostic), 18)
        for p, v in diagnostic:
            if p["twin"] or p["phase"] == "loss":
                self.assertFalse(any(m.any() for m in v.visible))
            else:
                self.assertTrue(v.visible[p["class"]].any())
        with self.assertRaises(FileExistsError), run_dir(plan):
            pass
        (plan / "INCOMPLETE").touch()
        with self.assertRaises(ValueError):
            list(stream(plan, key, "train", "native"))

    def test_nested_fits(self):
        plan = self.root / "plan"
        with run_dir(plan) as out:
            key = build(self.root, self.pin, out, 60, 2)
        # Any attempted test decode would now fail.
        (self.root / "test1.png").unlink()
        sizes = (30, 60)
        run = self.root / "fit"
        with patch.object(train_family, "SIZES", sizes):
            with run_dir(run) as out:
                pin = train_family.train(plan, key, out, sizes)
            info = json.loads((run / "run.json").read_bytes())
            for size in sizes:
                model = train_family.load(run, pin, size)
                self.assertEqual(len(model.forests), 2)
                for log in info["runs"][str(size)]["fits"].values():
                    self.assertGreater(log["retained_by_group"]["native_1"], 0)
                    self.assertGreater(log["retained_by_group"]["augmented_1"], 0)
            with self.assertRaises(ValueError):
                train_family.load(run, "0" * 64, 30)
            (run / "30-mark.json").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                train_family.load(run, pin, 30)
            (run / "COMPLETE").unlink()
            with self.assertRaises(ValueError):
                train_family.load(run, pin, 60)

    def test_alias_and_corruption(self):
        alias = self.root / "alias"
        alias.symlink_to(self.root)
        with self.assertRaises(ValueError):
            directory(alias)
        os.link(self.root / "train0.png", self.root / "copy")
        with self.assertRaises(ValueError):
            inspect_pack(self.root, self.pin)
        (self.root / "copy").unlink()
        (self.root / "train0.png").write_bytes(b"broken")
        with self.assertRaises(ValueError):
            inspect_pack(self.root, self.pin)


if __name__ == "__main__":
    unittest.main()
