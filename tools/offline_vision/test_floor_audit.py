"""End-to-end parity with generated events. The gap contains invalid JPEGs."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import floor_audit
import hazards
import review_labels
import review_packet as packet
import score
from fixtures import jpeg, scene
from floor_evidence import assess
from floor_metrics import Metrics
from localio import decode
from test_review import generated


def history(root):
    # Supply the detailed control evidence omitted by the sparse proxy fixture.
    bindings, paths = generated(root)
    with paths["movie"].open("rb") as movie:
        img = decode(
            movie.read(int(paths["index"].read_text().splitlines()[0].split()[2]))
        )
    for window in packet.WINDOWS:
        settings = paths[window + ".settings"]
        settings.write_text(
            json.dumps(dict(packet.read(settings), model_sha256=hazards.SHA))
        )
        path = paths[window + ".events"]
        events = list(packet.events(path))
        for event in events[:-1]:
            d = event["photo"]
            if d["hazards"]:
                d["hazards"] = hazards.review(img, d["target"], [], None)
                d["review"] = d["hazards"]["reasons"]
        path.write_text("".join(json.dumps(e) + "\n" for e in events))
        report = score.score(path.parent, paths["labels"], paths["history"])
        paths[window + ".report"].write_text(json.dumps(report))
    bindings.write_text(
        json.dumps({k: [str(p), packet.digest(p)] for k, p in paths.items()})
    )
    packet.audit(bindings, root / "audit")
    return bindings


class FloorAudit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_window_counts_and_join(self):
        root = self.root
        inputs = history(root)
        audit = root / "audit"
        blind = root / "blind"
        packet.packet(inputs, audit, "prefix", blind)
        table = blind / "review.csv"
        with table.open() as f:
            rows = list(csv.DictReader(f))
        for row in rows.copy():
            i = int(row["tick_ns"]) // packet.STEP
            if i in (100, 101, 102):
                row.update(
                    target="present",
                    box="40 20 50 25",
                    dry="yes",
                    possible_liquid="no",
                    area_conflict="no",
                    corridor_conflict="no",
                    hazards="absent",
                )
                rows.append(
                    dict(
                        {k: row[k] for k in packet.BINDING},
                        object="1",
                        kind="floor",
                        box="0 0 128 96" if i != 102 else "0 0 128 95",
                    )
                )
        with table.open("w") as f:
            writer = csv.DictWriter(f, packet.FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        review_labels.validate(blind, audit, root / "labels-run")
        total = 0
        for window, n in (("prefix", 500), ("return", 378)):
            out = root / ("details-" + window)
            args = [
                sys.executable,
                "-B",
                "floor_audit.py",
                "--inputs",
                inputs,
                "--audit",
                audit,
                "--window",
                window,
                "--out",
                out,
            ]
            if window == "prefix":
                args.extend(["--labels", root / "labels-run"])
            p = subprocess.run(
                args, check=False, capture_output=True, cwd=Path(__file__).parent
            )
            self.assertEqual(p.returncode, 0, p.stdout)
            counts = json.loads(p.stdout)
            self.assertTrue(all(type(v) is int for v in counts.values()))
            self.assertEqual(counts["parity"], n)
            self.assertEqual(counts["geometry_vetoes"], n)
            self.assertEqual(counts["substitutions"], 5)
            self.assertEqual(counts["boundary"], int(window == "return"))
            total += n
            scores = packet.read(out / "scores.json")
            for group in scores.values():
                false = group["proposals"]["raw"]["false_holds"]
                if window == "prefix":
                    self.assertEqual(false, {"count": 1, "opportunities": 1, "rate": 1})
                    self.assertEqual(
                        group["regions"]["corridor"]["clear"]["regions"], 2
                    )
                else:
                    self.assertIsNone(false["rate"])
            fallback = scores["actual"]["regions"]["fallback"]["unknown"]
            self.assertGreater(fallback["regions"], 0)
            self.assertTrue(fallback["combinations"])
            self.assertNotEqual(
                subprocess.run(
                    args, check=False, capture_output=True, cwd=Path(__file__).parent
                ).returncode,
                0,
            )
        self.assertEqual(total, 878)

    def test_drift_aborts_before_labels(self):
        inputs = history(self.root)
        with (
            patch.object(hazards, "review", return_value={}),
            patch.object(review_labels, "read_labels", side_effect=AssertionError),
            self.assertRaises(ValueError),
        ):
            floor_audit.audit(
                inputs, self.root / "audit", "return", self.root / "bad", "none"
            )
        self.assertTrue((self.root / "bad/INCOMPLETE").exists())

    def test_diagnostic_parity(self):
        sample = {"height": 360, "width": 640}
        target = [271, 210, 359, 234]
        for kind in ("floor", "dry", "wet", "boundary", "solid", "occluded"):
            img = decode(jpeg(scene(kind)))
            for box in (target, None):
                model = [{"kind": "person", "box": [270, 180, 290, 200]}]
                expected = hazards.review(img, box, model, None)
                result = assess(sample, img, box, model, None, expected)
                self.assertEqual(
                    set(result["reasons"]) - {"no_match"}, set(expected["reasons"])
                )
                self.assertEqual(
                    result["regions"][0]["name"], "area" if box else "fallback"
                )
                self.assertEqual("no_match" in result["reasons"], box is None)
        self.assertTrue(result["conflict"])

    def test_support_is_not_a_hazard_detection(self):
        sample = {"height": 360, "width": 640}
        img = scene("floor")
        img[:] = 160
        result = assess(sample, img, None, [], "failed_model")
        label = {
            "sample": sample,
            "regions": [{"kind": "shoe", "box": [300, 220, 310, 240]}],
        }
        metrics = Metrics()
        self.assertEqual(metrics.sample(result, label), "blocked")
        report = metrics.report()
        row = report["regions"]["fallback"]["blocked"]
        self.assertEqual(row["missed_conflicts"]["rate"], 1)
        self.assertEqual(row["unsupported"], 1)
        self.assertEqual(row["cleared_if_removed"]["failed_model"], 0)
        self.assertIsNone(report["objects"]["shoe"]["identity"]["rate"])
        self.assertIsNone(report["objects"]["shoe"]["model_box"]["rate"])
        self.assertEqual(report["objects"]["shoe"]["combined_box"]["rate"], 0)
