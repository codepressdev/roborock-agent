"""CPU-only regressions using generated inputs and a stubbed detector."""

import io
import json
import os
import tempfile
import unittest
from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import replay
from fixtures import generate, jpeg, scene
from hazards import Detector, boxes, letterbox, review
from localio import MB, STEP, Frame, decode, index, np, regular, run_dir, samples
from score import Label, Obstacles, Targets, score
from simulate import SUCCESS, simulate
from target import Track, candidates, reference


class Files(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "source"
        generate(self.src)
        self.args = Namespace(
            start=0,
            end=None,
            photo=self.src / "reference.jpg",
            movie=self.src / "movie.mjpg",
            index=self.src / "index.tsv",
            out=self.root / "run",
            labels=None,
            model=None,
            crop=None,
        )

    def test_paths(self):
        link = self.root / "alias"
        link.symlink_to(self.args.movie)
        fifo = self.root / "fifo"
        os.mkfifo(fifo)
        for name in (
            "0",
            "rtsp://localhost:99",
            "https://example.org/file",
            "/dev/video0",
            "//host/share",
            "file:///path",
            link,
            fifo,
            self.root,
        ):
            with (
                self.subTest(name=name),
                self.assertRaises((OSError, ValueError)),
                regular(name, MB),
            ):
                self.fail()
        original = self.args.movie.read_bytes()
        hard = self.root / "hard"
        os.link(self.args.movie, hard)
        for name in (self.args.movie, link, hard, self.src, self.src / ".." / "source"):
            with self.assertRaises(FileExistsError), run_dir(name):
                self.fail()
        self.assertEqual(original, self.args.movie.read_bytes())
        (self.root / ".git").touch()
        with self.assertRaises(ValueError), run_dir(self.args.out):
            self.fail()

    def test_broken(self):
        self.args.index.write_bytes(b"")
        with self.assertRaises(ValueError):
            replay.run(self.args)
        root = self.args.out
        self.assertTrue((root / "INCOMPLETE").is_file())
        self.assertFalse((root / "COMPLETE").exists())
        self.assertEqual(
            json.loads((root / "events.jsonl").read_text())["review"],
            ["invalid_or_incomplete"],
        )
        with self.assertRaises(FileExistsError):
            replay.run(self.args)

    def test_keyboard_interrupt(self):
        with (
            patch.object(replay.Detector, "infer", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            replay.run(self.args)
        self.assertTrue((self.args.out / "INCOMPLETE").exists())

    def test_score_and_terminal(self):
        labels = self.root / "labels.csv"
        labels.write_text(
            "frame_1based,seconds,role,x_min,y_min,x_max,y_max\n3,1,check,260,200,370,245\n"
        )
        self.args.labels = labels
        with patch.object(replay.Detector, "infer", return_value=([], None)):
            replay.run(self.args)
        rows = list(
            map(json.loads, (self.args.out / "events.jsonl").read_text().splitlines())
        )
        self.assertEqual(self.args.out.stat().st_mode & 0o777, 0o700)
        self.assertTrue(rows[2]["photo"]["footprint"])
        self.assertEqual(rows[-1]["end"], "interruption")
        self.assertEqual(rows[-1]["later_states"], "unknown")
        self.assertIsNone(rows[-1]["footprint"])
        self.assertTrue(all(not r["motion_authorized"] for r in rows))
        hist = self.root / "prior.csv"
        hist.write_text(
            "decision_s,frame_1based,received_s,peak_x,peak_y,consecutive_hits\n"
            + "".join(
                f"{i / 2},{i + 1},{i / 2},312,220,{min(i, 3)}\n"
                for i in range(len(rows) - 1)
            )
        )
        report = score(self.args.out, labels, hist, 2)
        self.assertEqual(report["targets"]["photo"]["alert"], "early")
        self.assertEqual(report["targets"]["baseline"]["lead_s"], 1)
        self.assertEqual(report["obstacles"]["unknown_conflict"], 11)
        self.assertEqual(report["obstacles"]["authorized"], 0)
        hist.write_text(hist.read_text().replace("0.0,1,", "0.0,2,"))
        with self.assertRaises(ValueError):
            score(self.args.out, labels, hist)

    def test_missing_and_wrong_model(self):
        self.assertEqual(Detector(self.args.photo).problem, "invalid_model")
        replay.run(self.args)
        events = list(
            map(json.loads, (self.args.out / "events.jsonl").read_text().splitlines())
        )
        self.assertTrue(events[2]["photo"]["pause"])
        for event in events[:-1]:
            self.assertIn("missing_model", event["photo"]["review"])
            self.assertIsNone(event["photo"]["footprint"])

    def test_class_misses(self):
        labels = self.root / "objects.csv"
        labels.write_text(
            "frame_1based,kind,x_min,y_min,x_max,y_max,conflict\n1,person,250,240,360,310,yes\n1,shoe,50,40,90,60,no\n"
        )
        obs = Obstacles(labels)
        d = replay.hold("object")
        d["hazards"] = review(
            scene(), None, [{"kind": "person", "box": [252, 240, 380, 333]}], None
        )
        obs.add({"frame": 1, "photo": d, "ablated": d, "motion_authorized": False})
        self.assertEqual(obs.classes["person"]["model_misses"], 0)
        self.assertEqual(obs.classes["shoe"]["combined_misses"], 1)
        self.assertEqual(obs.counts["known_conflicts"], 1)
        self.assertEqual(obs.counts["unsafe_outlines"], 0)


class Stream(unittest.TestCase):
    def test_corrupt(self):
        for line in (
            b"",
            b"-1\t0\t5",
            b"1\t1\t5",
            b"1\t0\t6",
            b"1\t0\t4",
            b"1 0 5",
            b"1\t0\t5\n1\t5\t5",
            b"2\t0\t5\n1\t5\t5",
            b"1\t0\t5\n2\t3\t5",
        ):
            with self.subTest(line=line), self.assertRaises(ValueError):
                list(index(io.BytesIO(line), 10 if b"\n" in line else 5))
        for data in (b"", jpeg(scene())[:-1], b"\xff\xd8xxx\xff\xd9"):
            with self.assertRaises(ValueError):
                decode(data)

    def test_causality(self):
        frames = [
            Frame(i + 1, t, 0, 5)
            for i, t in enumerate([0, STEP - 1, STEP, STEP + 1, 2 * STEP])
        ]
        seq = list(samples(frames, {3}))
        self.assertEqual([(a.id, b.id) for _, a, b, _ in seq], [(1, 1), (3, 2), (5, 5)])
        self.assertTrue(all(b.ns <= t for t, _, b, _ in seq))

    def series(self, times):
        img = jpeg(scene())
        f = io.BytesIO(img * len(times))
        frames = [Frame(i + 1, t, i * len(img), len(img)) for i, t in enumerate(times)]
        return list(
            replay.replay(f, frames, reference(scene()), Detector(None), 0, None, set())
        )

    def test_gap_expiry_and_freeze(self):
        events = self.series([0, STEP, 3 * STEP])
        self.assertEqual(
            [e["invalid"] for e in events], [None, "frozen", "stale", "gap"]
        )
        with patch.object(replay, "CLOCK", side_effect=[1, STEP]):
            expired = self.series([0])[0]
        self.assertEqual(expired["invalid"], "expired")
        for e in events[1:] + [expired]:
            self.assertFalse(e["photo"]["pause"])
            self.assertIsNone(e["photo"]["footprint"])
            self.assertEqual(e["photo"]["track"], 0)

    def test_time_scoring(self):
        target = Targets()
        label = Label(1, 0, "check", (3, 4, 8, 12))
        target.add(1.1, True, True, (1, 1), label, label)
        self.assertEqual(target.result(1)["alert"], "none")
        target.add(1.2, True, True, (4, 5), label, label)
        self.assertEqual(target.result(1)["alert"], "late")
        bg = Label(2, STEP, "background", None)
        target.add(2, True, True, (4, 5), bg, bg)
        self.assertEqual(target.result(None)["false_events_per_minute"], 120)


class Vision(unittest.TestCase):
    def test_mapping_and_nms(self):
        for h, w in ((360, 640), (640, 360), (720, 1280)):
            img = np.full((h, w, 3), (1, 2, 3), np.uint8)
            blob, scales = letterbox(img)
            self.assertEqual(blob[0, :, 0, 0].tolist(), [3, 2, 1])
            self.assertEqual(blob[0, :, -1, -1].tolist(), [114] * 3)
            pred = np.zeros((1, 8400, 85), np.float32)
            for i in range(3):
                pred[0, i, :5] = [8 - i, 8, 0, 0, 0.9]
                pred[0, i, 5 + int(i == 2)] = 0.8
            out = boxes(pred, scales, img.shape)
            self.assertEqual(len(out), 2)
            self.assertEqual(
                out[0]["box"], [int(v / scales[0]) for v in (60, 60, 68, 68)]
            )
            with self.assertRaises(ValueError):
                boxes(pred[:, :20], scales, img.shape)

    def test_tracking(self):
        t = Track()
        for box, expected in [
            ([50, 100, 98, 116], 1),
            ([70, 108, 158, 132], 2),
            ([450, 109, 538, 133], 1),
            ([0, 110, 48, 126], 0),
            (None, 0),
        ]:
            self.assertEqual(t.update(box, (360, 640))[0], expected)

    def test_veto(self):
        ref = reference(scene(), [240, 180, 385, 270])
        for kind in (
            "dry",
            "cable",
            "wet",
            "boundary",
            "solid",
            "occluded",
            "ambiguous",
            "scattered",
            "floor",
            "bag",
            "failed",
        ):
            with self.subTest(kind=kind):
                track = Track()
                for i in (0, 1):
                    a = scene(kind, i)
                    detections = (
                        [{"kind": "handbag", "box": [283, 240, 315, 320]}]
                        if kind == "bag"
                        else []
                    )
                    problem = "failed_model" if kind == "failed" else None
                    d = replay.decision(
                        a, candidates(a), ref, track, detections, problem
                    )
                self.assertFalse(d["motion_authorized"])
                if kind in ("dry", "cable", "wet", "bag", "failed"):
                    self.assertTrue(d["pause"])
                if kind == "dry":
                    x, y, r, b = d["footprint"]
                    self.assertTrue(0 <= x < r <= 640 and 0 <= y < b <= 360)
                else:
                    self.assertIsNone(d["footprint"])


class Synthetic(unittest.TestCase):
    def test_trace(self):
        self.assertEqual(
            [r["state"] for r in simulate(SUCCESS)],
            [
                "approach",
                "pause",
                "confirm",
                "recheck",
                "small_clean",
                "verify",
                "dock",
            ],
        )
        for i, change in (
            (2, {"moving": True}),
            (2, {"stopped": False}),
            (3, {"clear": False}),
            (4, {"mode": "general"}),
            (4, {"requests": 2}),
            (5, {"verified": False}),
            (3, {"fresh": False}),
            (2, {"video": False}),
            (5, {"connected": False}),
            (1, {"second": 10}),
            (4, {"restarted": True}),
        ):
            seq = list(SUCCESS)
            seq[i] = replace(seq[i], **change)
            trace = simulate(seq)
            self.assertEqual(len(trace), i + 1)
            self.assertEqual(trace[-1]["state"], "hold")
            self.assertTrue(all(not e["motion_authorized"] for e in trace))
        self.assertEqual(simulate(SUCCESS[:2])[-1]["state"], "hold")
        self.assertEqual(simulate(SUCCESS[:5] + SUCCESS[4:])[-1]["state"], "hold")


if __name__ == "__main__":
    unittest.main()
