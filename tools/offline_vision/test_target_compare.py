"""Generated inputs only. Keep all drawings, bindings and logs in local scratch."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import debris_model
import review_labels
import review_packet as audit
import score
import target
import target_compare as compare
import target_metrics as metrics
import target_tracking as tracking
import test_review
from fixtures import jpeg, scene
from localio import NS, STEP, Frame, cv, np, run_dir, write_json
from replay import MAX_AGE


def generated(root, *, short=False):
    """Extend the old mock binding with an approved photo and frozen crop."""
    _, files = test_review.generated(root)
    files["photo"] = root / "photo.jpg"
    files["photo"].write_bytes(jpeg(scene()))
    # Build new settings and reports without modifying the original fixture.
    for window in audit.WINDOWS:
        with run_dir(root / ("saved-" + window)) as run:
            for role, name in audit.FILES.items():
                original = files[window + "." + role]
                replacement = run / name
                if role == "settings":
                    cfg = audit.read(original)
                    cfg.update(crop=[200, 150, 450, 290], max_age_ns=MAX_AGE)
                    write_json(replacement, cfg)
                else:
                    replacement.write_bytes(original.read_bytes())
                files[window + "." + role] = replacement
        with run_dir(root / ("scores-" + window)) as dest:
            report = dest / "report.json"
            write_json(report, score.score(run, files["labels"], files["history"]))
            files[window + ".report"] = report
    # Broken JPEGs in the buffer and boundary must never reach the decoder.
    original = files["index"]
    files.update(movie=root / "samples", index=root / "times")
    frames = [jpeg(scene(i=i)[155:251, 250:378]) for i in range(4)]
    with files["movie"].open("xb") as movie, files["index"].open("x") as index:
        for line in original.read_text().splitlines():
            stamp = int(line.split()[0])
            i = (stamp + STEP // 2) // STEP
            if 500 <= i <= 600:
                data = b"broken"
            elif short:
                data = frames[i % 4 if i < 6 or 601 <= i < 607 else 3]
            else:
                image = scene(i=i % 3)[155:251, 250:378].copy()
                image[:10, :10] = i % 100
                data = jpeg(image)
            print(stamp, movie.tell(), len(data), sep="\t", file=index)
            movie.write(data)
    binding = root / "inputs.json"
    write_json(binding, {key: [str(p), audit.digest(p)] for key, p in files.items()})
    return binding


def moving(scale, shift, angle):
    image = scene()
    rng = np.random.default_rng(8)
    for _ in range(1800):
        x, y = rng.integers((0, 0), (640, 360))
        if not (260 < x < 380 and 210 < y < 245):
            c = int(rng.integers(140, 200))
            cv.circle(image, (int(x), int(y)), 2, (c, c, c), -1)
    affine = cv.getRotationMatrix2D((320, 224), angle, scale)
    affine[0, 2] += shift
    return cv.warpAffine(image, affine, (640, 360), borderMode=cv.BORDER_REFLECT)


def raw(loose, mark):
    regions = [{"box": [10, 10, 30, 30], "loose": loose, "mark": mark}]
    return {
        "regions": regions,
        "thresholds": [0.7, 0.7],
        "peaks": {
            k: {
                "box": regions[0]["box"],
                "score": regions[0][k],
                "positive": regions[0][k] >= 0.7,
            }
            for k in debris_model.CLASSES
        },
    }


class Tracking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = tracking.Reference.build(scene(), None)

    def test_original_and_motion_scale_reentry(self):
        images = [
            moving(1, 0, 0),
            moving(1.03, 6, 2),
            scene("floor"),
            moving(1.38, 10, 4),
            moving(1.39, 16, 5),
        ]
        original = tracking.Matcher("original", self.ref)
        old = target.Track()
        for image in images:
            box = target.locate(target.candidates(image), self.ref.signature)[0]
            row = original.match(image)
            self.assertEqual(row["target"], box)
            self.assertEqual(
                (row["track"], row["pause"]), old.update(box, image.shape)[:2]
            )
        runs = []
        for _ in range(2):
            matcher = tracking.Matcher("both", self.ref)
            runs.append([matcher.match(image) for image in images])
        self.assertEqual(runs[0], runs[1])
        rows = runs[0]
        self.assertEqual([r["track"] for r in rows], [1, 2, 0, 1, 2])
        self.assertEqual([r["pause"] for r in rows], [False, True, False, False, True])
        for i in (1, 4):
            self.assertTrue(
                metrics.inside(target.center(rows[i]["target"]), [270, 198, 391, 252])
            )
            self.assertGreaterEqual(rows[i]["flow"]["inliers"], 10)
        self.assertTrue(any(p["suppressed"] for p in rows[0]["proposals"]))
        self.assertTrue(
            any(
                p["box"][2] - p["box"][0] not in (48, 88, 144)
                for p in rows[0]["proposals"]
            )
        )

    def test_ambiguity_unreliable_flow_jump_and_blur(self):
        matcher = tracking.Matcher("both", self.ref)
        matcher.match(scene())
        self.assertTrue(matcher.match(scene(i=1))["pause"])
        ambiguous = matcher.match(scene("ambiguous"))
        self.assertEqual(ambiguous["reason"], "ambiguous")
        self.assertEqual(ambiguous["track"], 0)
        self.assertEqual(matcher.match(scene(i=2))["track"], 1)
        jump = matcher.match(np.roll(scene(), 150, axis=1))
        self.assertLess(jump["track"], 2)
        self.assertIn(jump["reason"], ("registration", "discontinuity"))
        for image in (cv.GaussianBlur(scene(), (21, 21), 7), scene("scattered")):
            self.assertEqual(matcher.match(image)["track"], 0)
        flat = np.full((360, 640), 170, np.uint8)
        tiles = np.tile(np.eye(12, dtype=np.uint8) * 100, (30, 54))
        for gray in (flat, tiles):
            predicted, _ = tracking.registration(
                gray, np.roll(gray, 4, axis=1), [269, 210, 357, 234]
            )
            self.assertIsNone(predicted)
        blank = np.full_like(scene(), 170)
        blank[208:239, 263:365] = scene()[208:239, 263:365]
        matcher.reset()
        matcher.match(blank)
        row = matcher.match(np.roll(blank, 2, axis=1))
        self.assertEqual((row["track"], row["reason"]), (1, "registration"))

    def test_wrong_signature_border_and_model_failure(self):
        matcher = tracking.Matcher("both", self.ref)
        matcher.match(scene())
        self.assertTrue(matcher.match(scene(i=1))["pause"])
        impostor = scene(i=2)
        impostor[impostor[:, :, 0] < 140] = (150, 90, 10)
        rejected = matcher.match(impostor)
        self.assertGreater(len(rejected["proposals"]), 0)
        self.assertEqual((rejected["reason"], rejected["track"]), ("signature", 0))
        self.assertEqual(matcher.match(scene(i=3))["track"], 1)

        matcher = tracking.Matcher("original", self.ref)
        matcher.match(scene())
        border = target.Patch([1, 212, 89, 236], self.ref.signature, 1.0)
        with patch.object(target, "candidates", return_value=[border]):
            partial = matcher.match(scene(i=1))
        self.assertEqual((partial["reason"], partial["track"]), ("partial", 0))
        self.assertFalse(matcher.match(scene(i=2))["pause"])
        broken = debris_model.Model([None, None], (0.7, 0.7))
        with self.assertRaises(tracking.InvalidModel):
            tracking.Matcher("trained_both", self.ref, broken).match(scene())

    def test_both_classes_keep_locations_and_reset(self):
        model = debris_model.Model([None, None], (0.7, 0.7))
        matcher = tracking.Matcher("trained_original", self.ref, model)

        # Deterministic votes on real proposed windows, including a mark
        # with no specks. Class scores must survive independently.
        def votes(_, features):
            result = np.zeros(len(features))
            result[-1] = 0.95
            return result

        image = scene()
        cv.ellipse(image, (480, 260), (40, 18), 0, 0, 360, (136, 147, 161), -1)
        with patch.object(debris_model, "votes", side_effect=votes):
            found = tracking.classify(image, [], model)
        self.assertTrue(all(v["positive"] for v in found["peaks"].values()))
        self.assertTrue(any(target.center(r["box"])[0] > 420 for r in found["regions"]))

        def classify(_, proposals, __):
            a, b = next(modes)
            for p in proposals:
                p.update(loose=a, mark=b)
            return raw(a, b)

        modes = iter([(1, 0), (1, 0), (1, 1), (0, 1), (0, 1), (0, 1)])
        with patch.object(tracking, "classify", side_effect=classify):
            events = [matcher.match(scene(i=i)) for i in range(5)]
            unrelated = matcher.match(scene("floor"))
        self.assertEqual([e["track"] for e in events], [1, 2, 1, 1, 2])
        self.assertEqual(events[2]["reason"], "class_change")
        self.assertEqual(unrelated["track"], 0)
        self.assertTrue(unrelated["raw"]["peaks"]["mark"]["positive"])
        with self.assertRaises(tracking.InvalidModel):
            tracking.Matcher("trained_both", self.ref)

    def test_freshness_and_independent_clocks(self):
        def rows():
            for i, kind in enumerate(
                (
                    "ok",
                    "ok",
                    "frozen",
                    "ok",
                    "gap",
                    "ok",
                    "stale",
                    "ok",
                    "missing",
                    "ok",
                    "duplicate",
                    "ok",
                    "ok",
                    "ok",
                    "ok",
                )
            ):
                tick = i * STEP
                data = jpeg(scene(i=i - 1 if kind == "frozen" else i))
                stamp = tick - (MAX_AGE + 1 if kind == "stale" else 0)
                f = Frame(i if kind == "duplicate" else i + 1, stamp, 0, len(data))
                if kind == "missing":
                    f = None
                yield (
                    {"tick_ns": tick, "receipt_ns": stamp if f else None},
                    f,
                    kind == "gap",
                    io.BytesIO(data),
                )

        times = [v for i in range(15) for v in (0, 650_000_000 if i == 12 else 1)]
        with patch.object(compare, "CLOCK", side_effect=times):
            events = list(
                compare.replay(rows(), "prefix", tracking.Matcher("original", self.ref))
            )
        self.assertEqual(
            [e["invalid"] for e in events[2:13:2]],
            ["frozen", "gap", "stale", "no_frame", "duplicate", "expired"],
        )
        self.assertEqual([i for i, e in enumerate(events) if e["pause"]], [1, 14])
        self.assertEqual(events[13]["backlog_ns"], 150_000_000)
        self.assertEqual(events[13]["age_ns"], 150_000_001)
        self.assertEqual(events[14]["backlog_ns"], 0)


def event(tick):
    return {
        "window": "prefix",
        "method": "trained_both",
        "frame": 1,
        "tick_ns": tick,
        "receipt_ns": tick,
        "decision_ns": tick + NS // 10,
        "pause": True,
        "target": [10, 10, 30, 30],
        "invalid": None,
        "track": 2,
        "raw": raw(1, 0),
    }


def label():
    return {
        "sample": {"width": 64, "height": 64},
        "surface": "hard",
        "compatible": "yes",
        "source": "owner",
        "hazards": "absent",
        "possible_liquid": "no",
        "target": "present",
        "box": [10, 10, 30, 30],
        "loose": "present",
        "mark": "absent",
        "regions": [
            {"kind": "floor", "box": [0, 0, 64, 64]},
            {"kind": "loose", "box": [10, 10, 30, 30]},
        ],
        "area_conflict": "unknown",
        "corridor_conflict": "unknown",
        "dry": "yes",
    }


class Metrics(unittest.TestCase):
    def test_first_is_irrevocable(self):
        events = [event(0), event(NS)]
        for truth, outcome, passed in (
            (None, "unknown", None),
            (dict(label(), target="absent", box=None), "negative", False),
            (dict(label(), box=[32, 32, 50, 50]), "mislocalized", False),
            (label(), "localized", True),
        ):
            labels = {0: truth, NS: label()}
            out = io.StringIO()
            result = metrics.identity(
                events, labels, labels, 2 * NS, 0, out, exact=True
            )
            self.assertEqual(result["first"]["outcome"], outcome)
            self.assertEqual(result["later"], {"localized": 1})
            self.assertIs(metrics.first_pass(result), passed)
            if not passed:
                self.assertIsNone(result["first"]["lead_s"])
            if outcome == "negative":
                self.assertEqual(result["false_per_minute"], 120)
                self.assertEqual(result["first"]["lookalike"], "loose")
            self.assertEqual(result["reacquire_s"], 0.1 if passed else 1.1)
        for end, expected in ((None, None), (NS // 10, False), (0, False)):
            result = metrics.identity(
                events, labels, labels, end, None, io.StringIO(), exact=True
            )
            self.assertIs(metrics.first_pass(result), expected)
            self.assertIsNone(result["false_per_minute"])
        self.assertFalse(metrics.inside((30, 20), [10, 10, 30, 30]))

    def test_filtered_modes_and_vetoes(self):
        e = event(0)
        self.assertEqual(metrics.suggestion(e, label())[0], "vacuum")
        for change in (
            {"compatible": "unknown"},
            {"source": "unknown"},
            {"compatible": "no"},
            {"surface": "rug"},
            {"hazards": "present"},
            {"possible_liquid": "yes"},
            {"target": "occluded"},
            {"mark": "present"},
            {"dry": "unknown"},
            {"regions": []},
            {"regions": [{"kind": "glare", "box": [12, 12, 18, 18]}]},
        ):
            self.assertEqual(metrics.suggestion(e, dict(label(), **change))[0], "hold")
        for change in (
            {"track": 1},
            {"invalid": "expired"},
            {"raw": raw(1, 1)},
            {"raw": raw(0.75, 0)},
            {"raw": raw(1, 0.10)},
        ):
            self.assertEqual(metrics.suggestion(dict(e, **change), label())[0], "hold")
        mark = dict(label(), loose="absent", mark="present")
        mark["regions"][1]["kind"] = "mark"
        self.assertEqual(metrics.suggestion(dict(e, raw=raw(0, 1)), mark)[0], "mop")
        clean = dict(label(), loose="absent", target="absent", box=None, dry="unknown")
        clean["regions"].pop()
        self.assertEqual(
            metrics.suggestion(dict(e, raw=raw(0, 0), track=0, target=None), clean)[0],
            "none",
        )
        counts = metrics.materials(
            [e, dict(event(NS), raw=raw(0.99, 0.99))],
            {0: mark, NS: label()},
            io.StringIO(),
        )
        self.assertEqual(counts["confusion"], {"mark/loose": 1, "loose/loose+mark": 1})
        self.assertEqual(counts["classes"]["mark"]["missed"], 1)

    def test_gate_requires_real_exposure_and_early_pause(self):
        def table():
            return {
                "status": "ok",
                "proxy": {"check_hits": 2, "checks": 3},
                "exact": {
                    "first": {"outcome": "localized", "lead_s": 0.01},
                    "positives": 1,
                    "negative_s": 30,
                    "false_onsets": 0,
                },
            }

        tables = {
            w: {k: table() for k in (*compare.SAVED, *tracking.METHODS)}
            for w in audit.WINDOWS
        }

        def status():
            return metrics.gates(tables)["both"]["status"]

        self.assertEqual(status(), "passed")
        for method in tables["return"].values():
            method["exact"]["negative_s"] = 29.5
        self.assertEqual(status(), "unverified")
        row = tables["prefix"]["both"]["exact"]
        row["first"]["outcome"] = "unknown"
        row["false_onsets"] = 1
        self.assertEqual(status(), "failed")
        row["false_onsets"] = 0
        tables["return"]["both"]["proxy"]["check_hits"] = 1
        self.assertEqual(status(), "failed")

    def test_diagnose_distinct_losses(self):
        p = {
            "box": [10, 10, 30, 30],
            "rank": 2,
            "signature_ok": True,
            "eligible": True,
            "suppressed": False,
        }
        e = dict(event(0), proposals=[p], height=40, reason=None, displacement=None)
        for changes, reason in (
            ({"proposals": []}, "no_proposal"),
            ({"proposals": [dict(p, signature_ok=False)]}, "signature"),
            ({"target": [40, 10, 60, 30]}, "ranking"),
            ({"reason": "discontinuity"}, "discontinuity"),
            ({"reason": "ambiguous"}, "ambiguous"),
            ({"invalid": "expired"}, "expired"),
            ({"height": 100}, "outside_search"),
        ):
            result = metrics.diagnose(dict(e, **changes), p["box"], False)
            self.assertEqual(result["loss"], reason)


class Replay(unittest.TestCase):
    def test_full_audit_and_exact_join(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            inputs = generated(root, short=True)
            review = root / "audit"
            dest = root / "result"
            packet = root / "packet"
            labels = root / "exact"
            audit.audit(inputs, review)
            audit.packet(inputs, review, "return", packet)
            review_labels.validate(packet, review, labels)
            # Missing checkpoint invalidates only trained variants.
            result = compare.compare(
                inputs, dest, root / "missing", "bad", review, return_labels=labels
            )
            self.assertEqual((result["evaluated"], result["substitutions"]), (878, 5))
            self.assertEqual(
                result["windows"]["return"]["photo"]["proxy"]["later"], {"unknown": 21}
            )
            for w, n in (("prefix", 500), ("return", 378)):
                table = result["windows"][w]
                self.assertEqual(table["trained_both"], {"status": "invalid_model"})
                self.assertEqual(table["original"]["exact"]["unknown"], n)
                self.assertEqual(table["history"]["timing"]["compute"], None)
                self.assertGreater(table["both"]["timing"]["warm_n"], 0)
                self.assertGreater(table["both"]["invalid"]["frozen"], n - 10)
                self.assertEqual(table["photo"]["proxy"]["first"]["outcome"], "unknown")
            self.assertEqual(result["gates"]["both"]["status"], "failed")
            for private in (
                "tick_ns",
                "receipt_ns",
                "frame",
                "box",
                "crop",
                "sha256",
                str(root),
            ):
                self.assertNotIn(private, json.dumps(result))
            with self.assertRaises(FileExistsError):
                compare.compare(inputs, dest)
            selected = audit.read(review / "plan.json")["selected"]
            pin = audit.digest(dest / "checksums.json")
            self.assertEqual(
                len(compare.load_stream(dest, "return", "both", selected, pin)), 378
            )
            with self.assertRaises(ValueError):
                compare.load_stream(dest, "return", "trained_both", selected, pin)
            with self.assertRaises(ValueError):
                compare.load_stream(dest, "return", "both", selected, "bad")
            selected[601]["receipt_ns"] += 1
            with self.assertRaises(ValueError):
                list(compare.read_stream(dest / "return", "return", "photo", selected))
            with self.assertRaises(ValueError):
                compare.exact_labels("return", labels, review, selected, (128, 96))
