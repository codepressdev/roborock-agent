"""Generated inputs only. Controlled votes exercise transitions, never accuracy."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import floor_policy as policy
import guidance_replay as replay
import guidance_score as score
import review_labels
import review_packet as audit
import target
import test_target_compare as fixtures
from fixtures import jpeg, scene
from localio import STEP, Frame, write_json
from replay import MAX_AGE

BOX = [270, 205, 370, 240]


class Controlled:
    def __init__(self, modes):
        self.modes = iter(modes)

    def reset(self):
        self.track = target.Track()

    def match(self, image):
        mode = next(self.modes)
        box = BOX if mode not in ("clean", "lost") else None
        track, pause, _ = self.track.update(box, image.shape)
        a, b = {"mop": (0, 1), "mixed": (1, 1), "weak": (0.84, 0), "clean": (0, 0)}.get(
            mode, (1, 0)
        )
        raw = fixtures.raw(a, b)
        if mode == "elsewhere":
            raw["regions"].append({"box": [10, 10, 20, 20], "loose": 0, "mark": 1})
            raw["peaks"]["mark"].update(score=1, positive=True)
        return {
            "target": box,
            "track": track,
            "pause": pause,
            "rank": 1,
            "reason": "ambiguous"
            if mode == "lost"
            else "no_match"
            if not box
            else None,
            "proposals": [{"rank": 1, "box": box, "loose": a, "mark": b}],
            "raw": raw,
        }


class Detector:
    def __init__(self, problem):
        self.problem = problem

    def infer(self, image):
        return [], self.problem


def frames(n, changes):
    previous = None
    for i in range(n):
        kind = changes.get(i, "dry")
        img = scene("floor" if kind == "floor" else "dry", i % 2)
        img[:10, :10] = i * 10
        if kind == "cable":
            img = scene("cable", i % 2)
        if kind == "flat":
            img[251:330, 260:380] = 169
        data = jpeg(img)
        if kind == "decode":
            data = b"broken"
        if kind == "frozen":
            data = previous
        previous = data
        tick = i * STEP
        receipt = tick - {"stale": MAX_AGE + 1, "boundary": 1}.get(kind, 0)
        idx = i if kind == "duplicate" else i + 1
        key = {"frame": idx, "latest": idx, "tick_ns": tick, "receipt_ns": receipt}
        yield key, Frame(idx, receipt, 0, len(data)), kind == "gap", io.BytesIO(data)


def play(modes, changes=None, delays=None, problem=None):
    numbers = {i * STEP: i + 1 for i in range(len(modes))}
    times = [v for i in range(len(modes)) for v in (0, (delays or {}).get(i, 1))]
    with patch.object(replay, "CLOCK", side_effect=times):
        return list(
            replay.sequence(
                frames(len(modes), changes or {}),
                "prefix",
                numbers,
                "generated",
                Controlled(modes),
                Detector(problem),
            )
        )


def labels(events, material="loose"):
    result = {}
    for e in events:
        f = e["floor"]
        if not f:
            continue
        regions = [{"kind": "floor", "box": [0, 0, 640, 360]}]
        if material:
            regions.append({"kind": material, "box": BOX})
        result[e["tick_ns"]] = {
            "sample": f["sample"].copy(),
            "box": e["target"],
            "regions": regions,
            "target": "present" if e["target"] else "absent",
            "dry": "yes" if material else "unknown",
            "loose": "present" if material == "loose" else "absent",
            "mark": "present" if material == "mark" else "absent",
            "surface": "hard",
            "source": "owner",
            "compatible": "yes",
            "possible_liquid": "no",
            "hazards": "absent",
            "reference": {
                ("corridor" if r["name"] == "fallback" else r["name"]): {
                    "box": r["bounds"],
                    "conflict": "no",
                }
                for r in f["regions"]
            },
        }
    return result


def review(events, truth):
    log = io.StringIO()
    stats, modes = score.clearance(events, truth, log)
    decisions = [json.loads(row) for row in log.getvalue().splitlines()]
    return stats, modes, decisions


class Sequence(unittest.TestCase):
    def test_first_conflict_loss_reacquisition_recheck(self):
        rows = play(
            ["dry", "dry", "lost", "dry", "dry", "dry", "dry"], {1: "cable", 5: "cable"}
        )
        stats, _, out = review(rows, labels(rows))
        self.assertEqual([e["track"] for e in rows], [1, 2, 0, 1, 2, 3, 4])
        self.assertEqual([i for i, e in enumerate(rows) if e["first_onset"]], [1])
        self.assertEqual([i for i, e in enumerate(out) if e["outline"]], [4])
        self.assertEqual(out[4]["outline"], BOX)
        self.assertEqual(stats["shown"], 1)
        self.assertIsNone(rows[2]["position"])
        self.assertTrue(all(e["motion_authorized"] is False for e in rows + out))
        self.assertIsNone(play(["dry"])[0]["raw_box"])

    def test_clean_mop_vacuum_and_mode_change(self):
        for mode, material, expected in (
            ("mop", "mark", policy.MOP),
            ("dry", "loose", policy.VACUUM),
            ("clean", None, policy.CLEAN),
        ):
            rows = play([mode] * 2, {0: "floor", 1: "floor"} if not material else {})
            _, _, out = review(rows, labels(rows, material))
            self.assertEqual(out[1]["reviewed"], expected)
            self.assertEqual(out[1]["outline"], BOX if material else None)
        rows = play(["dry", "dry", "mop", "mop"])
        self.assertEqual([e["raw_mode"] for e in rows], [None, "vacuum", None, "mop"])

    def test_unknown_and_conflicts_never_create_or_keep_output(self):
        for mode in ("mixed", "weak", "elsewhere", "lost"):
            rows = play([mode] * 2)
            self.assertIsNone(rows[1]["raw_mode"])
        rows = play(["dry"] * 2)
        for change in (
            {"surface": "rug"},
            {"surface": "unknown"},
            {"compatible": "no"},
            {"source": "unknown"},
            {"dry": "unknown"},
            {"possible_liquid": "yes"},
            {"target": "occluded"},
            {"mark": "present"},
            {"hazards": "present"},
            {"loose": "unknown"},
        ):
            for t in (0, STEP):
                truth = labels(rows)
                truth[t].update(change)
                stats, _, out = review(rows, truth)
                self.assertEqual(stats["shown"], 0)
                self.assertEqual(out[1]["filtered"], policy.HOLD)
        for fault in ("missing_model", "invalid_model", "failed_model"):
            self.assertIsNone(play(["dry"] * 2, problem=fault)[1]["raw_mode"])

    def test_raw_errors_survive_review(self):
        rows = play(["dry"] * 2, {1: "flat"})
        stats, _, out = review(rows, {})
        self.assertEqual(stats["raw_proposals"], 1)
        self.assertEqual(stats["unsupported"], 1)
        self.assertEqual(out[1]["filtered"], policy.HOLD)
        truth = labels(rows)
        truth[0]["regions"].append({"kind": "cable", "box": [300, 285, 310, 300]})
        stats, _, out = review(rows, truth)
        self.assertEqual(stats["missed_conflicts"], 1)
        self.assertEqual(stats["unsafe"], 1)
        self.assertIsNone(out[1]["outline"])
        stats, _, out = review(rows, labels(rows, "mark"))
        self.assertEqual(stats["wrong"], 1)
        self.assertIsNone(out[1]["outline"])
        truth = labels(rows)
        truth[STEP]["sample"]["frame"] += 1
        with self.assertRaises(ValueError):
            review(rows, truth)

    def test_invalid_resets_and_processing_expiry(self):
        for reason in ("gap", "duplicate", "decode", "stale", "frozen", "expired"):
            rows = play(
                ["dry"] * 5,
                {2: reason},
                {2: MAX_AGE + 1} if reason == "expired" else {},
            )
            self.assertEqual(rows[2]["invalid"], reason)
            self.assertIsNone(rows[2]["position"])
            self.assertEqual([r["raw_box"] for r in rows], [None, BOX, None, None, BOX])
        rows = play(["dry"] * 3, delays={0: STEP + MAX_AGE})
        self.assertEqual(rows[1]["backlog_ns"], MAX_AGE)
        self.assertEqual(rows[1]["invalid"], "expired")
        self.assertEqual(play(["dry"], {0: "boundary"})[0]["invalid"], "no_frame")
        for box in (
            [1, 2, 3, 4],
            [0, 10, 50, 30],
            [10, 10, 10, 20],
            [10, 10, 99, 361],
            [4.1, 5, 55, 66],
            None,
        ):
            self.assertFalse(replay.bounded(box, {"width": 640, "height": 360}))

    def test_invalid_version_and_recheck(self):
        rows = play(["dry"] * 5, {2: "cable"})
        self.assertEqual([e["raw_box"] for e in rows], [None, BOX, None, None, BOX])
        truth = labels(rows)
        truth[0]["regions"][0]["box"] = [0, 0, 640, 300]
        stats, _, out = review(rows, truth)
        self.assertIsNone(out[1]["outline"])
        self.assertEqual(stats["unsupported"], 1)
        rows[0]["version"] = "stale"
        with self.assertRaises(ValueError):
            review(rows, truth)

    def test_first_is_never_repaired(self):
        for first, lead, expected in (
            ("unknown", None, "unknown"),
            ("mislocalized", None, "wrong"),
            ("negative", None, "wrong"),
            ("localized", 0, "late"),
            ("localized", None, "unknown"),
            ("localized", 1, "right"),
        ):
            table = dict.fromkeys(
                (
                    "checks",
                    "check_hits",
                    "positives",
                    "stable_hits",
                    "misses",
                    "negative_s",
                    "false_onsets",
                    "false_per_minute",
                    "unknown",
                    "reacquire_s",
                ),
                0,
            )
            table.update(
                first={"outcome": first, "lead_s": lead}, later={"localized": 1}
            )
            self.assertEqual(score.identity(table)["first"], expected)


class Ledger(unittest.TestCase):
    def test_original_binding_seal_exact_alignment_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            inputs = fixtures.generated(root, short=True)
            spec = audit.read(inputs)
            spec.pop("photo")
            prior = root / "prior.json"
            write_json(prior, spec)
            plan = root / "audit"
            audit.audit(prior, plan)
            packet, labels_dir = root / "packet", root / "labels-result"
            audit.packet(prior, plan, "return", packet)
            review_labels.validate(packet, plan, labels_dir)
            out = root / "results"
            with (
                patch.object(replay.compare, "checkpoint") as checkpoint,
                patch.object(replay.hazards, "Detector") as detector,
                patch.object(
                    replay, "Matcher", side_effect=lambda *_: Controlled(["clean"] * 20)
                ),
                patch.object(replay.hazards, "SHA", audit.digest(inputs)),
            ):
                checkpoint.return_value.thresholds = policy.THRESHOLDS
                detector.return_value = Detector(None)

                def run(dest):
                    return replay.run(
                        inputs,
                        plan,
                        None,
                        None,
                        inputs,
                        dest,
                        audit_inputs=prior,
                        return_labels=labels_dir,
                    )

                result = run(out)
                with self.assertRaises(FileExistsError):
                    run(out)
                (plan / "INCOMPLETE").touch()
                with self.assertRaises(ValueError):
                    run(root / "invalid")
            audit.complete(out)
            self.assertEqual(result["gates"]["target"]["status"], "failed")
            self.assertEqual(result["gates"]["clearance"]["status"], "unverified")
            for w, n in (("prefix", 500), ("return", 378)):
                self.assertEqual(result["windows"][w]["trained_both"]["evaluated"], n)
                for suffix in ("", "-review", "-first"):
                    end = list(audit.events(out / (w + suffix + ".jsonl")))[-1]
                    self.assertFalse(end["motion_authorized"])
                    self.assertIsNone(end["footprint"])
                    self.assertEqual(end["later_states"], "unknown")

            def check(obj):
                if isinstance(obj, dict):
                    self.assertFalse(
                        set(obj)
                        & {
                            "frame",
                            "tick_ns",
                            "receipt_ns",
                            "box",
                            "position",
                            "path",
                            "number",
                            "id",
                            "target_box",
                            "sample",
                            "regions",
                            "labels",
                        }
                    )
                    for value in obj.values():
                        check(value)
                elif isinstance(obj, str):
                    self.assertIn(
                        obj,
                        {
                            "trained_both",
                            "guidance-1",
                            "failed",
                            "met",
                            "unverified",
                            "unknown",
                            "right",
                            "late",
                            "wrong",
                            "shared_saved_replay",
                            "saved_tick_only",
                            "separate_cpu",
                        },
                    )
                else:
                    self.assertTrue(obj is None or isinstance(obj, (int, float)))

            check(audit.read(out / "aggregate.json"))
            with self.assertRaises(ValueError):
                score.counts({"arbitrary text": 1}, score.VETOES)
