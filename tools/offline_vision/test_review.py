"""No private inputs. Build both saved windows and the buffer from drawings."""

import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import review_labels as rl
import review_packet as rp
import score
from fixtures import jpeg
from localio import STEP, np, run_dir, write_json
from replay import finish, hold


def generated(root):
    paths = {k: root / k for k in ("movie", "index", "history", "labels")}
    roles = {
        **dict.fromkeys(range(100, 104), "train"),
        **dict.fromkeys([104, 105, 106, 107, 720, 721, 722], "check"),
        **dict.fromkeys([*range(200, 208), 810, 811], "background"),
    }
    frames = []
    excluded = []
    image = np.full((96, 128, 3), 190, np.uint8)
    image[20:25, 40:50] = 75
    image[44:50, 80:96] = 145
    data = jpeg(image)
    frame = 0
    with (
        paths["movie"].open("xb") as movie,
        paths["index"].open("x") as index,
        paths["history"].open("x") as history,
        paths["labels"].open("x") as labels,
    ):
        print(
            "decision_s,frame_1based,received_s,peak_x,peak_y,consecutive_hits",
            file=history,
        )
        print("frame_1based,seconds,role,x_min,y_min,x_max,y_max", file=labels)
        for i in range(979):
            tick = i * STEP
            role = roles.get(i)
            sub = role == "train" or i == 200
            earlier = role == "background" and not sub
            times = [tick] if i == 0 else [tick - 50_000_000]
            if earlier:
                times.insert(0, tick - 100_000_000)
            if sub or i == 978:
                times.append(tick)
            for t in times:
                frame += 1
                payload = b"broken" if 500 <= i <= 600 else data
                print(t, movie.tell(), len(payload), sep="\t", file=index)
                movie.write(payload)
            chosen = frame - int(sub)
            receipt = times[-2] if sub else times[-1]
            if role:
                labeled = frame - int(earlier)
                if role != "check":
                    excluded.append(labeled)
                print(labeled, i / 2, role, 40, 20, 50, 25, sep=",", file=labels)
            print(i / 2, chosen, receipt / 1e9, 45, 22, 0, sep=",", file=history)
            frames.append(
                {
                    "tick_ns": tick,
                    "latest": frame,
                    "frame": chosen,
                    "receipt_ns": receipt,
                }
            )

    for window, (start, stop) in rp.WINDOWS.items():
        with run_dir(root / window) as run:
            for role, name in rp.FILES.items():
                paths[window + "." + role] = run / name
            write_json(
                run / "settings.json",
                {
                    "start_ns": start * STEP,
                    "end_ns": None if start else stop * STEP,
                    "step_ns": STEP,
                    "excluded": excluded,
                },
            )
            write_json(
                run / "timing.json",
                {"startup_ns": 100, "total_ns": 10**9, "samples": stop - start},
            )
            with (run / "events.jsonl").open("x") as f:
                for i in range(start, stop):
                    d = hold("review")
                    if i != 600:
                        d["hazards"] = {
                            "model_problem": None,
                            "model_conflict": False,
                            "geometry_conflict": True,
                            "model": [],
                            "geometry": [],
                        }
                    if (
                        i in range(10, 68, 2)
                        or i in range(602, 646, 2)
                        or i in [100, 101, 102]
                    ):
                        d.update(
                            target=[40, 20, 50, 25], track=2, pause=i not in (101, 102)
                        )
                    event = dict(
                        frames[i],
                        processing_ns=1,
                        decision_ns=i * STEP + 1,
                        invalid="no_frame" if i == 600 else None,
                        photo=d,
                        ablated=hold("review"),
                        motion_authorized=False,
                    )
                    print(json.dumps(event), file=f)
                finish(f, "interruption" if start else "window_end")
        with run_dir(root / (window + "-score")) as result:
            report = result / "report.json"
            write_json(report, score.score(run, paths["labels"], paths["history"]))
            paths[window + ".report"] = report
    inputs = root / "bindings.json"
    write_json(inputs, {k: [str(v), rp.digest(v)] for k, v in paths.items()})
    return inputs, paths


class Review(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.inputs, self.paths = generated(self.root)
        self.audit = self.root / "audit"
        self.packet = self.root / "packet"

    def test_reconcile(self):
        with patch.object(rp, "decode", side_effect=AssertionError):
            counts = rp.audit(self.inputs, self.audit)
        self.assertEqual(
            counts,
            {
                "selections": 979,
                "substitutions": 5,
                "prefix": 500,
                "return": 379,
                "buffer": 100,
                "evaluated": 878,
                "boundary": 1,
                "photo_onsets": 52,
                "unscored": 51,
                "return_positives": 3,
                "return_misses": 3,
                "integrity_checks": 2,
            },
        )
        plan = rp.read(self.audit / "plan.json")
        self.assertIn(10, plan["windows"]["prefix"]["onsets"])
        self.assertEqual(len(rp.read(self.audit / "exclusions.json")), 14)
        for window, n in (("prefix", 500), ("return", 378)):
            dest = self.root / ("blind-" + window)
            with patch.object(rp, "decode", wraps=rp.decode) as decode:
                rp.packet(self.inputs, self.audit, window, dest, (5, 5, 65, 85))
            self.assertEqual(decode.call_count, n)
            self.assertEqual(len(list(dest.glob("grid-*.png"))), n)
            rows = list(rp.csv_rows(dest / "review.csv"))
            self.assertEqual(len(rows), n)
            self.assertTrue(
                all(r["target"] == "" and r["window"] == window for r in rows)
            )
            self.assertTrue(
                set(plan["windows"][window]["onsets"]).issubset(
                    {int(r["tick_ns"]) // STEP for r in rows}
                )
            )
            self.assertEqual(dest.stat().st_mode & 0o777, 0o700)
            self.assertEqual((dest / "review.csv").stat().st_mode & 0o777, 0o600)

    def blind(self):
        rp.audit(self.inputs, self.audit)
        rp.packet(self.inputs, self.audit, "return", self.packet)
        self.csv = self.packet / "review.csv"
        return list(rp.csv_rows(self.csv))

    def save(self, rows):
        with self.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, rp.FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def region(frame, number, kind, box):
        return {
            **{k: frame[k] for k in rp.BINDING},
            "object": str(number),
            "kind": kind,
            "box": box,
        }

    def test_round_trip(self):
        rows = self.blind()
        frozen = rp.digest(self.audit / "proxy_counts.json")
        blank = rl.validate(self.packet, self.audit, self.root / "empty")
        for task in blank["exact"].values():
            self.assertEqual(
                task,
                {
                    "eligible": 378,
                    "labeled": 0,
                    "unsupported": 378,
                    "invalid": 0,
                    "classes": None,
                },
            )
        mixed, absent, hidden, glare = rows[:4]
        mixed.update(
            target="present",
            box="40 20 50 25",
            dry="yes",
            first="yes",
            last="yes",
            surface="hard",
            loose="present",
            mark="present",
            hazards="present",
            possible_liquid="no",
            area_conflict="no",
            corridor_conflict="yes",
        )
        absent.update(target="absent", compatible="no", source="owner", surface="rug")
        hidden.update(target="occluded")
        glare.update(
            hazards="present", possible_liquid="yes", corridor_conflict="unknown"
        )
        rows += [
            self.region(mixed, 1, "loose", "40 20 50 25"),
            self.region(mixed, 2, "mark", "80 44 96 50"),
            self.region(mixed, 3, "floor", "0 0 64 96"),
            self.region(mixed, 4, "floor", "64 0 128 96"),
            self.region(mixed, 5, "cable", "50 60 51 95"),
            self.region(mixed, 6, "cable", "60 60 61 95"),
            self.region(mixed, 7, "unknown", "10 10 11 11"),
            self.region(glare, 1, "glare", "45 55 51 80"),
            self.region(glare, 2, "possible_liquid", "65 55 68 80"),
        ]
        self.save(rows)
        out = self.root / "exact"
        summary = rl.validate(self.packet, self.audit, out)
        self.assertEqual(
            summary["exact"]["target"]["classes"], {"absent": 1, "present": 1}
        )
        self.assertEqual(summary["exact"]["target"]["unsupported"], 376)
        self.assertEqual(summary["exact"]["hazard.cable"]["labeled"], 1)
        self.assertEqual(summary["exact"]["compatible"]["labeled"], 1)
        self.assertEqual(frozen, rp.digest(self.audit / "proxy_counts.json"))
        labels = rl.read_labels(out, "return")
        self.assertEqual(len(labels), 378)
        by_number = {l["sample"]["number"]: l for l in labels.values()}
        label = by_number[1]
        self.assertEqual(label["box"], [40, 20, 50, 25])
        self.assertEqual(
            [(o["kind"], o["box"]) for o in label["regions"][:2]],
            [("loose", [40, 20, 50, 25]), ("mark", [80, 44, 96, 50])],
        )
        self.assertEqual(label["compatible"], "unknown")
        self.assertEqual(label["surface"], "hard")
        self.assertEqual(label["reference"]["area"]["coverage"], "floor")
        self.assertEqual(label["reference"]["corridor"]["coverage"], "hazard")
        self.assertEqual(rl.coverage(label, [0, 0, 128, 20]), "unknown")
        self.assertEqual(rl.coverage(label, [0, 11, 128, 60]), "floor")
        self.assertEqual(rl.coverage(label, [0, 11, 128, 61]), "hazard")
        self.assertEqual(by_number[2]["target"], "absent")
        self.assertEqual(by_number[2]["source"], "owner")
        self.assertEqual(by_number[2]["corridor_conflict"], "unknown")
        self.assertEqual(by_number[3]["target"], "occluded")
        self.assertEqual(by_number[4]["possible_liquid"], "yes")
        self.assertEqual(by_number[5]["target"], "unknown")
        with self.assertRaises(ValueError):
            rl.read_labels(out, "prefix")
        (out / "labels.json").write_text("[]")
        with self.assertRaises(ValueError):
            rl.read_labels(out, "return")

    def test_invalid_csv(self):
        rows = self.blind()
        for n, changes in enumerate(
            [
                {"receipt_ns": "1"},
                {"frame": "1"},
                {"version": "old"},
                {"tick_ns": "0"},
                {"number": "2"},
                {"window": "prefix"},
                {"height": "100"},
                {"width": "200"},
                {"target": "absent", "box": "1 1 3 3"},
                {"target": "present"},
                {"target": "occluded", "dry": "yes"},
                {"target": "present", "box": "1 1 129 96"},
                {"target": "present", "box": "1 1 1 3"},
                {"compatible": "yes"},
                {"source": "owner"},
                {"compatible": "yes", "source": "appearance"},
                {"surface": "rug", "compatible": "yes", "source": "records"},
                {"mark": "present"},
                {"loose": "present"},
                {"possible_liquid": "yes"},
                {"hazards": "absent", "corridor_conflict": "yes"},
                {"dry": "yes"},
            ]
        ):
            with self.subTest(n=n):
                self.save([{**rows[0], **changes}, *rows[1:]])
                out = self.root / f"bad{n}"
                with self.assertRaises(rl.InvalidRows) as caught:
                    rl.validate(self.packet, self.audit, out)
                self.assertGreater(
                    caught.exception.summary["exact"]["target"]["invalid"], 0
                )
                self.assertTrue((out / "INCOMPLETE").is_file())
                self.assertFalse((out / "COMPLETE").exists())
        region = self.region(rows[0], 1, "floor", "0 0 128 96")
        for n, bad in enumerate(
            [
                rows[1:],
                rows + [rows[0]],
                rows + [region, region],
                rows + [{**region, "kind": "loose"}],
                rows + [{**region, "box": "1 1 3 97"}],
                rows + [{**region, "mark": "present"}],
            ]
        ):
            self.save(bad)
            with self.assertRaises(rl.InvalidRows):
                rl.validate(self.packet, self.audit, self.root / f"duplicate{n}")

    def test_coverage(self):
        self.assertFalse(rl.covered([0, 0, 10, 10], [[0, 0, 5, 10], [5, 0, 10, 9]]))
        self.assertTrue(rl.covered([0, 0, 10, 10], [[0, 0, 5, 10], [4, 0, 10, 10]]))
        self.assertFalse(rl.covered([0, 0, 10, 10], [[0, 0, 1, 10], [2, 0, 10, 10]]))
        self.assertIsNone(rl.counts([])["mark"]["classes"])

    def test_io(self):
        rows = self.blind()
        for folder in (self.packet, self.audit):
            (folder / "INCOMPLETE").touch()
            with self.assertRaises(ValueError):
                rl.validate(
                    self.packet, self.audit, self.root / (folder.name + "-failed")
                )
            (folder / "INCOMPLETE").unlink()
        link = self.root / "alias"
        link.symlink_to(self.packet)
        with self.assertRaises(ValueError):
            rl.validate(link, self.audit, self.root / "linked")
        with self.assertRaises(ValueError), rp.output(link / "nested"):
            self.fail()
        os.link(self.csv, self.root / "hard")
        with self.assertRaises(ValueError):
            rl.validate(self.packet, self.audit, self.root / "hard-failed")
        (self.root / "hard").unlink()
        self.csv.unlink()
        self.csv.symlink_to(self.inputs)
        with self.assertRaises(ValueError):
            rl.validate(self.packet, self.audit, self.root / "unsafe")
        self.csv.unlink()
        self.save(rows)
        (self.packet / "sheet-001.png").unlink()
        with self.assertRaises(OSError):
            rl.validate(self.packet, self.audit, self.root / "partial")
        with (
            rp.output(self.root / "locked"),
            self.assertRaises(FileExistsError),
            rp.output(self.root / "locked"),
        ):
            self.fail()
        (self.root / ".git").touch()
        with self.assertRaises(ValueError), rp.output(self.root / "tracked"):
            self.fail()

    def test_integrity(self):
        with self.assertRaises(RuntimeError), rp.output(self.audit):
            raise RuntimeError
        with self.assertRaises(FileExistsError):
            rp.audit(self.inputs, self.audit)
        spec = rp.read(self.inputs)
        for role in ["index", "history", "prefix.events", "return.report"]:
            path = self.paths[role]
            data = path.read_bytes()
            if role == "history":
                data = data.replace(b"0.0,1,0.0,", b"0.0,1,0.000101,")
            elif role == "return.report":
                data = data.replace(b'"misses": 3', b'"misses": 2')
            else:
                data = data[:-30]
            path.write_bytes(data)
            with self.assertRaises(ValueError):
                rp.audit(self.inputs, self.root / (role + "-hash"))
            spec[role][1] = rp.digest(path)
            self.inputs.write_text(json.dumps(spec))
            with self.assertRaises((ValueError, StopIteration)):
                rp.audit(self.inputs, self.root / (role + "-parse"))
            self.inputs.unlink()
            tmp = self.root / (role + "-fresh")
            tmp.mkdir()
            self.inputs, self.paths = generated(tmp)
            spec = rp.read(self.inputs)

    def test_changed_during_run(self):
        with (
            self.assertRaises(ValueError),
            rp.output(self.audit),
            rp.sources(self.inputs),
        ):
            self.paths["history"].write_bytes(b"changed")
        self.assertTrue((self.audit / "INCOMPLETE").is_file())

    def test_cli_redacts(self):
        for args in [
            [
                "review_packet.py",
                "audit",
                "--inputs",
                "private-value",
                "--out",
                str(self.audit),
            ],
            ["review_labels.py", "--private-value"],
        ]:
            r = subprocess.run(
                [sys.executable, "-B", *args],
                cwd=Path(__file__).parent,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(r.returncode, 0)
            self.assertEqual(r.stderr, b"")
            self.assertNotIn(b"private-value", r.stdout)

    def test_partial_conflicts(self):
        rows = self.blind()
        for row in rows[:3]:
            row.update(
                target="present",
                box="40 20 50 25",
                area_conflict="no",
                corridor_conflict="no",
            )
        rows[0].update(surface="hard", compatible="yes", source="manufacturer")
        rows[2].update(area_conflict="yes", corridor_conflict="yes")
        rows.extend(
            [
                self.region(rows[0], 1, "floor", "40 20 50 25"),
                self.region(rows[1], 1, "floor", "0 0 128 96"),
                self.region(rows[1], 2, "unknown", "45 23 46 24"),
            ]
        )
        self.save(rows)
        out = self.root / "partial-coverage"
        summary = rl.validate(self.packet, self.audit, out)
        labels = rl.read_labels(out, "return")
        by_number = {label["sample"]["number"]: label for label in labels.values()}
        self.assertEqual(by_number[1]["compatible"], "yes")
        self.assertEqual(by_number[1]["mark"], "unknown")
        for name in ("area", "corridor"):
            key = name + "_conflict"
            self.assertEqual(summary["exact"][key]["classes"], {"yes": 1})
            self.assertEqual(summary["exact"][key]["unsupported"], 377)
            for number in (1, 2):
                self.assertEqual(by_number[number][key], "unknown")
                self.assertEqual(
                    by_number[number]["reference"][name]["conflict"], "unknown"
                )
            self.assertEqual(by_number[3][key], "yes")
            self.assertEqual(next(rp.csv_rows(self.csv))[key], "no")

    def test_cli_success(self):
        def invoke(*args):
            proc = subprocess.run(
                [sys.executable, "-B", *args],
                cwd=Path(__file__).parent,
                capture_output=True,
                check=True,
            )
            self.assertEqual(proc.stderr, b"")
            self.assertNotIn(str(self.root).encode(), proc.stdout)
            return json.loads(proc.stdout)

        audit = invoke(
            "review_packet.py", "audit", "--inputs", self.inputs, "--out", self.audit
        )
        self.assertEqual(audit["photo_onsets"], 52)
        packet = invoke(
            "review_packet.py",
            "packet",
            "--inputs",
            self.inputs,
            "--audit",
            self.audit,
            "--out",
            self.packet,
            "--window",
            "prefix",
        )
        self.assertEqual(packet["unsupported"], 500)
        summary = invoke(
            "review_labels.py",
            "--packet",
            self.packet,
            "--audit",
            self.audit,
            "--out",
            self.root / "empty",
        )
        self.assertEqual(summary["exact"]["target"]["unsupported"], 500)
        self.assertEqual(summary["exact"]["mark"]["labeled"], 0)

        # The historical match at this tick came from an excluded training view.
        self.csv = self.packet / "review.csv"
        rows = list(rp.csv_rows(self.csv))
        matched = next(row for row in rows if int(row["tick_ns"]) == 100 * STEP)
        matched["target"] = "absent"
        self.save(rows)
        exact = rl.validate(self.packet, self.audit, self.root / "disagree")
        self.assertEqual(exact["exact"]["target"]["classes"], {"absent": 1})
        self.assertEqual(rp.audit(self.inputs, self.root / "recheck"), audit)
        self.assertEqual(rp.read(self.audit / "proxy_counts.json"), audit)
