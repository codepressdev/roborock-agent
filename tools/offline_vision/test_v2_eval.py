"""Offline tests for tools/offline_vision/v2_eval.py (v1-vs-v2 scorecard).

All tests use deterministic synthetic scenes and temporary manifests only.
No real data, weights, private paths, or network access are used.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import family_pack
import review_packet as audit
import v2_eval
from localio import cv, run_dir


def _write_synthetic_manifest(root: Path) -> tuple[Path, str]:
    """Create a tiny valid SHA-pinned real-1 manifest in `root` with synthetic frames."""
    mdir = root / "manifest"
    with run_dir(mdir) as mroot:
        img_dir = mroot / "private_frames"
        img_dir.mkdir(mode=0o700)

        rows = []
        specs = [
            ("clean_0", True, False, False, []),
            ("clean_1", True, False, False, []),
            ("clean_2", True, False, False, []),
            ("dry_0", False, True, False, [(270, 206, 356, 238)]),
            ("liquid_0", False, False, True, [(270, 206, 356, 238)]),
        ]
        for idx, (tag, is_clean, has_litter, has_liquid, boxes) in enumerate(specs):
            img = v2_eval.make_wood_floor(900 + idx, grad_y=32.0, grad_x=12.0, plank_span=10.0)
            if has_litter:
                v2_eval._paint_dry_crumbs(img, boxes[0], 900 + idx)
            if has_liquid:
                v2_eval._paint_specular_liquid(img, boxes[0])
            rel = f"secret_home_{tag}.jpg"
            fpath = img_dir / rel
            ok, enc = cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, 92])
            assert ok
            raw = enc.tobytes()
            fpath.write_bytes(raw)
            sha = hashlib.sha256(raw).hexdigest()

            objects = []
            if has_litter:
                b = boxes[0]
                area = float((b[2] - b[0]) * (b[3] - b[1]))
                objects.append(
                    {
                        "class": "litter",
                        "box": [float(v) for v in b],
                        "area": {"416": area * (416 / 640) ** 2, "640": area},
                        "bin": {"416": ">=256", "640": ">=256"},
                        "mask_derived": False,
                        "source_class": "litter",
                    }
                )
            if has_liquid:
                b = boxes[0]
                area = float((b[2] - b[0]) * (b[3] - b[1]))
                objects.append(
                    {
                        "class": "liquid_stain",
                        "box": [float(v) for v in b],
                        "area": {"416": area * (416 / 640) ** 2, "640": area},
                        "bin": {"416": ">=256", "640": ">=256"},
                        "mask_derived": True,
                        "source_class": "liquid_stain",
                    }
                )

            rows.append(
                {
                    "id": f"hd10k:{rel}",
                    "source": "hd10k",
                    "group": f"hd10k:secret_rec_{idx}",
                    "sequence": None,
                    "frame": None,
                    "time_s": None,
                    "split": "test",
                    "path": rel,
                    "sha256": sha,
                    "bytes": len(raw),
                    "width": 640,
                    "height": 360,
                    "orientation": "stored",
                    "license": "private-synthetic-test",
                    "objects": objects,
                    "ignore": [],
                    "present": {"litter": has_litter, "liquid_stain": has_liquid},
                    "clean": is_clean,
                    "scene_tags": ["wood"],
                }
            )

        manifest = {
            "version": "real-1",
            "source": "hd10k",
            "root": "private_frames",
            "classes": ["litter", "liquid_stain"],
            "rows": rows,
        }
        pin = family_pack.save_manifest(mroot / "manifest.json", manifest)
    return mdir, pin


class V2EvalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_synthetic_v1_vs_v2_scorecard_acceptance(self):
        out = self.root / "synthetic_run"
        pin = v2_eval.code_pin()
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = v2_eval.main(
                [
                    "synthetic",
                    "--out",
                    str(out),
                    "--seed",
                    "42",
                    "--clean-ticks",
                    "90",
                    "--code-pin",
                    pin,
                    "--json-stdout",
                ]
            )
        self.assertEqual(rc, 0)
        audit.complete(out)
        self.assertTrue((out / "checksums.json").is_file())
        self.assertTrue((out / "settings.json").is_file())
        self.assertEqual(out.stat().st_mode & 0o777, 0o700)

        agg = audit.read(out / "aggregate.json")
        self.assertEqual(agg, json.loads(buf.getvalue()))
        v2_eval.sanitize_aggregate(agg)

        # Motion authorization is strictly False throughout offline eval.
        self.assertIs(agg["motion_authorized"], False)
        v1 = agg["arms"]["v1"]
        v2 = agg["arms"]["v2"]
        comp = agg["comparison"]
        self.assertIs(v1["motion_authorized"], False)
        self.assertIs(v2["motion_authorized"], False)

        # 1. >3x lower median non-candidate tick CPU latency & < 100 ms in v2 (both raw CPU & receipt clock).
        self.assertLess(v2["measured_cpu_ms"]["non_candidate_tick"]["p50"], 100.0)
        self.assertGreater(comp["non_candidate_cpu_speedup_x"], 3.0)
        self.assertLess(v2["receipt_clock_ms"]["non_candidate_tick"]["p50"], 100.0)
        self.assertGreater(comp["non_candidate_receipt_speedup_x"], 3.0)
        self.assertEqual(v2["counts"]["hazard_skipped_ticks"], 90)
        self.assertEqual(v1["counts"]["hazard_skipped_ticks"], 0)
        self.assertEqual(v2["counts"]["hazard_calls"], v2["counts"]["candidate_ticks"])
        self.assertEqual(v1["counts"]["hazard_calls"], v1["counts"]["total_ticks"])

        # 2. >400 ms expiry share drops to 0 in v2 vs non-zero expiries in v1.
        self.assertGreater(v1["rates"]["expiry_share"], 0.0)
        self.assertEqual(v2["rates"]["expiry_share"], 0.0)
        self.assertGreater(comp["expiry_share_reduction"], 0.0)

        # 3. Clean-frame false-hold rate <= 5% in v2 vs collapsed ~0.01 threshold holds in v1.
        self.assertLessEqual(agg["calibration"]["v1"]["thresholds"]["liquid_stain"], 0.02)
        self.assertGreaterEqual(v1["rates"]["clean_false_hold_rate"], 0.50)
        self.assertLessEqual(v2["rates"]["clean_false_hold_rate"], 0.05)
        self.assertGreaterEqual(agg["calibration"]["v2"]["thresholds"]["liquid_stain"], 0.25)

        # 4. Non-zero confirmed dry-target detections on textured wood-grain floors (where v1 vetoes 100%).
        self.assertEqual(v1["rates"]["wood_dry_pass_rate"], 0.0)
        self.assertEqual(v1["rates"]["all_dry_pass_rate"], 0.0)
        self.assertGreater(v2["rates"]["wood_dry_pass_rate"], 0.0)
        self.assertEqual(v2["rates"]["wood_dry_pass_rate"], 1.0)
        self.assertGreater(v2["counts"]["mark_dry_pass"], 0)
        self.assertGreater(v2["counts"]["gradient_dry_pass"], 0)

        # 5. 100% hazard and specular liquid-glare veto recall across cable, bag/obstacle, and glare scenes.
        self.assertEqual(v2["rates"]["hazard_veto_recall"], 1.0)
        self.assertEqual(v2["rates"]["glare_veto_recall"], 1.0)
        self.assertEqual(v2["rates"]["cable_veto_recall"], 1.0)
        self.assertEqual(v2["rates"]["bag_veto_recall"], 1.0)

        # 6. Multi-label decoding recovers co-located liquid_stain holds dropped by v1 argmax.
        self.assertEqual(v1["rates"]["colocated_liquid_recall"], 0.0)
        self.assertEqual(v2["rates"]["colocated_liquid_recall"], 1.0)

    def test_determinism_and_v1_frozen_parity(self):
        first = v2_eval.evaluate_synthetic(seed=42, clean_ticks=30)
        second = v2_eval.evaluate_synthetic(seed=42, clean_ticks=30)
        for arm in ("v1", "v2"):
            self.assertEqual(first["arms"][arm]["counts"], second["arms"][arm]["counts"])
            self.assertEqual(first["arms"][arm]["rates"], second["arms"][arm]["rates"])
            self.assertEqual(first["arms"][arm]["config"], second["arms"][arm]["config"])
        self.assertEqual(first["calibration"], second["calibration"])

    def test_code_pin_mismatch_and_sanitizer_guards(self):
        with self.assertRaisesRegex(ValueError, "code pin mismatch"):
            v2_eval.run_and_save(
                self.root / "bad_pin",
                mode="synthetic",
                code_pin_expected="0" * 64,
                clean_ticks=10,
            )
        self.assertFalse((self.root / "bad_pin").exists())

        base = v2_eval.evaluate_synthetic(seed=7, clean_ticks=15)

        # Must refuse motion_authorized=True.
        bad_auth = copy.deepcopy(base)
        bad_auth["motion_authorized"] = True
        with self.assertRaises(ValueError):
            v2_eval.sanitize_aggregate(bad_auth)

        # Must refuse private keys, paths, filenames, and hex hashes.
        for mutate in (
            lambda d: d["settings"].__setitem__("path", "/Users/owner/secret"),
            lambda d: d["settings"].__setitem__("note", "/Users/owner/Movies/clip.mov"),
            lambda d: d["settings"].__setitem__("note", "~/Movies/private.mp4"),
            lambda d: d["settings"].__setitem__("note", "kitchen_001.jpg"),
            lambda d: d["settings"].__setitem__("note", "c5c2d13e59ae883e6af3"),
            lambda d: d["settings"].__setitem__("sha256", "abc"),
        ):
            bad = copy.deepcopy(base)
            mutate(bad)
            with self.assertRaises(ValueError):
                v2_eval.sanitize_aggregate(bad)

        # Output inside git tree must be refused.
        inside_git = Path(__file__).resolve().parent / "forbidden_eval_out"
        with self.assertRaises(ValueError):
            v2_eval.run_and_save(inside_git, mode="synthetic", clean_ticks=10)
        self.assertFalse(inside_git.exists())

    def test_manifest_mode_sha_pinned_and_media_free(self):
        mdir, pin = _write_synthetic_manifest(self.root)

        # Wrong manifest pin must fail closed.
        with self.assertRaises(ValueError):
            v2_eval.run_and_save(
                self.root / "bad_manifest",
                mode="manifest",
                manifest_dir=mdir,
                pin_manifest="0" * 64,
                split="test",
            )
        self.assertTrue((self.root / "bad_manifest" / "INCOMPLETE").is_file())

        out = self.root / "manifest_ok"
        rc = v2_eval.main(
            [
                "manifest",
                "--manifest",
                str(mdir),
                "--pin-manifest",
                pin,
                "--split",
                "test",
                "--out",
                str(out),
            ]
        )
        self.assertEqual(rc, 0)
        audit.complete(out)
        agg = audit.read(out / "aggregate.json")
        v2_eval.sanitize_aggregate(agg)

        dumped = json.dumps(agg)
        self.assertNotIn("secret_home", dumped)
        self.assertNotIn("private_frames", dumped)
        self.assertNotIn("secret_rec", dumped)
        self.assertNotIn(".jpg", dumped)
        self.assertIs(agg["motion_authorized"], False)
        self.assertEqual(agg["mode"], "manifest")
        self.assertEqual(agg["arms"]["v1"]["rates"]["dry_pass_rate"], 0.0)
        self.assertEqual(agg["arms"]["v2"]["rates"]["dry_pass_rate"], 1.0)
        self.assertEqual(agg["arms"]["v2"]["rates"]["hazard_veto_recall"], 1.0)
        self.assertEqual(agg["arms"]["v2"]["counts"]["hazard_skipped_ticks"], 3)


if __name__ == "__main__":
    unittest.main()
