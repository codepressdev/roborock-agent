"""Synthetic HD10K- and COCO-shaped archives made in a temporary directory only.

No download, no private input and no real dataset is touched.
"""

import hashlib
import io
import json
import os
import stat
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import realdata
import realdata_sources as registry
from localio import cv, np

W, H = 128, 96
TOP = "IROS2022_Dataset/"


def picture(seed):
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, 256, (6, 8, 3), np.uint8)
    return cv.resize(blocks, (W, H), interpolation=cv.INTER_NEAREST)


def jpeg(seed):
    return cv.imencode(".jpg", picture(seed), [cv.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


def png(image):
    return cv.imencode(".png", image)[1].tobytes()


def name(rec, chunk, ns):
    return f"{rec}_{chunk}-{ns:019d}_keyframe"


def liquid_mask(rects):
    mask = np.zeros((H, W, 3), np.uint8)
    for x0, y0, x1, y1 in rects:
        mask[y0:y1, x0:x1] = (0, 0, 255)  # BGR for RGB [255, 0, 0]
    return png(mask)


NS = 1642428538963612580
TRAIN_SOLID = [  # (recording, chunk, labels or None)
    ("2021-8-31-10-0-0", 1, "0 0.5 0.5 0.25 0.25\n"),
    ("2021-8-31-11-0-0", 2, ""),
    ("2021-9-1-10-0-0", 1, None),
    ("2021-9-2-10-0-0", 3, "0 0.25 0.25 0.03 0.03\n0 0.75 0.75 0.1 0.1\n"),
]
TRAIN_LIQUID = [
    ("2022-1-18-10-0-0", 1, [(10, 10, 20, 20), (60, 50, 90, 70)]),
    ("2022-1-18-12-0-0", 2, None),
]
TEST = [  # out of filename order on purpose: frame order follows ns
    ("2022-1-17-21-54-47", 12, 2, "0 0.5 0.5 0.2 0.2\n", []),
    ("2022-1-17-21-54-47", 12, 0, "", []),
    ("2022-1-17-21-54-47", 12, 1, "", [(30, 30, 40, 45)]),
    ("2022-2-17-9-0-0", 1, 0, "", []),
]


def hd10k_members(dup=False):
    m = {}
    seed = 0
    for rec, chunk, labels in TRAIN_SOLID:
        seed += 1
        stem = name(rec, chunk, NS + seed)
        m[f"{TOP}train/solid_dirts/images/scene_0/{stem}.jpg"] = jpeg(seed)
        if labels is not None:
            m[f"{TOP}train/solid_dirts/solid_dirts_bboxes/scene_0/{stem}.txt"] = labels.encode()
    for rec, chunk, rects in TRAIN_LIQUID:
        seed += 1
        stem = name(rec, chunk, NS + seed)
        m[f"{TOP}train/liquid_dirts/images/scene_1/{stem}.jpg"] = jpeg(seed)
        m[f"{TOP}train/liquid_dirts/images/scene_1/._{stem}.jpg"] = b"\x00\x05\x16\x07junk"
        if rects is not None:
            m[f"{TOP}train/liquid_dirts/liquid_dirts_masks/scene_1/{stem}.png"] = liquid_mask(rects)
            m[f"{TOP}train/liquid_dirts/liquid_dirts_masks/scene_1/._{stem}.png"] = b"junk"
    for rec, chunk, k, labels, rects in TEST:
        seed += 1
        stem = name(rec, chunk, NS + 500_000_000 * k)
        scene = "scene_1" if rec.startswith("2022-1") else "scene_2"
        data = jpeg(1) if dup and k == 0 and chunk == 12 else jpeg(seed)
        m[f"{TOP}test/images/{scene}/{stem}.jpg"] = data
        m[f"{TOP}test/solid_dirts_bboxes/{scene}/{stem}.txt"] = labels.encode()
        m[f"{TOP}test/liquid_dirts_masks/{scene}/{stem}.png"] = liquid_mask(rects)
        m[f"{TOP}test/tfs/{scene}/{stem}.txt"] = b"1 0 0\n0 1 0\n0 0 1\n"
    m[f"{TOP}test/homography.yaml"] = b"%YAML:1.0\n"
    m["__MACOSX/IROS2022_Dataset/._test"] = b"junk"
    return m


def coco_members():
    licenses = [
        {"id": 1, "name": "ODbL v1.0", "url": "https://opendatacommons.org/licenses/odbl/"},
        {"id": 2, "name": "CC BY 4.0", "url": "https://creativecommons.org/licenses/by/4.0/"},
        {"id": 3, "name": "", "url": ""},
    ]
    images, anns, m = [], [], {}
    plan = [  # batch, license
        (1, 1), (1, None), (2, 2), (2, 3), (3, 1), (3, 1), (4, 2), (5, 1), (5, None),
    ]
    for i, (batch, lic) in enumerate(plan, 1):
        file_name = f"batch_{batch}/{i:06d}.jpg"
        m[f"TACO/data/{file_name}"] = jpeg(100 + i)
        images.append(
            {"id": i, "width": W, "height": H, "file_name": file_name, "license": lic}
        )
        anns.append(
            {
                "id": i,
                "image_id": i,
                "category_id": 7,
                "bbox": [10, 10, 30, 20],
                "segmentation": [[12, 11, 40, 11, 40, 30, 12, 30]],
                "iscrowd": 0,
            }
        )
    anns.append(
        {"id": 99, "image_id": 1, "category_id": 7, "bbox": [50, 40, 6, 5], "segmentation": {}}
    )
    doc = {
        "info": {},
        "licenses": licenses,
        "images": images,
        "annotations": anns,
        "categories": [{"id": 7, "name": "Bottle cap", "supercategory": "Bottle cap"}],
    }
    m["TACO/data/annotations.json"] = json.dumps(doc).encode()
    return m


def write_zip(path, members, links=(), raw_names=()):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for n, data in members.items():
            z.writestr(n, data)
        for n, target in links:
            info = zipfile.ZipInfo(n)
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            z.writestr(info, target)
        for n in raw_names:
            z.writestr(zipfile.ZipInfo(n), b"escaped")
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Temp(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(os.path.realpath(self._tmp.name))
        self.outer = self.tmp / "outer"
        self.outer.mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def archive(self, members, **kw):
        path = self.tmp / "archive.zip"
        return path, write_zip(path, members, **kw)

    def build_hd10k(self, members=None, out="run", **kw):
        path, pin = self.archive(members or hd10k_members())
        with patch.dict(registry.SOURCES, {"hd10k": registry.SOURCES["hd10k"]._replace(sha256="")}):
            return realdata.build(
                "hd10k", path, pin, self.outer / out, allow_unlicensed=["hd10k"], **kw
            )


class Registry(Temp):
    def test_unknown_and_unavailable_sources_are_refused(self):
        for bad in ("imagenet", "flobot", "scirep2023", "roboflow", "kaggle", "acin"):
            with self.assertRaises(ValueError):
                registry.get(bad)

    def test_hd10k_needs_explicit_opt_in(self):
        with self.assertRaisesRegex(ValueError, "allow-unlicensed hd10k"):
            registry.get("hd10k")
        with self.assertRaisesRegex(ValueError, "allow-unlicensed"):
            registry.get("hd10k", ["taco"])
        self.assertEqual(registry.get("hd10k", ["hd10k"]).id, "hd10k")
        self.assertEqual(registry.get("taco").md5, "e9149407d883e21a8d224feef8210920")
        self.assertEqual(registry.get("taco").size, 2_719_810_615)

    def test_every_unavailable_source_records_a_reason(self):
        for s in registry.SOURCES.values():
            self.assertTrue(s.license and s.terms)
            if s.status == registry.UNAVAILABLE:
                self.assertTrue(s.reason and not s.url, s.id)

    def test_non_registry_urls_are_refused(self):
        taco = registry.get("taco")
        registry.check_url(taco, taco.url)
        for url in (
            "http://zenodo.org/records/3587843/files/TACO.zip",
            "https://zenodo.org.evil.example/TACO.zip",
            "https://user:pw@zenodo.org/TACO.zip",
            "https://zenodo.org:8443/TACO.zip",
            "file:///etc/passwd",
            "https://drive.google.com/uc?id=x",
        ):
            with self.assertRaises(ValueError, msg=url):
                registry.check_url(taco, url)

    def test_redirect_off_registry_is_refused(self):
        handler = realdata.Redirects(registry.get("taco"))
        req = realdata.urllib.request.Request(registry.get("taco").url)
        with self.assertRaises(ValueError):
            handler.redirect_request(req, None, 302, "Found", {}, "https://evil.example/x")
        ok = handler.redirect_request(
            req, None, 302, "Found", {}, "https://zenodo.org/api/records/3587843/files/TACO.zip"
        )
        self.assertEqual(ok.host, "zenodo.org")

    def test_cli_refuses_hd10k_without_flag(self):
        with patch("sys.stderr", io.StringIO()) as err:
            code = realdata.main(["fetch", "--source", "hd10k", "--out", str(self.outer / "f")])
        self.assertEqual(code, 1)
        self.assertIn("allow-unlicensed", err.getvalue())
        self.assertFalse((self.outer / "f").exists())


class Response(io.BytesIO):
    def __init__(self, url, body, kind):
        super().__init__(body)
        self.url = url
        self.headers = {"Content-Type": kind, "Content-Length": str(len(body))}

    def geturl(self):
        return self.url


class Opener:
    def __init__(self, replies):
        self.replies = list(replies)
        self.urls = []

    def open(self, request, timeout):
        self.urls.append(request.full_url)
        final, body, kind = self.replies.pop(0)
        return Response(final or request.full_url, body, kind)


DRIVE_PAGE = """<html><body>Google Drive can't scan this file for viruses.
<form id="download-form" action="{action}" method="get">
<input type="submit" value="Download anyway">
<input type="hidden" name="id" value="{id}">
<input type="hidden" name="export" value="download">
<input type="hidden" name="confirm" value="t">
<input type="hidden" name="uuid" value="abc">
<input type="hidden" name="extra" value="dropped">
</form></body></html>"""


class Fetch(Temp):
    def fake(self, body, **kw):
        base = registry.SOURCES["hd10k"]
        return base._replace(
            size=len(body),
            sha256=hashlib.sha256(body).hexdigest(),
            md5=hashlib.md5(body).hexdigest(),
            **kw,
        )

    def test_drive_confirmation_is_followed_and_verified(self):
        body = b"PK\x03\x04 synthetic archive bytes"
        source = self.fake(body)
        page = DRIVE_PAGE.format(
            action="https://drive.usercontent.google.com/download", id=source.drive_id
        ).encode()
        opener = Opener(
            [(None, page, "text/html; charset=utf-8"), (None, body, "application/octet-stream")]
        )
        with patch.dict(registry.SOURCES, {"hd10k": source}), patch("sys.stdout", io.StringIO()) as out:
            path, info = realdata.fetch("hd10k", self.outer / "f", ["hd10k"], opener=opener)
        self.assertEqual(opener.urls[0], source.url)
        self.assertTrue(opener.urls[1].startswith("https://drive.usercontent.google.com/download?"))
        self.assertNotIn("extra", opener.urls[1])
        self.assertEqual(path.read_bytes(), body)
        self.assertEqual(info["sha256"], hashlib.sha256(body).hexdigest())
        self.assertIn(info["sha256"], out.getvalue())
        root = self.outer / "f"
        self.assertEqual(stat.S_IMODE(root.stat().st_mode), 0o700)
        self.assertTrue((root / "COMPLETE").exists())

    def test_drive_form_to_foreign_host_is_refused(self):
        source = self.fake(b"x")
        page = DRIVE_PAGE.format(action="https://evil.example/download", id=source.drive_id)
        opener = Opener([(None, page.encode(), "text/html")])
        with patch.dict(registry.SOURCES, {"hd10k": source}):
            with self.assertRaisesRegex(ValueError, "not a registry URL"):
                realdata.fetch("hd10k", self.outer / "f", ["hd10k"], opener=opener)
        self.assertEqual(len(opener.urls), 1)
        self.assertTrue((self.outer / "f" / "INCOMPLETE").exists())

    def test_drive_form_for_other_file_is_refused(self):
        source = self.fake(b"x")
        page = DRIVE_PAGE.format(action="https://drive.usercontent.google.com/download", id="other")
        with patch.dict(registry.SOURCES, {"hd10k": source}):
            with self.assertRaisesRegex(ValueError, "different file"):
                realdata.fetch("hd10k", self.outer / "f", ["hd10k"], opener=Opener([(None, page.encode(), "text/html")]))

    def test_final_url_off_registry_is_refused(self):
        source = self.fake(b"abc")
        opener = Opener([("https://evil.example/x", b"abc", "application/zip")])
        with patch.dict(registry.SOURCES, {"hd10k": source}):
            with self.assertRaises(ValueError):
                realdata.fetch("hd10k", self.outer / "f", ["hd10k"], opener=opener)

    def test_wrong_md5_size_or_oversize_stream_is_refused(self):
        body = b"synthetic"
        cases = [
            (self.fake(body)._replace(md5="0" * 32, sha256=""), body, "MD5"),
            (self.fake(body)._replace(size=len(body) + 1, sha256=""), body, "size"),
            (self.fake(body)._replace(size=3), body, "exceeds"),
            (self.fake(body)._replace(sha256="0" * 64), body, "SHA-256"),
        ]
        for i, (source, payload, message) in enumerate(cases):
            opener = Opener([(None, payload, "application/zip")])
            with patch.dict(registry.SOURCES, {"hd10k": source}), patch("sys.stdout", io.StringIO()):
                with self.assertRaisesRegex(ValueError, message):
                    realdata.fetch("hd10k", self.outer / f"f{i}", ["hd10k"], opener=opener)
            self.assertTrue((self.outer / f"f{i}" / "INCOMPLETE").exists())

    def test_existing_output_is_never_reused(self):
        (self.outer / "f").mkdir()
        source = self.fake(b"x")
        with patch.dict(registry.SOURCES, {"hd10k": source}):
            with self.assertRaises(FileExistsError):
                realdata.fetch("hd10k", self.outer / "f", ["hd10k"], opener=Opener([]))


class Extraction(Temp):
    def refuse(self, members, message, **kw):
        path, pin = self.archive(members, **kw)
        before = sorted(p.name for p in self.tmp.iterdir())
        with patch.dict(registry.SOURCES, {"hd10k": registry.SOURCES["hd10k"]._replace(sha256="")}):
            with self.assertRaisesRegex(ValueError, message):
                realdata.build("hd10k", path, pin, self.outer / "run", allow_unlicensed=["hd10k"])
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), before)
        self.assertEqual(sorted(p.name for p in self.outer.iterdir()), ["run"])
        run = self.outer / "run"
        self.assertTrue((run / "INCOMPLETE").exists())
        self.assertEqual(list((run / "data").iterdir()), [])
        self.assertFalse((self.tmp / "escaped").exists())
        self.assertFalse((self.outer / "escaped").exists())

    def test_wrong_pin_is_refused_before_extraction(self):
        path, pin = self.archive(hd10k_members())
        unpinned = registry.SOURCES["hd10k"]._replace(sha256="")
        with patch.dict(registry.SOURCES, {"hd10k": unpinned}):
            with self.assertRaisesRegex(ValueError, "does not match the pin"):
                realdata.build(
                    "hd10k", path, "0" * 64, self.outer / "run", allow_unlicensed=["hd10k"]
                )
        self.assertEqual(list((self.outer / "run" / "data").iterdir()), [])
        with self.assertRaisesRegex(ValueError, "registry pin"):
            realdata.build("hd10k", path, pin, self.outer / "run2", allow_unlicensed=["hd10k"])
        with self.assertRaisesRegex(ValueError, "allow-unlicensed"):
            realdata.build("hd10k", path, pin, self.outer / "run3")
        self.assertFalse((self.outer / "run3").exists())

    def test_zip_slip_is_refused(self):
        self.refuse(hd10k_members(), "traversal", raw_names=["IROS2022_Dataset/../../escaped"])
        self.tearDown(), self.setUp()
        self.refuse(hd10k_members(), "traversal", raw_names=["../escaped"])

    def test_absolute_paths_are_refused(self):
        self.refuse(hd10k_members(), "absolute", raw_names=["/tmp/escaped"])
        self.tearDown(), self.setUp()
        self.refuse(hd10k_members(), "absolute", raw_names=["C:/escaped"])
        self.tearDown(), self.setUp()
        self.refuse(hd10k_members(), "absolute", raw_names=["a\\..\\escaped"])

    def test_symlinks_are_refused(self):
        self.refuse(hd10k_members(), "symlink", links=[(TOP + "train/link", "../../escaped")])

    def test_oversize_member_count_and_total_are_refused(self):
        with patch.object(realdata, "MAX_MEMBER", 1000):
            self.refuse(hd10k_members(), "oversize member")
        self.tearDown(), self.setUp()
        with patch.object(realdata, "MAX_MEMBERS", 5):
            self.refuse(hd10k_members(), "exceed the limit")
        self.tearDown(), self.setUp()
        with patch.object(realdata, "MAX_TOTAL", 5000):
            self.refuse(hd10k_members(), "expands beyond")

    def test_duplicate_members_are_refused(self):
        self.refuse(
            {"a/x.txt": b"1", "A/X.txt": b"2"}, "duplicate member"
        )


class HD10K(Temp):
    def setUp(self):
        super().setUp()
        with patch("sys.stdout", io.StringIO()):
            self.root, self.key = self.build_hd10k()
        self.rows = list(realdata.load(self.root, self.key))
        self.by_stem = {Path(r["path"]).stem: r for r in self.rows}
        self.manifest = json.loads((self.root / "manifest.json").read_bytes())

    def row(self, rec, chunk, ns):
        return self.by_stem[name(rec, chunk, ns)]

    def test_boxes_bins_and_clean_flags(self):
        a = self.row(*TRAIN_SOLID[0][:2], NS + 1)
        (obj,) = a["objects"]
        self.assertEqual(obj["class"], "litter")
        self.assertEqual(obj["box"], [48.0, 36.0, 80.0, 60.0])
        self.assertEqual(obj["area"], {"native": 768.0, "416": 8112.0, "640": 19200.0})
        self.assertEqual(obj["bin"], {"416": ">=256", "640": ">=256"})
        self.assertFalse(obj["mask_derived"])
        self.assertEqual(obj["source_class"], "solid_dirts:0")
        self.assertEqual(a["present"], {"litter": True, "liquid_stain": "unknown"})
        self.assertIs(a["clean"], False)
        tiny = self.row(*TRAIN_SOLID[3][:2], NS + 4)["objects"][0]
        self.assertAlmostEqual(tiny["area"]["native"], 3.84 * 2.88, places=2)
        self.assertEqual(tiny["bin"], {"416": "64-255", "640": ">=256"})
        # Unlabelled train key-frames are unknown, empty file or missing file.
        for i in (1, 2):
            r = self.row(*TRAIN_SOLID[i][:2], NS + 1 + i)
            self.assertEqual(r["objects"], [])
            self.assertEqual(r["clean"], "unknown")
            self.assertEqual(r["present"], {"litter": "unknown", "liquid_stain": "unknown"})

    def test_liquid_components_and_test_frames(self):
        liquid = self.row(*TRAIN_LIQUID[0][:2], NS + 5)
        self.assertEqual(
            sorted(o["box"] for o in liquid["objects"]),
            [[10.0, 10.0, 20.0, 20.0], [60.0, 50.0, 90.0, 70.0]],
        )
        self.assertTrue(all(o["class"] == "liquid_stain" and o["mask_derived"] for o in liquid["objects"]))
        self.assertEqual(liquid["present"], {"litter": "unknown", "liquid_stain": True})
        self.assertEqual(self.row(*TRAIN_LIQUID[1][:2], NS + 6)["clean"], "unknown")
        rec, chunk = TEST[0][:2]
        frames = [self.row(rec, chunk, NS + 500_000_000 * k) for k in range(3)]
        self.assertEqual([f["frame"] for f in frames], [0, 1, 2])
        self.assertEqual([f["time_s"] for f in frames], [0.0, 0.5, 1.0])
        self.assertEqual({f["sequence"] for f in frames}, {f"hd10k:{rec}_{chunk}"})
        self.assertIs(frames[0]["clean"], True)  # empty txt and all-zero mask
        self.assertEqual(frames[0]["present"], {"litter": False, "liquid_stain": False})
        self.assertEqual(frames[1]["present"], {"litter": False, "liquid_stain": True})
        self.assertEqual(frames[1]["objects"][0]["box"], [30.0, 30.0, 40.0, 45.0])
        self.assertEqual(frames[2]["present"], {"litter": True, "liquid_stain": False})
        self.assertTrue(all(f["split"] == "test" for f in frames))

    def test_no_mark_or_crumb_from_real_data(self):
        classes = {o["class"] for r in self.rows for o in r["objects"]}
        self.assertEqual(classes, {"litter", "liquid_stain"})
        for r in self.rows:
            self.assertEqual(set(r["present"]), {"litter", "liquid_stain"})
            if r["objects"]:
                self.assertIs(r["clean"], False)
        liquid = [o for r in self.rows for o in r["objects"] if o["mask_derived"]]
        self.assertTrue(liquid and all(o["class"] == "liquid_stain" for o in liquid))
        for bad in ("mark", "crumb", "loose"):
            self.assertNotIn(f'"class": "{bad}"', (self.root / "manifest.json").read_text())

    def test_group_split_and_record(self):
        owners = {}
        for r in self.rows:
            for key in ("group", "sequence"):
                if r[key]:
                    self.assertEqual(owners.setdefault((key, r[key]), r["split"]), r["split"])
        splits = self.manifest["splits"]
        self.assertEqual(splits["test_dates"], ["2022-1-17", "2022-2-17"])
        self.assertEqual(len(splits["tune_dates"]), 1)
        dates = set(splits["tune_dates"]) | set(splits["train_dates"])
        self.assertEqual(dates, {"2021-8-31", "2021-9-1", "2021-9-2", "2022-1-18"})
        # Both 2021-8-31 recordings share a date, so they share a split.
        same_day = {r["split"] for r in self.rows if r["group"].startswith("hd10k:2021-8-31")}
        self.assertEqual(len(same_day), 1)
        self.assertEqual({r["split"] for r in self.rows}, {"train", "tune", "test"})
        self.assertEqual(self.manifest["options"]["seed"], 0)
        self.assertEqual(self.manifest["screen"]["hit_count"], 0)
        self.assertGreater(self.manifest["screen"]["pairs_checked"], 0)

    def test_split_is_seeded_and_reproducible(self):
        with patch("sys.stdout", io.StringIO()):
            again, key = self.build_hd10k(out="again")
        self.assertEqual(
            [(r["id"], r["split"]) for r in realdata.load(again, key)],
            [(r["id"], r["split"]) for r in self.rows],
        )

    def test_junk_is_skipped_and_counted(self):
        skipped = self.manifest["archive"]["skipped"]
        self.assertEqual(skipped["appledouble"], 4)
        self.assertEqual(skipped[".yaml"], 1)
        self.assertFalse(any("._" in r["path"] for r in self.rows))

    def test_load_and_image_contract(self):
        r = self.rows[0]
        self.assertTrue(Path(r["file"]).is_absolute())
        pixels = realdata.image(r)
        self.assertEqual((pixels.shape, pixels.dtype), ((H, W, 3), np.uint8))
        with self.assertRaises(ValueError):
            list(realdata.load(self.root, "0" * 64))
        os.chmod(r["file"], 0o600)
        Path(r["file"]).write_bytes(jpeg(999))
        with self.assertRaisesRegex(ValueError, "digest"):
            realdata.image(r)

    def test_incomplete_manifest_is_refused(self):
        (self.root / "COMPLETE").rename(self.root / "INCOMPLETE")
        with self.assertRaises(ValueError):
            realdata.load(self.root, self.key)

    def test_planted_cross_split_duplicate_fails(self):
        with patch("sys.stdout", io.StringIO()):
            with self.assertRaisesRegex(ValueError, "near-duplicate"):
                self.build_hd10k(hd10k_members(dup=True), out="dup")
        run = self.outer / "dup"
        self.assertTrue((run / "INCOMPLETE").exists())
        self.assertFalse((run / "manifest.json").exists())
        hits = json.loads((run / "screen.json").read_text())
        self.assertEqual(hits["hit_count"], 1)

    def test_unknown_layout_is_reported(self):
        members = {k.replace("solid_dirts_bboxes", "boxes"): v for k, v in hd10k_members().items()}
        with self.assertRaisesRegex(ValueError, "unknown HD10K layout"):
            self.build_hd10k(members, out="layout")
        members = {"other/readme.txt": b"x"}
        with self.assertRaisesRegex(ValueError, "unknown HD10K layout"):
            self.build_hd10k(members, out="layout2")

    def test_bad_labels_are_refused(self):
        members = hd10k_members()
        key = next(k for k in members if k.endswith(".txt") and members[k])
        for bad, message in ((b"0 0.5 0.5\n", "expected"), (b"0 1.5 0.5 0.1 0.1\n", "range")):
            members[key] = bad
            with self.assertRaisesRegex(ValueError, message):
                self.build_hd10k(members, out="bad" + message)
        members = hd10k_members()
        key = next(k for k in members if "liquid_dirts_masks" in k and k.endswith(".png") and "/._" not in k)
        members[key] = png(np.full((H, W, 3), 128, np.uint8))
        with self.assertRaisesRegex(ValueError, "mask colours"):
            self.build_hd10k(members, out="badmask")


class TACO(Temp):
    def run_taco(self, out, taco_all=False):
        path, pin = self.archive(coco_members())
        with patch("sys.stdout", io.StringIO()):
            root, key = realdata.build("taco", path, pin, self.outer / out, taco_all=taco_all)
        return list(realdata.load(root, key)), json.loads((root / "manifest.json").read_bytes())

    def test_license_filter_keeps_explicit_licenses_and_counts(self):
        rows, manifest = self.run_taco("taco")
        licenses = manifest["notes"]["licenses"]
        self.assertEqual(licenses["kept"], {"CC BY 4.0": 2, "ODbL v1.0": 4})
        self.assertEqual(licenses["dropped"], {"none": 2, "unnamed": 1})
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(r["license"] in ("CC BY 4.0", "ODbL v1.0") for r in rows))
        everything, manifest = self.run_taco("all", taco_all=True)
        self.assertEqual(len(everything), 9)
        self.assertEqual(manifest["notes"]["licenses"]["dropped"], {})

    def test_coco_boxes_groups_and_split(self):
        rows, manifest = self.run_taco("taco")
        first = next(r for r in rows if r["path"].endswith("000001.jpg"))
        boxes = sorted((o["box"], o["mask_derived"]) for o in first["objects"])
        self.assertEqual(boxes, [([12.0, 11.0, 40.0, 30.0], True), ([50.0, 40.0, 56.0, 45.0], False)])
        self.assertEqual(first["objects"][0]["class"], "litter")
        self.assertEqual(first["objects"][0]["source_class"], "Bottle cap")
        self.assertEqual(first["present"], {"litter": True, "liquid_stain": "unknown"})
        self.assertEqual(first["group"], "taco:batch_1")
        self.assertEqual(first["orientation"], "exif")
        owners = {}
        for r in rows:
            self.assertEqual(owners.setdefault(r["group"], r["split"]), r["split"])
        self.assertEqual(set(owners.values()), {"train", "tune", "test"})
        self.assertEqual(manifest["splits"]["unit"], "batch folder")
        self.assertEqual(realdata.image(first).shape, (H, W, 3))


class Pack(Temp):
    def test_pack_adapter_keeps_splits_and_classes_without_copying(self):
        from test_family import synthetic

        pack_dir = self.tmp / "pack"
        pack_dir.mkdir()
        doc = synthetic(pack_dir)
        data = json.dumps(doc).encode()
        (pack_dir / "pack.json").write_bytes(data)
        pin = hashlib.sha256(data).hexdigest()
        with patch("sys.stdout", io.StringIO()):
            root, key = realdata.pack(pack_dir, pin, self.outer / "packrun")
        self.assertEqual(sorted(p.name for p in root.iterdir()), ["COMPLETE", "manifest.json"])
        rows = list(realdata.load(root, key))
        originals = {r["id"]: r for r in doc["originals"] if r["kind"] != "reject"}
        self.assertEqual(len(rows), len(originals))
        for r in rows:
            source = originals[r["id"].removeprefix("pack:")]
            self.assertEqual(r["split"], source["split"])
            self.assertEqual(Path(r["file"]).parent, pack_dir)
            for o in r["objects"]:
                self.assertIn(o["class"], ("loose", "mark"))
        mixed = next(r for r in rows if r["id"] == "pack:train1")
        self.assertEqual(mixed["present"], {"loose": True, "mark": True})
        clean = next(r for r in rows if r["id"] == "pack:train0")
        self.assertIs(clean["clean"], True)
        hazard = next(r for r in rows if r["id"] == "pack:train2")
        self.assertEqual(hazard["clean"], "unknown")
        self.assertEqual(realdata.image(mixed).shape[2], 3)


if __name__ == "__main__":
    unittest.main()
