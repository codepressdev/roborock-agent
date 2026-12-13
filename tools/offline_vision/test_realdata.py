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


def big_jpeg():
    """A real small JPEG whose SOF header claims 6000x4000 (24 MP)."""
    data = bytearray(jpeg(1))
    i = data.index(b"\xff\xc0")
    data[i + 5 : i + 9] = (4000).to_bytes(2, "big") + (6000).to_bytes(2, "big")
    return bytes(data)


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
    ("2021-9-15-10-0-0", 1, [(40, 40, 50, 50)]),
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


ODBL = "ODBL (c) OpenLitterMap & Contributors"
SCENES = [
    "Clean",
    "Indoor, Man-made",
    "Pavement",
    "Sand, Dirt, Pebbles",
    "Trash",
    "Vegetation",
    "Water",
]
TACO_JUNK = {  # name: skip reason
    "TACO/.git/config": "hidden",
    "TACO/.git/objects/ab/cdef0123": "hidden",
    "TACO/data/.ipynb_checkpoints/demo.json": "hidden",
    "TACO/data/.DS_Store": "hidden",
    "TACO/detector/detector.py": "outside_allow_list",
    "TACO/detector/models/config.json": "outside_allow_list",
    "TACO/data/batch_1/annotations.json": "outside_allow_list",
    "TACO/README.md": "outside_allow_list",
    "__MACOSX/TACO/._data": "appledouble",
}


def coco_members():
    """TACO-shaped: empty `licenses`, per-image license strings, scene tags."""
    images, anns, m = [], [], {}
    plan = [  # batch, per-image license
        (1, ODBL), (1, None), (2, "CC"), (2, "All rights reserved"), (3, ODBL),
        (3, ODBL), (4, "CC"), (5, ODBL), (5, None), (6, 2),
    ]
    for i, (batch, lic) in enumerate(plan, 1):
        file_name = f"batch_{batch}/{i:06d}.{'JPG' if batch == 6 else 'jpg'}"
        m[f"TACO/data/{file_name}"] = jpeg(100 + i)
        images.append(
            {"id": i, "width": W, "height": H, "file_name": file_name, "license": lic}
        )
        anns.append(
            {
                "id": i,
                "image_id": i,
                "category_id": 8 if i == 3 else 7,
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
        "licenses": [],
        "images": images,
        "annotations": anns,
        "categories": [
            {"id": 7, "name": "Bottle cap", "supercategory": "Bottle cap"},
            {"id": 8, "name": "Food waste", "supercategory": "Food waste"},
        ],
        "scene_categories": [{"id": i, "name": n} for i, n in enumerate(SCENES)],
        "scene_annotations": [
            {"image_id": 1, "background_ids": [1]},
            {"image_id": 1, "background_ids": [2]},
            {"image_id": 3, "background_ids": [7]},
            {"image_id": 5, "background_ids": [1, 5]},
            {"image_id": 7, "background_ids": [1]},
        ],
    }
    # A COCO-style integer license id resolves through `licenses`.
    doc["licenses"] = [{"id": 2, "name": "CC BY 4.0", "url": ""}]
    m["TACO/data/annotations.json"] = json.dumps(doc).encode()
    m.update({k: b"never extracted" for k in TACO_JUNK})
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
        self.assertEqual(splits["carriers"], {"litter": 2, "liquid_stain": 2})
        self.assertEqual(splits["tune_carriers"], {"litter": 1, "liquid_stain": 1})
        self.assertEqual(len(splits["tune_recordings"]), 2)
        self.assertIn("optimistic", splits["tune_note"])
        # The smaller carrier of each class goes to tune: 1 of 3 objects.
        self.assertEqual(splits["tune_share"], {"litter": 0.3333, "liquid_stain": 0.3333})
        self.assertEqual(
            set(splits["tune_recordings"]), {"hd10k:2021-8-31-10-0-0", "hd10k:2021-9-15-10-0-0"}
        )
        tune = {r["group"] for r in self.rows if r["split"] == "tune"}
        self.assertEqual(tune, set(splits["tune_recordings"]))
        # Tune and train each hold objects of both classes.
        for split in ("train", "tune"):
            classes = {o["class"] for r in self.rows if r["split"] == split for o in r["objects"]}
            self.assertEqual(classes, {"litter", "liquid_stain"}, split)
        self.assertEqual({r["split"] for r in self.rows}, {"train", "tune", "test"})
        self.assertEqual(self.manifest["options"]["seed"], 0)
        self.assertEqual(self.manifest["options"]["tune_fraction"], 0.15)
        self.assertEqual(self.manifest["screen"]["hit_count"], 0)
        self.assertGreater(self.manifest["screen"]["pairs_checked"], 0)

    def test_tune_follows_object_share_not_recording_count(self):
        # Two liquid carriers of very different sizes: 9 components vs 1.
        members = hd10k_members()
        rec, chunk = TRAIN_LIQUID[0][:2]
        stem = name(rec, chunk, NS + 5)
        rects = [(5 + 12 * i, 5, 10 + 12 * i, 10) for i in range(9)]
        members[f"{TOP}train/liquid_dirts/liquid_dirts_masks/scene_1/{stem}.png"] = liquid_mask(rects)
        with patch("sys.stdout", io.StringIO()):
            root, key = self.build_hd10k(members, out="sizes")
        splits = json.loads((root / "manifest.json").read_bytes())["splits"]
        self.assertIn("hd10k:2021-9-15-10-0-0", splits["tune_recordings"])
        self.assertNotIn("hd10k:2022-1-18-10-0-0", splits["tune_recordings"])
        self.assertEqual(splits["tune_share"]["liquid_stain"], 0.1)

    def test_stratified_selection(self):
        counts = {
            "litter": realdata.Counter({f"hd10k:r{i}": 10 + i for i in range(30)}),
            "liquid_stain": realdata.Counter({"hd10k:2021-9-15": 13, "hd10k:2022-1-18": 87}),
        }
        tune = realdata.stratified(counts, 0, 0.15)
        self.assertIn("hd10k:2021-9-15", tune)
        self.assertNotIn("hd10k:2022-1-18", tune)
        shares = realdata.tune_shares(counts, tune)
        self.assertEqual(shares["liquid_stain"], 0.13)
        self.assertLess(abs(shares["litter"] - 0.15), 0.03)  # greedy over 30 carriers
        realdata.check_shares(shares)
        self.assertEqual(realdata.stratified(counts, 0, 0.15), tune)
        # Equal carriers tie; the seed breaks the tie reproducibly.
        tie = {"litter": realdata.Counter({"a": 5, "b": 5}), "liquid_stain": realdata.Counter()}
        picks = {frozenset(realdata.stratified(tie, seed, 0.15)) for seed in range(20)}
        self.assertEqual(picks, {frozenset("a"), frozenset("b")})
        self.assertEqual(realdata.stratified(tie, 3, 0.15), realdata.stratified(tie, 3, 0.15))
        self.assertEqual(realdata.stratified(counts, 0, 0), set())

    def test_share_guard(self):
        realdata.check_shares({"litter": 0.4, "liquid_stain": 0.13})
        with self.assertRaisesRegex(ValueError, "train keeps only 22% of liquid_stain"):
            realdata.check_shares({"litter": 0.15, "liquid_stain": 0.78})
        with self.assertRaisesRegex(ValueError, "tune has no liquid_stain"):
            realdata.check_shares({"litter": 0.15, "liquid_stain": 0})
        # A single carrier cannot be split: the build refuses rather than starve tune.
        single = {"litter": realdata.Counter({"a": 3, "b": 1}), "liquid_stain": realdata.Counter({"c": 9})}
        with self.assertRaisesRegex(ValueError, "tune has no liquid_stain"):
            realdata.check_shares(realdata.tune_shares(single, realdata.stratified(single, 0, 0.15)))

    def test_tune_missing_a_train_class_fails(self):
        def obj(cls):
            return {"class": cls}

        rows = [
            {"split": "train", "objects": [obj("litter"), obj("liquid_stain")]},
            {"split": "tune", "objects": [obj("litter")]},
        ]
        with self.assertRaisesRegex(ValueError, "tune has no liquid_stain"):
            realdata.check_tune(rows, realdata.REAL_CLASSES)
        rows[1]["objects"].append(obj("liquid_stain"))
        realdata.check_tune(rows, realdata.REAL_CLASSES)
        litter_only = lambda carriers, seed, fraction: {"hd10k:2021-8-31-10-0-0"}
        with patch.object(realdata, "stratified", litter_only), patch("sys.stdout", io.StringIO()):
            with self.assertRaisesRegex(ValueError, "tune has no liquid_stain"):
                self.build_hd10k(out="no-liquid-tune")
        self.assertTrue((self.outer / "no-liquid-tune" / "INCOMPLETE").exists())

    def test_split_is_seeded_and_reproducible(self):
        with patch("sys.stdout", io.StringIO()):
            again, key = self.build_hd10k(out="again")
        self.assertEqual(
            [(r["id"], r["split"]) for r in realdata.load(again, key)],
            [(r["id"], r["split"]) for r in self.rows],
        )

    def test_junk_is_skipped_and_counted(self):
        skipped = self.manifest["archive"]["skipped"]
        self.assertEqual(skipped["appledouble"], 6)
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


class Masks(Temp):
    """The three real mask kinds: binary RGB, empty grayscale and soft-edged RGB."""

    def parse(self, image):
        path = self.tmp / "mask.png"
        path.write_bytes(png(image))
        notes = realdata.Counter()
        objects, ignore = realdata.liquid_boxes(path, W, H, "mask.png", notes)
        return [o["box"] for o in objects], [i["box"] for i in ignore], notes

    def test_binary_rgb_mask(self):
        mask = np.zeros((H, W, 3), np.uint8)
        mask[10:20, 10:20, 2] = 255
        self.assertEqual(self.parse(mask)[:2], ([[10.0, 10.0, 20.0, 20.0]], []))

    def test_empty_grayscale_mask(self):
        objects, ignore, notes = self.parse(np.zeros((H, W), np.uint8))
        self.assertEqual((objects, ignore), ([], []))
        self.assertEqual(notes["gray_empty_masks"], 1)

    def test_soft_edges_become_ignore_boxes(self):
        mask = np.zeros((H, W, 3), np.uint8)
        mask[18:32, 18:32, 2] = 60  # soft ring
        mask[20:30, 20:30, 2] = 255  # liquid core
        mask[21, 21, 2] = 128  # threshold is liquid
        mask[70:75, 70:75, 2] = 127  # soft-only blob: uncertain, not liquid
        objects, ignore, notes = self.parse(mask)
        self.assertEqual(objects, [[20.0, 20.0, 30.0, 30.0]])
        self.assertEqual(ignore, [[18.0, 18.0, 32.0, 32.0], [70.0, 70.0, 75.0, 75.0]])
        self.assertEqual(notes["soft_edge_masks"], 1)

    def test_other_masks_are_refused(self):
        gray = np.zeros((H, W), np.uint8)
        gray[5, 5] = 255
        green = np.zeros((H, W, 3), np.uint8)
        green[10:20, 10:20] = (0, 1, 255)
        blue = np.zeros((H, W, 3), np.uint8)
        blue[3, 3, 0] = 9
        rgba = np.zeros((H, W, 4), np.uint8)
        for image, message in (
            (gray, "nonzero single-channel"),
            (green, "G and B must be 0"),
            (blue, "G and B must be 0"),
            (rgba, "RGBA refused"),
            (np.zeros((H + 1, W, 3), np.uint8), "size differs"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                self.parse(image)

    def test_soft_only_test_frame_is_not_clean(self):
        members = hd10k_members()
        rec, chunk = TEST[1][:2]
        stem = name(rec, chunk, NS)
        soft = np.zeros((H, W, 3), np.uint8)
        soft[40:44, 40:44, 2] = 90
        members[f"{TOP}test/liquid_dirts_masks/scene_1/{stem}.png"] = png(soft)
        rec, chunk = TRAIN_LIQUID[1][:2]
        stem2 = name(rec, chunk, NS + 6)
        members[f"{TOP}train/liquid_dirts/liquid_dirts_masks/scene_1/{stem2}.png"] = png(
            np.zeros((H, W), np.uint8)
        )
        with patch("sys.stdout", io.StringIO()):
            root, key = self.build_hd10k(members)
        rows = {Path(r["path"]).stem: r for r in realdata.load(root, key)}
        frame = rows[stem]
        self.assertEqual(frame["objects"], [])
        self.assertEqual(frame["ignore"], [{"class": "liquid_stain", "box": [40.0, 40.0, 44.0, 44.0]}])
        self.assertEqual(frame["present"], {"litter": False, "liquid_stain": "unknown"})
        self.assertEqual(frame["clean"], "unknown")
        self.assertEqual(rows[stem2]["present"], {"litter": "unknown", "liquid_stain": "unknown"})
        notes = json.loads((root / "manifest.json").read_bytes())["notes"]
        self.assertEqual((notes["soft_edge_masks"], notes["gray_empty_masks"]), (1, 1))

    def test_hd10k_empty_masks_negative_opt_in(self):
        import train_detector

        members = hd10k_members()
        # Add an all-zero grayscale mask to TRAIN_LIQUID[1] (which had no mask file).
        rec, chunk = TRAIN_LIQUID[1][:2]
        stem_gray = name(rec, chunk, NS + 6)
        members[f"{TOP}train/liquid_dirts/liquid_dirts_masks/scene_1/{stem_gray}.png"] = png(
            np.zeros((H, W), np.uint8)
        )
        # Add an extra liquid frame with an all-zero RGB mask, a soft-only mask, and a missing mask.
        extra_rec = TRAIN_LIQUID[1][0]
        stem_rgb = name(extra_rec, 2, NS + 20)
        stem_soft = name(extra_rec, 2, NS + 21)
        stem_missing = name(extra_rec, 2, NS + 22)
        for seed, stem in ((20, stem_rgb), (21, stem_soft), (22, stem_missing)):
            members[f"{TOP}train/liquid_dirts/images/scene_1/{stem}.jpg"] = jpeg(seed)
        members[f"{TOP}train/liquid_dirts/liquid_dirts_masks/scene_1/{stem_rgb}.png"] = liquid_mask([])
        soft = np.zeros((H, W, 3), np.uint8)
        soft[20:26, 20:26, 2] = 90
        members[f"{TOP}train/liquid_dirts/liquid_dirts_masks/scene_1/{stem_soft}.png"] = png(soft)

        # Default v1 behavior leaves all train empty masks as unknown.
        with patch("sys.stdout", io.StringIO()):
            v1_root, v1_key = self.build_hd10k(members, out="v1-empty")
        v1_rows = {Path(r["path"]).stem: r for r in realdata.load(v1_root, v1_key)}
        self.assertEqual(v1_rows[stem_gray]["present"], {"litter": "unknown", "liquid_stain": "unknown"})
        self.assertEqual(v1_rows[stem_rgb]["present"], {"litter": "unknown", "liquid_stain": "unknown"})
        self.assertNotIn("hd10k_empty_masks_negative", json.loads((v1_root / "manifest.json").read_bytes())["options"])

        # Opt-in v2 marks verified all-zero masks as liquid_stain=False while keeping
        # soft-only, missing-mask, and solid-folder empty frames unknown.
        with patch("sys.stdout", io.StringIO()):
            v2_root, v2_key = self.build_hd10k(
                members, out="v2-empty", hd10k_empty_masks_negative=True
            )
        v2_doc = json.loads((v2_root / "manifest.json").read_bytes())
        v2_rows = {Path(r["path"]).stem: r for r in realdata.load(v2_root, v2_key)}
        self.assertTrue(v2_doc["options"]["hd10k_empty_masks_negative"])
        self.assertEqual(v2_doc["notes"]["empty_liquid_mask_negatives"], 2)
        for stem in (stem_gray, stem_rgb):
            self.assertEqual(v2_rows[stem]["present"], {"litter": "unknown", "liquid_stain": False})
            self.assertEqual(v2_rows[stem]["clean"], "unknown")
        self.assertEqual(v2_rows[stem_soft]["present"], {"litter": "unknown", "liquid_stain": "unknown"})
        self.assertEqual(v2_rows[stem_missing]["present"], {"litter": "unknown", "liquid_stain": "unknown"})
        solid_empty = name(*TRAIN_SOLID[1][:2], NS + 2)
        self.assertEqual(v2_rows[solid_empty]["present"], {"litter": "unknown", "liquid_stain": "unknown"})

        # Verified empty-mask liquid negatives are retained by train_detector.select()
        # instead of being dropped as all_unknown, and receive known=[0.0, 1.0].
        keep, _, _ = train_detector.select(
            list(v2_rows.values()), {"hd10k"}, ["litter", "liquid_stain"]
        )
        kept_ids = {Path(r["path"]).stem for r in keep["train"] + keep["tune"]}
        self.assertIn(stem_gray, kept_ids)
        self.assertIn(stem_rgb, kept_ids)
        self.assertNotIn(stem_missing, kept_ids)
        self.assertEqual(train_detector.known(v2_rows[stem_gray], ["litter", "liquid_stain"]), [0.0, 1.0])


class TACO(Temp):
    def run_taco(self, out, members=None, **kw):
        path, pin = self.archive(members or coco_members())
        unpinned = registry.SOURCES["taco"]._replace(sha256="")
        with patch.dict(registry.SOURCES, {"taco": unpinned}), patch("sys.stdout", io.StringIO()):
            root, key = realdata.build("taco", path, pin, self.outer / out, **kw)
        return list(realdata.load(root, key)), json.loads((root / "manifest.json").read_bytes())

    def test_registry_pin_is_enforced(self):
        path, pin = self.archive(coco_members())
        with self.assertRaisesRegex(ValueError, "registry pin"):
            realdata.build("taco", path, pin, self.outer / "pinned")
        self.assertFalse((self.outer / "pinned").exists())

    def test_license_filter_keeps_explicit_licenses_and_counts(self):
        rows, manifest = self.run_taco("taco")
        licenses = manifest["notes"]["licenses"]
        self.assertEqual(licenses["kept"], {"CC": 2, "CC BY 4.0": 1, ODBL: 4})
        self.assertEqual(licenses["dropped"], {"All rights reserved": 1, "none": 2})
        self.assertEqual(len(rows), 7)
        self.assertTrue(all(r["license"] in ("CC", "CC BY 4.0", ODBL) for r in rows))
        everything, manifest = self.run_taco("all", taco_all=True)
        self.assertEqual(len(everything), 10)
        self.assertEqual(manifest["notes"]["licenses"]["dropped"], {})

    def test_allow_list_skips_and_counts_everything_else(self):
        _, manifest = self.run_taco("taco")
        skipped = manifest["archive"]["skipped"]
        for reason in ("hidden", "outside_allow_list", "appledouble"):
            self.assertEqual(
                skipped[reason], sum(v == reason for v in TACO_JUNK.values()), reason
            )
        data = self.outer / "taco" / "data"
        extracted = sorted(p.relative_to(data).as_posix() for p in data.rglob("*") if p.is_file())
        self.assertEqual(len(extracted), 11)
        self.assertIn("TACO/data/annotations.json", extracted)
        self.assertTrue(all(p.lower().endswith((".jpg", ".json")) for p in extracted))
        # The decoy per-batch subset stays in the archive.
        self.assertFalse((data / "TACO" / "data" / "batch_1" / "annotations.json").exists())
        self.assertFalse((data / "TACO" / "detector").exists())
        self.assertFalse((data / "TACO" / ".git").exists())

    def test_coco_boxes_groups_split_and_food_waste(self):
        rows, manifest = self.run_taco("taco")
        first = next(r for r in rows if r["path"].endswith("000001.jpg"))
        boxes = sorted((o["box"], o["mask_derived"]) for o in first["objects"])
        self.assertEqual(boxes, [([12.0, 11.0, 40.0, 30.0], True), ([50.0, 40.0, 56.0, 45.0], False)])
        self.assertEqual(first["objects"][0]["class"], "litter")
        self.assertEqual(first["objects"][0]["source_class"], "Bottle cap")
        self.assertEqual(first["present"], {"litter": True, "liquid_stain": "unknown"})
        self.assertEqual(first["group"], "taco:batch_1")
        self.assertEqual(first["orientation"], "exif")
        food = next(r for r in rows if r["path"].endswith("000003.jpg"))
        self.assertEqual([(o["class"], o["source_class"]) for o in food["objects"]], [("litter", "Food waste")])
        # TACO has no negatives: no class is ever known absent, nothing is clean.
        for r in rows:
            self.assertNotIn(False, r["present"].values())
            self.assertIsNot(r["clean"], True)
            self.assertEqual(r["present"]["liquid_stain"], "unknown")
        self.assertTrue(any(r["path"].endswith(".JPG") for r in rows))
        owners = {}
        for r in rows:
            self.assertEqual(owners.setdefault(r["group"], r["split"]), r["split"])
        self.assertEqual(set(owners.values()), {"train", "tune", "test"})
        self.assertEqual(manifest["splits"]["unit"], "batch folder")
        self.assertEqual(realdata.image(first).shape, (H, W, 3))

    def test_scene_tags_and_indoor_filter(self):
        rows, manifest = self.run_taco("taco")
        tags = {Path(r["path"]).stem: r["scene_tags"] for r in rows}
        self.assertEqual(tags["000001"], ["Indoor, Man-made", "Pavement"])
        self.assertEqual(tags["000003"], ["unknown"])  # undefined scene id 7
        self.assertEqual(tags["000005"], ["Indoor, Man-made", "Vegetation"])
        self.assertEqual(tags["000006"], [])
        self.assertEqual(manifest["notes"]["scene_undefined_ids"], 1)
        indoor, manifest = self.run_taco("indoor", taco_scene="indoor")
        self.assertEqual(
            sorted(Path(r["path"]).stem for r in indoor), ["000001", "000005", "000007"]
        )
        self.assertEqual(manifest["notes"]["scene_filter_dropped"], 4)
        self.assertEqual(manifest["options"]["taco_scene"], "indoor")


class Decode(Temp):
    def test_header_size_without_decoding(self):
        self.assertEqual(realdata.header_size(jpeg(1)), (W, H))
        self.assertEqual(realdata.header_size(png(picture(1))), (W, H))
        self.assertEqual(realdata.header_size(big_jpeg()), (6000, 4000))
        self.assertIsNone(realdata.header_size(b"\xff\xd8garbage\xff\xd9"))

    def test_oversize_taco_image_is_skipped_and_counted(self):
        members = coco_members()
        members["TACO/data/batch_5/000008.jpg"] = big_jpeg()
        with patch.object(realdata.cv, "imdecode", wraps=realdata.cv.imdecode) as spy:
            rows, manifest = TACO.run_taco(self, "big", members)
        self.assertEqual(manifest["notes"]["oversize_skipped"], 1)
        self.assertEqual(len(rows), 6)
        self.assertFalse(any(r["path"].endswith("000008.jpg") for r in rows))
        self.assertTrue(all(len(c.args[0]) != len(big_jpeg()) for c in spy.call_args_list))

    def test_undecodable_image_is_refused_naming_the_file(self):
        members = coco_members()
        members["TACO/data/batch_2/000003.jpg"] = b"\xff\xd8garbage\xff\xd9"
        path, pin = self.archive(members)
        unpinned = registry.SOURCES["taco"]._replace(sha256="")
        argv = ["build", "--source", "taco", "--archive", str(path), "--sha256", pin]
        with patch.dict(registry.SOURCES, {"taco": unpinned}), patch(
            "sys.stderr", io.StringIO()
        ) as err:
            code = realdata.main(argv + ["--out", str(self.outer / "bad")])
        self.assertEqual(code, 1)
        self.assertIn("refused: undecodable image", err.getvalue())
        self.assertIn("batch_2/000003.jpg", err.getvalue())

    def test_oversize_hd10k_frame_is_refused(self):
        members = hd10k_members()
        key = next(k for k in members if "/test/images/" in k)
        members[key] = big_jpeg()
        with self.assertRaisesRegex(ValueError, "exceeds the decode cap"):
            self.build_hd10k(members, out="big")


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
