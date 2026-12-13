"""Audited intake of public real images: fetch, safe extraction, honest labels, group splits.

    realdata.py sources
    realdata.py fetch --source ID --out DIR [--allow-unlicensed hd10k]
    realdata.py build --source ID --archive F --sha256 PIN --out DIR [...]
    realdata.py pack --pack DIR --sha256 PIN --out DIR

Only `fetch` touches the network, and only registry URLs. Nothing inside an
archive is executed or imported. See DATASETS.md for the manifest schema.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import stat
import sys
import unicodedata
import urllib.request
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlencode, urljoin, urlsplit

import family_pack
import realdata_sources as registry
from localio import MB, cv, np, regular
from review_packet import checked, output, parse

VERSION = "real-1"
SPLITS = ("train", "tune", "test")
REAL_CLASSES = ("litter", "liquid_stain")
PACK_CLASSES = ("loose", "mark")
SCALES = (416, 640)
IMAGES = (".jpg", ".jpeg", ".png")
EXTRACT = (*IMAGES, ".txt", ".json")
MAX_ARCHIVE = 8 * 1024 * MB
MAX_MEMBERS = 200_000
MAX_MEMBER = 256 * MB
MAX_TOTAL = 16 * 1024 * MB
MAX_IMAGE = 64 * MB
MAX_LABEL = MB
MAX_COCO = 256 * MB
CHUNK = MB
THUMB = (32, 20)
AGENT = "offline-vision-fetch"
HEX = re.compile(r"[0-9a-f]{64}")
HD10K_NAME = re.compile(
    r"(?P<rec>(?P<date>\d{4}-\d{1,2}-\d{1,2})-\d{1,2}-\d{1,2}-\d{1,2})"
    r"_(?P<chunk>\d+)-(?P<ns>\d{19})(?:_keyframe)?"
)
ROW_KEYS = {
    "id",
    "source",
    "group",
    "sequence",
    "frame",
    "time_s",
    "split",
    "path",
    "sha256",
    "bytes",
    "width",
    "height",
    "orientation",
    "license",
    "objects",
    "ignore",
    "present",
    "clean",
    "scene_tags",
}
OBJECT_KEYS = {"class", "box", "area", "bin", "mask_derived", "source_class"}
SOURCES = ("realdata", "realdata_sources", "localio", "review_packet", "family_pack")


def fail(message):
    raise ValueError(message)


# ---------------------------------------------------------------- fetch


class Redirects(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to a host listed for the same registry entry."""

    def __init__(self, source):
        self.source = source

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        registry.check_url(self.source, urljoin(req.full_url, newurl))
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def opener_for(source):
    return urllib.request.build_opener(Redirects(source))


class DriveForm(HTMLParser):
    """Google Drive's virus-scan notice for a large public file. Not a sign-in."""

    FIELDS = ("id", "export", "confirm", "uuid", "at")

    def __init__(self):
        super().__init__()
        self.action = None
        self.fields = {}
        self.inside = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "form" and a.get("id") == "download-form":
            self.action, self.inside = a.get("action"), True
        elif tag == "input" and self.inside and a.get("type") == "hidden":
            if a.get("name") in self.FIELDS:
                self.fields[a["name"]] = a.get("value") or ""

    def handle_endtag(self, tag):
        if tag == "form":
            self.inside = False


def drive_confirm(source, page, base):
    form = DriveForm()
    form.feed(page.decode("utf8", "replace"))
    if not source.drive_id or not form.action:
        fail("the server sent a web page instead of the archive; nothing kept")
    action = registry.check_url(source, urljoin(base, form.action))
    if form.fields.get("id") != source.drive_id:
        fail("the Drive confirmation names a different file")
    return urljoin(action, urlsplit(action).path) + "?" + urlencode(form.fields)


def stream(response, target, limit):
    length = response.headers.get("Content-Length")
    if length and (not length.isdigit() or int(length) > limit):
        fail(f"declared size {length} exceeds the registry size {limit}")
    sha, md5, total = hashlib.sha256(), hashlib.md5(usedforsecurity=False), 0
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as f:
        while chunk := response.read(CHUNK):
            total += len(chunk)
            if total > limit:
                fail(f"download exceeds the registry size {limit}")
            sha.update(chunk)
            md5.update(chunk)
            f.write(chunk)
    return total, md5.hexdigest(), sha.hexdigest()


def fetch(source_id, out, allow_unlicensed=(), opener=None):
    """Download one registry archive into a fresh 0700 directory and verify it."""
    source = registry.get(source_id, allow_unlicensed)
    opener = opener or opener_for(source)
    url = registry.check_url(source, source.url)
    with output(out) as root:
        target = root / source.filename
        for attempt in range(2):
            request = urllib.request.Request(url, headers={"User-Agent": AGENT})
            with opener.open(request, timeout=60) as response:
                final = registry.check_url(source, response.geturl())
                kind = response.headers.get("Content-Type", "")
                if kind.split(";")[0].strip().lower() == "text/html":
                    if attempt:
                        fail("the server sent a second web page; nothing kept")
                    url = drive_confirm(source, response.read(MB), final)
                    continue
                total, md5, sha = stream(response, target, source.size)
                break
        else:
            fail("no archive received")
        if total != source.size:
            fail(f"size {total} differs from the registry size {source.size}")
        if source.md5 and md5 != source.md5:
            fail("MD5 differs from the published value")
        if source.sha256 and sha != source.sha256:
            fail("SHA-256 differs from the registry pin")
        info = {
            "version": VERSION,
            "source": source.id,
            "license": source.license,
            "url": source.url,
            "final_host": urlsplit(final).hostname,
            "file": source.filename,
            "bytes": total,
            "md5": md5,
            "sha256": sha,
            "fetched": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        (root / "fetch.json").write_text(json.dumps(info, indent=2, sort_keys=True))
    print(f"SHA-256 {sha}  {target}")
    print("Retain this SHA-256 separately; pass it to build as --sha256.")
    return root / source.filename, info


# ---------------------------------------------------------------- extract


def member_parts(info):
    name = info.filename
    if (
        not name
        or "\\" in name
        or "\x00" in name
        or ":" in name
        or name.startswith("/")
        or name.startswith("~")
    ):
        fail(f"absolute or unsafe member path: {name!r}")
    parts = name[:-1].split("/") if name.endswith("/") else name.split("/")
    if any(p in ("", ".", "..") for p in parts):
        fail(f"relative traversal in member path: {name!r}")
    return parts


def allow_hd10k(parts):
    """Only files under train/ or test/, at the root or under one top folder."""
    return any(len(parts) > i + 1 and parts[i] in ("train", "test") for i in (0, 1))


def allow_taco(parts):
    """Only TACO/data images and the top-level TACO/data/annotations.json."""
    for i in (0, 1):
        if len(parts) > i + 1 and parts[i] == "data":
            rest = parts[i + 1 :]
            return rest == ["annotations.json"] or (
                len(rest) > 1 and os.path.splitext(rest[-1])[1].lower() in IMAGES
            )
    return False


ALLOW = {"hd10k": allow_hd10k, "taco": allow_taco}


def plan(infos, allow=allow_hd10k):
    """Check every member before anything is written; return members to extract."""
    if len(infos) > MAX_MEMBERS:
        fail(f"{len(infos)} members exceed the limit {MAX_MEMBERS}")
    seen, keep, skipped, total = set(), [], Counter(), 0
    for info in infos:
        parts = member_parts(info)
        kind = stat.S_IFMT(info.external_attr >> 16)
        if kind == stat.S_IFLNK:
            fail(f"symlink member: {info.filename!r}")
        if kind not in (0, stat.S_IFREG, stat.S_IFDIR):
            fail(f"special file member: {info.filename!r}")
        if info.flag_bits & 0x1:
            fail(f"encrypted member: {info.filename!r}")
        key = unicodedata.normalize("NFC", "/".join(parts)).casefold()
        if key in seen:
            fail(f"duplicate member: {info.filename!r}")
        seen.add(key)
        if info.is_dir() or kind == stat.S_IFDIR:
            continue
        if info.file_size > MAX_MEMBER:
            fail(f"oversize member: {info.filename!r}")
        total += info.file_size
        if total > MAX_TOTAL:
            fail(f"archive expands beyond {MAX_TOTAL} bytes")
        if "__MACOSX" in parts or parts[-1].startswith("._"):
            skipped["appledouble"] += 1
        elif any(p.startswith(".") for p in parts):
            skipped["hidden"] += 1
        elif not allow(parts):
            skipped["outside_allow_list"] += 1
        elif os.path.splitext(parts[-1])[1].lower() not in EXTRACT:
            skipped[os.path.splitext(parts[-1])[1].lower() or "none"] += 1
        else:
            keep.append((info, parts))
    return keep, skipped


def write_member(archive, info, parts, dest):
    folder = dest
    for p in parts[:-1]:
        folder = folder / p
        try:
            folder.mkdir(mode=0o700)
        except FileExistsError:
            if folder.is_symlink() or not folder.is_dir():
                fail(f"path conflict at {info.filename!r}")
    target = folder / parts[-1]
    if os.path.commonpath([dest, target.resolve(strict=False)]) != str(dest):
        fail(f"member escapes the output: {info.filename!r}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    count = 0
    with os.fdopen(os.open(target, flags, 0o600), "wb") as w, archive.open(info) as r:
        while chunk := r.read(CHUNK):
            count += len(chunk)
            if count > info.file_size or count > MAX_MEMBER:
                fail(f"member larger than declared: {info.filename!r}")
            w.write(chunk)
    if count != info.file_size:
        fail(f"member shorter than declared: {info.filename!r}")


def extract(archive, pin, dest, allow=allow_hd10k):
    """Verify the archive pin, then extract safe members into the fresh `dest`."""
    if not HEX.fullmatch(pin or ""):
        fail("--sha256 must be 64 lowercase hex digits")
    path = checked(archive)
    with regular(path, MAX_ARCHIVE) as f:
        if os.fstat(f.fileno()).st_nlink != 1:
            fail("aliased archive")
        h, size = hashlib.sha256(), 0
        while chunk := f.read(CHUNK):
            h.update(chunk)
            size += len(chunk)
        if h.hexdigest() != pin:
            fail("archive SHA-256 does not match the pin; nothing extracted")
        f.seek(0)
        with zipfile.ZipFile(f) as z:
            keep, skipped = plan(z.infolist(), allow)
            dest = Path(os.path.realpath(dest))
            for info, parts in keep:
                write_member(z, info, parts, dest)
    return {"sha256": pin, "bytes": size, "extracted": len(keep), "skipped": skipped}


# ---------------------------------------------------------------- labels


def bin_of(area):
    return "<64" if area < 64 else "64-255" if area < 256 else ">=256"


def make_object(cls, box, width, height, mask_derived, source_class):
    left, top, right, bottom = (round(float(v), 3) for v in box)
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        fail(f"box outside the image: {box}")
    native = (right - left) * (bottom - top)
    area = {"native": round(native, 3)}
    for s in SCALES:
        area[str(s)] = round(native * (s / max(width, height)) ** 2, 3)
    return {
        "class": cls,
        "box": [left, top, right, bottom],
        "area": area,
        "bin": {str(s): bin_of(area[str(s)]) for s in SCALES},
        "mask_derived": mask_derived,
        "source_class": source_class,
    }


def clip_box(box, width, height, where):
    left, top, right, bottom = box
    left, top = max(0.0, left), max(0.0, top)
    right, bottom = min(float(width), right), min(float(height), bottom)
    if not (right > left and bottom > top):
        fail(f"empty box after clipping in {where}")
    return left, top, right, bottom


def read_bytes(path, limit):
    with regular(path, limit) as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        fail(f"file too large: {path}")
    return data


def yolo_boxes(path, width, height, rel):
    objects = []
    text = read_bytes(path, MAX_LABEL).decode("ascii") if path.stat().st_size else ""
    for n, line in enumerate(text.splitlines(), 1):
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        try:
            cls, cx, cy, w, h = fields
            cls = int(float(cls))
            cx, cy, w, h = (float(v) for v in (cx, cy, w, h))
        except ValueError:
            fail(f"{rel}:{n}: expected 'cls cx cy w h'")
        if not all(math.isfinite(v) for v in (cx, cy, w, h)):
            fail(f"{rel}:{n}: non-finite value")
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1.01 and 0 < h <= 1.01):
            fail(f"{rel}:{n}: box outside normalized range")
        box = (
            (cx - w / 2) * width,
            (cy - h / 2) * height,
            (cx + w / 2) * width,
            (cy + h / 2) * height,
        )
        box = clip_box(box, width, height, f"{rel}:{n}")
        objects.append(
            make_object("litter", box, width, height, False, f"solid_dirts:{cls}")
        )
    return objects


def liquid_boxes(path, width, height, rel, notes):
    """Objects for R >= 128 components and ignore boxes for their soft edges.

    Accepted masks: RGB with G = B = 0 everywhere, or all-zero single-channel
    (an empty mask). Each 8-connected component of R > 0 yields one object
    box around its R >= 128 pixels and, when it has 0 < R < 128 pixels, one
    ignore box around the whole component. A soft-only component is ignored.
    """
    mask = decode(read_bytes(path, MAX_IMAGE), cv.IMREAD_UNCHANGED, f"{rel} (liquid mask)")
    if mask.dtype != np.uint8:
        fail(f"{rel}: 8-bit mask required")
    if mask.shape[:2] != (height, width):
        fail(f"{rel}: mask size differs from its image")
    if mask.ndim == 2 or (mask.ndim == 3 and mask.shape[2] == 1):
        if mask.any():
            fail(f"{rel}: nonzero single-channel liquid mask")
        notes["gray_empty_masks"] += 1
        return [], []
    if mask.ndim != 3 or mask.shape[2] != 3:
        fail(f"{rel}: liquid mask must be RGB (RGBA refused)")
    b, g, r = mask[..., 0], mask[..., 1], mask[..., 2]
    if b.any() or g.any():
        fail(f"{rel}: mask colours other than red (G and B must be 0)")
    hard = r >= 128
    soft = (r > 0) & ~hard
    if soft.any():
        notes["soft_edge_masks"] += 1
    count, ids = cv.connectedComponents((r > 0).astype(np.uint8), connectivity=8)
    objects, ignore = [], []
    for k in range(1, count):
        part = ids == k
        for pixels, target in ((part & hard, objects), (part & soft, ignore)):
            if not pixels.any():
                continue
            box_of = part if target is ignore else pixels
            ys, xs = np.nonzero(box_of)
            box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            if target is objects:
                objects.append(
                    make_object("liquid_stain", box, width, height, True, "liquid_dirts")
                )
            else:
                ignore.append({"class": "liquid_stain", "box": [float(v) for v in box]})
    return objects, ignore


def present_from(objects, classes, known):
    """known: classes whose absence is established when no object of it exists."""
    found = {o["class"] for o in objects}
    return {
        c: True if c in found else False if c in known else "unknown" for c in classes
    }


def clean_from(present):
    values = list(present.values())
    if any(v is True for v in values):
        return False
    if all(v is False for v in values):
        return True
    return "unknown"


# ---------------------------------------------------------------- images


MAX_PIXELS = int(os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"])  # set by localio
MAX_SIDE = int(os.environ["OPENCV_IO_MAX_IMAGE_WIDTH"])
SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


class Oversize(ValueError):
    pass


def header_size(data):
    """(width, height) from a JPEG SOF or PNG IHDR header, without decoding."""
    if data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if data[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            return None
        marker = data[i + 1]
        if marker == 0xFF:
            i += 1
            continue
        if marker == 0x01 or 0xD0 <= marker <= 0xD8:
            i += 2
            continue
        if marker in (0xD9, 0xDA):
            return None
        length = int.from_bytes(data[i + 2 : i + 4], "big")
        if marker in SOF and i + 9 <= len(data):
            h = int.from_bytes(data[i + 5 : i + 7], "big")
            w = int.from_bytes(data[i + 7 : i + 9], "big")
            return w, h
        if length < 2:
            return None
        i += 2 + length
    return None


def decode(data, flags, name):
    """Decode within localio's OpenCV caps; refuse cleanly, naming the file."""
    size = header_size(data)
    if size is None or 0 in size:
        fail(f"undecodable image (no JPEG or PNG size header): {name}")
    w, h = size
    if w * h > MAX_PIXELS or max(w, h) > MAX_SIDE:
        raise Oversize(f"image of {w}x{h} exceeds the decode cap: {name}")
    try:
        image = cv.imdecode(np.frombuffer(data, np.uint8), flags)
    except cv.error:
        image = None
    if image is None:
        fail(f"undecodable image: {name}")
    return image


def describe(path, rel_root, orientation):
    """SHA-256, size, native dimensions and a 32x20 thumbnail of one image file."""
    data = read_bytes(path, MAX_IMAGE)
    flags = cv.IMREAD_COLOR
    if orientation == "stored":
        flags |= cv.IMREAD_IGNORE_ORIENTATION
    image = decode(data, flags, path.relative_to(rel_root).as_posix())
    if image.ndim != 3:
        fail(f"undecodable image: {path.relative_to(rel_root)}")
    h, w = image.shape[:2]
    return {
        "path": path.relative_to(rel_root).as_posix(),
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "width": w,
        "height": h,
        "orientation": orientation,
    }, cv.resize(image, THUMB, interpolation=cv.INTER_AREA)


def natural(name):
    return [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.split(r"(\d+)", name)]


def visible(folder):
    return sorted(
        (p for p in folder.iterdir() if not p.name.startswith(".")),
        key=lambda p: natural(p.name),
    )


def expect_dirs(folder, allowed, what):
    found = {p.name: p for p in visible(folder) if p.is_dir()}
    unknown = sorted(set(found) - set(allowed))
    if unknown:
        fail(f"unknown HD10K layout: {what} has {unknown}; expected {sorted(allowed)}")
    return found


def scenes(folder, what):
    if not folder.is_dir():
        return {}
    found = {}
    for p in visible(folder):
        if not p.is_dir() or not re.fullmatch(r"scene_\d+", p.name):
            if p.is_dir():
                fail(f"unknown HD10K layout: {what}/{p.name} is not scene_N")
            continue
        found[p.name] = p
    return found


def files_by_stem(folder, extensions, what):
    out = {}
    if not folder or not folder.is_dir():
        return out
    for p in visible(folder):
        if p.is_file() and p.suffix.lower() in extensions:
            if p.stem in out:
                fail(f"two files share the name {p.stem} in {what}")
            out[p.stem] = p
    return out


# ---------------------------------------------------------------- HD10K


def hd10k_root(data):
    candidates = []
    for d in [data, *visible(data)]:
        if d.is_dir() and (
            (d / "train" / "solid_dirts").is_dir()
            or (d / "train" / "liquid_dirts").is_dir()
            or (d / "test" / "images").is_dir()
        ):
            candidates.append(d)
    if len(candidates) != 1:
        top = [p.name for p in visible(data)][:20]
        fail(
            "unknown HD10K layout: expected train/solid_dirts, train/liquid_dirts "
            f"or test/images at the archive root or under one folder; found {top}"
        )
    return candidates[0]


def hd10k_frames(root, data, notes, empty_masks_negative=False):
    """Yield (split_pool, row-without-split, thumb) for every HD10K image."""
    expect_dirs(root, ("train", "test"), "the dataset root")
    plans = []
    train = root / "train"
    if train.is_dir():
        kinds = expect_dirs(train, ("solid_dirts", "liquid_dirts"), "train")
        if "solid_dirts" in kinds:
            expect_dirs(kinds["solid_dirts"], ("images", "solid_dirts_bboxes"), "train/solid_dirts")
            plans.append(("train", "solid", kinds["solid_dirts"], "solid_dirts_bboxes", None))
        if "liquid_dirts" in kinds:
            expect_dirs(kinds["liquid_dirts"], ("images", "liquid_dirts_masks"), "train/liquid_dirts")
            plans.append(("train", "liquid", kinds["liquid_dirts"], None, "liquid_dirts_masks"))
    test = root / "test"
    if test.is_dir():
        expect_dirs(test, ("images", "liquid_dirts_masks", "solid_dirts_bboxes", "tfs"), "test")
        plans.append(("test", "both", test, "solid_dirts_bboxes", "liquid_dirts_masks"))
    if not plans:
        fail("unknown HD10K layout: no train or test folders")
    for pool, kind, base, box_dir, mask_dir in plans:
        where = base.relative_to(root).as_posix()
        image_scenes = scenes(base / "images", where + "/images")
        label_scenes = {}
        for sub in (box_dir, mask_dir):
            if sub:
                label_scenes[sub] = scenes(base / sub, f"{where}/{sub}")
                extra = sorted(set(label_scenes[sub]) - set(image_scenes))
                if extra:
                    fail(f"{where}/{sub} has scenes without images: {extra}")
        for scene, folder in image_scenes.items():
            images = files_by_stem(folder, IMAGES, f"{where}/images/{scene}")
            boxes = files_by_stem(
                label_scenes.get(box_dir, {}).get(scene), (".txt",), f"{where}/{box_dir}/{scene}"
            )
            masks = files_by_stem(
                label_scenes.get(mask_dir, {}).get(scene), (".png",), f"{where}/{mask_dir}/{scene}"
            )
            for labels, name in ((boxes, box_dir), (masks, mask_dir)):
                orphans = set(labels) - set(images)
                notes["orphan_labels"] += len(orphans)
                if labels and len(orphans) == len(labels):
                    fail(f"{where}/{name}/{scene}: no label name matches an image name")
            for stem, path in images.items():
                m = HD10K_NAME.fullmatch(stem)
                if not m:
                    fail(
                        f"unknown HD10K filename {path.name!r}: expected "
                        "<recording>_<chunk>-<19-digit ns>_keyframe"
                    )
                info, thumb = describe(path, data, "stored")
                rel = info["path"]
                w, h = info["width"], info["height"]
                objects, ignore = [], []
                if stem in boxes:
                    objects += yolo_boxes(boxes[stem], w, h, rel)
                if stem in masks:
                    found, ignore = liquid_boxes(masks[stem], w, h, rel, notes)
                    objects += found
                if kind == "both":
                    # Test scenes are labelled frame by frame: a missing or
                    # empty label means the class is absent.
                    known = set(REAL_CLASSES)
                    if stem not in boxes or stem not in masks:
                        notes["test_frames_missing_a_label_file"] += 1
                elif (
                    empty_masks_negative
                    and kind == "liquid"
                    and stem in masks
                    and not objects
                    and not ignore
                ):
                    # Opt-in v2: a verified all-zero liquid mask (no objects
                    # and no soft edges) explicitly marks liquid_stain absent
                    # while keeping litter unknown.
                    known = {"liquid_stain"}
                    notes["empty_liquid_mask_negatives"] += 1
                else:
                    # A train key-frame without labels is unknown, never clean,
                    # and the other class was never annotated.
                    known = set()
                # Soft mask edges are uncertain, never evidence of absence.
                known -= {o["class"] for o in ignore}
                present = present_from(objects, REAL_CLASSES, known)
                yield pool, m, {
                    "id": f"hd10k:{rel}",
                    "source": "hd10k",
                    "group": f"hd10k:{m['rec']}",
                    "sequence": f"hd10k:{m['rec']}_{m['chunk']}" if pool == "test" else None,
                    "frame": None,
                    "time_s": None,
                    **info,
                    "license": registry.SOURCES["hd10k"].license,
                    "objects": objects,
                    "ignore": ignore,
                    "present": present,
                    "clean": clean_from(present),
                    "scene_tags": [],
                }, thumb


def parse_hd10k(data, options, notes):
    root = hd10k_root(data)
    empty_masks_negative = bool(options.get("hd10k_empty_masks_negative", False))
    rows, thumbs, pools, ns, dates = [], [], [], [], {}
    for pool, match, row, thumb in hd10k_frames(
        root, data, notes, empty_masks_negative=empty_masks_negative
    ):
        rows.append(row)
        thumbs.append(thumb)
        pools.append(pool)
        ns.append(int(match["ns"]))
        dates[row["group"]] = match["date"]
    if not rows:
        fail("no HD10K images found")
    by_pool = defaultdict(set)
    for row, pool in zip(rows, pools):
        by_pool[pool].add(row["group"])
    shared = sorted(by_pool["train"] & by_pool["test"])
    if shared:
        fail(f"recordings in both upstream train and test: {shared[:5]}")
    # Order each fully labelled test sequence by its measured capture time.
    sequences = defaultdict(list)
    for i, row in enumerate(rows):
        if row["sequence"]:
            sequences[row["sequence"]].append(i)
    for members in sequences.values():
        members.sort(key=lambda i: ns[i])
        if len({ns[i] for i in members}) != len(members):
            fail(f"repeated capture time in {rows[members[0]]['sequence']}")
        for frame, i in enumerate(members):
            rows[i]["frame"] = frame
            rows[i]["time_s"] = round((ns[i] - ns[members[0]]) / 1e9, 6)
    # Tune takes whole recordings, stratified per class, so per-class tune
    # thresholds exist for both litter and liquid. Upstream test stays test.
    counts = {c: Counter() for c in REAL_CLASSES}
    for row, pool in zip(rows, pools):
        if pool == "train":
            for o in row["objects"]:
                counts[o["class"]][row["group"]] += 1
    tune = stratified(counts, options["seed"], options["tune_fraction"])
    shares = tune_shares(counts, tune)
    if options["tune_fraction"] > 0:
        check_shares(shares)
    split_of = {
        group: "test" if group in by_pool["test"] else "tune" if group in tune else "train"
        for group in dates
    }
    for row in rows:
        row["split"] = split_of[row["group"]]
    assignment = {
        "unit": "recording, stratified per class by object share (train pool); upstream test stays test",
        "tune_recordings": sorted(tune, key=natural),
        "carriers": {c: len(n) for c, n in counts.items()},
        "tune_carriers": {c: len(set(n) & tune) for c, n in counts.items()},
        "tune_share": shares,
        "tune_dates": sorted({dates[g] for g in tune}, key=natural),
        "test_dates": sorted({dates[g] for g in by_pool["test"]}, key=natural),
        "tune_note": TUNE_NOTE,
    }
    return rows, thumbs, assignment


TUNE_NOTE = (
    "Train and tune share recording dates, and same-day recordings can share a "
    "venue, so tune may be optimistic. Tune only chooses thresholds. The test "
    "split is the separate upstream test recordings."
)


MIN_TRAIN_SHARE = 0.6
EXHAUSTIVE = 14


def stratified(counts, seed, fraction):
    """Whole recordings whose share of each class's train-pool objects is closest to `fraction`.

    Classes with the fewest carrier recordings choose first; recordings already
    chosen for another class count toward the share. Small carrier sets are
    searched exhaustively, larger ones greedily, and equal distances break by
    a seeded order. Each class keeps at least one carrier in train.
    """
    tune = set()
    if fraction <= 0:
        return tune
    order = sorted(counts, key=lambda c: (len(counts[c]), REAL_CLASSES.index(c)))
    for k, cls in enumerate(order):
        per = counts[cls]
        if len(per) < 2:
            continue
        total = sum(per.values())
        target = fraction * total
        forced = sum(n for g, n in per.items() if g in tune)
        free = sorted((g for g in per if g not in tune), key=natural)
        rng = random.Random(seed * 1009 + k)
        rng.shuffle(free)

        def distance(chosen):
            return abs(forced + sum(per[g] for g in chosen) - target)

        def allowed(chosen):
            n = forced + sum(per[g] for g in chosen)
            return 0 < n < total

        if len(free) <= EXHAUSTIVE:
            masks = list(range(1 << len(free)))
            rng.shuffle(masks)
            best = None
            for mask in masks:
                chosen = [g for i, g in enumerate(free) if mask >> i & 1]
                if allowed(chosen) and (best is None or distance(chosen) < distance(best)):
                    best = chosen
        else:
            best = []
            for g in sorted(free, key=lambda g: -per[g]):  # stable: seeded among equals
                if distance(best + [g]) < distance(best) and allowed(best + [g]):
                    best.append(g)
            if not allowed(best):
                best = [min(free, key=lambda g: (distance([g]) if allowed([g]) else math.inf))]
        tune |= set(best or ())
    return tune


def tune_shares(counts, tune):
    return {
        c: round(sum(n for g, n in per.items() if g in tune) / sum(per.values()), 4)
        if per
        else None
        for c, per in counts.items()
    }


def check_shares(shares):
    """Each class keeps >= 60% of its train-pool objects in train and has some in tune."""
    for cls, share in shares.items():
        if share is None:
            continue
        if share == 0:
            fail(f"tune has no {cls} object; per-class thresholds impossible")
        if 1 - share < MIN_TRAIN_SHARE:
            fail(
                f"train keeps only {1 - share:.0%} of {cls} objects "
                f"(minimum {MIN_TRAIN_SHARE:.0%}); tune would starve the fit"
            )


def check_tune(rows, classes):
    """Tune must hold an object of every class that train holds."""
    have = {
        split: {o["class"] for r in rows if r["split"] == split for o in r["objects"]}
        for split in ("train", "tune")
    }
    missing = sorted(have["train"] - have["tune"], key=classes.index)
    if missing:
        fail(f"tune has no {', '.join(missing)} object; per-class thresholds impossible")


def choose(units, seed, fraction, exclude=()):
    """Seeded choice of round(fraction * n) units, at least one when two or more remain."""
    pool = [u for u in units if u not in exclude]
    if len(pool) < 2 or fraction <= 0:
        return set()
    order = list(pool)
    random.Random(seed).shuffle(order)
    count = min(len(pool) - 1, max(1, round(fraction * len(pool))))
    return set(order[:count])


# ---------------------------------------------------------------- TACO


EXPLICIT = re.compile(r"\bodbl\b|\bcc\b|creative\s*commons|creativecommons", re.I)
INDOOR = "indoor, man-made"


def taco_license(img, licenses):
    """TACO stores a per-image license string; COCO stores an id into `licenses`."""
    value = img.get("license")
    if isinstance(value, str):
        value = value.strip()
        return (value, bool(EXPLICIT.search(value))) if value else ("none", False)
    entry = licenses.get(value) if type(value) is int else None
    if not entry:
        return "none", False
    text = " ".join(str(entry.get(k) or "") for k in ("name", "url"))
    return str(entry.get("name") or entry.get("url") or "unnamed"), bool(EXPLICIT.search(text))


def taco_scenes(doc, notes):
    """Scene tags per image id. Undefined scene ids become "unknown"."""
    names = {
        c.get("id"): str(c.get("name"))
        for c in doc.get("scene_categories") or []
        if isinstance(c, dict)
    }
    tags = defaultdict(set)
    for entry in doc.get("scene_annotations") or []:
        if not isinstance(entry, dict):
            continue
        ids = entry.get("background_ids", entry.get("scene_id", entry.get("category_id")))
        for i in ids if isinstance(ids, list) else [ids]:
            if i not in names:
                notes["scene_undefined_ids"] += 1
            tags[entry.get("image_id")].add(names.get(i, "unknown"))
    return tags


def safe_relative(name, where):
    if (
        not isinstance(name, str)
        or not name
        or name.startswith(("/", "~"))
        or "\\" in name
        or ":" in name
        or any(p in ("", ".", "..") for p in name.split("/"))
    ):
        fail(f"unsafe file name in {where}: {name!r}")
    return name.split("/")


def taco_box(ann, width, height, where):
    seg = ann.get("segmentation")
    if isinstance(seg, list) and seg and all(isinstance(p, list) and len(p) >= 6 for p in seg):
        xs = [float(v) for p in seg for v in p[0::2]]
        ys = [float(v) for p in seg for v in p[1::2]]
        box, derived = (min(xs), min(ys), max(xs), max(ys)), True
    else:
        x, y, w, h = (float(v) for v in ann["bbox"])
        box, derived = (x, y, x + w, y + h), False
    if not all(math.isfinite(v) for v in box):
        fail(f"non-finite box in {where}")
    return clip_box(box, width, height, where), derived


def category_name(c):
    name, parent = str(c.get("name", "")), str(c.get("supercategory", ""))
    return name if parent in ("", name) else f"{parent}/{name}"


def parse_taco(data, options, notes):
    # Only the top-level data/annotations.json; per-batch subsets are never
    # extracted (allow_taco) and would be ignored here anyway.
    found = [
        p
        for p in (data / "data" / "annotations.json", *data.glob("*/data/annotations.json"))
        if p.is_file() and not p.is_symlink()
    ]
    if len(found) != 1:
        fail(f"expected one data/annotations.json at the archive root or under one folder, found {len(found)}")
    ann_path = found[0]
    base = ann_path.parent
    doc = parse(read_bytes(ann_path, MAX_COCO))
    if not isinstance(doc, dict) or not all(
        isinstance(doc.get(k), list) for k in ("images", "annotations", "categories")
    ):
        fail("annotations.json is not COCO-shaped")
    licenses = {l.get("id"): l for l in doc.get("licenses") or [] if isinstance(l, dict)}
    scenes_of = taco_scenes(doc, notes)
    categories = {
        c["id"]: category_name(c)
        for c in doc["categories"]
    }
    by_image = defaultdict(list)
    for ann in doc["annotations"]:
        by_image[ann["image_id"]].append(ann)
    kept, dropped = Counter(), Counter()
    rows, thumbs = [], []
    seen = set()
    for img in doc["images"]:
        if img["id"] in seen:
            fail(f"duplicate TACO image id {img['id']}")
        seen.add(img["id"])
        label, explicit = taco_license(img, licenses)
        if not (options["taco_all"] or explicit):
            dropped[label] += 1
            continue
        kept[label] += 1
        tags = sorted(scenes_of.get(img["id"], ()), key=str.casefold)
        if options["taco_scene"] == "indoor" and INDOOR not in {t.casefold() for t in tags}:
            notes["scene_filter_dropped"] += 1
            continue
        parts = safe_relative(img["file_name"], "annotations.json")
        path = base.joinpath(*parts)
        if not path.is_file() or path.is_symlink():
            notes["missing_images"] += 1
            continue
        # TACO annotations follow the EXIF-rotated image, as its own loader
        # does. The recorded width and height decide when they disagree.
        # Oversize images are skipped by header, never decoded. Any other
        # decode failure refuses the build, naming the file.
        try:
            info, thumb = describe(path, data, "exif")
            if (info["width"], info["height"]) != (img["width"], img["height"]):
                info, thumb = describe(path, data, "stored")
                notes["orientation_stored"] += 1
        except Oversize:
            notes["oversize_skipped"] += 1
            continue
        w, h = info["width"], info["height"]
        if (w, h) != (img["width"], img["height"]):
            notes["size_mismatch"] += 1
            continue
        objects = []
        for ann in by_image.get(img["id"], []):
            where = f"annotation {ann.get('id')}"
            box, derived = taco_box(ann, w, h, where)
            name = categories.get(ann["category_id"])
            if name is None:
                fail(f"unknown category in {where}")
            objects.append(make_object("litter", box, w, h, derived, name))
        # TACO has no clean or negative frames: no class is ever known absent.
        present = {
            "litter": True if objects else "unknown",
            "liquid_stain": "unknown",
        }
        batch = parts[0] if len(parts) > 1 else os.path.splitext(parts[0])[0]
        rows.append(
            {
                "id": f"taco:{info['path']}",
                "source": "taco",
                "group": f"taco:{batch}",
                "sequence": None,
                "frame": None,
                "time_s": None,
                **info,
                "license": label,
                "objects": objects,
                "ignore": [],
                "present": present,
                "clean": clean_from(present),
                "scene_tags": tags,
            }
        )
        thumbs.append(thumb)
    notes["licenses"] = {
        "filter": "all images (--taco-all)" if options["taco_all"] else "explicit ODbL or CC only",
        "scene_filter": options["taco_scene"],
        "kept": dict(sorted(kept.items())),
        "dropped": dict(sorted(dropped.items())),
    }
    if not rows:
        fail("no TACO image passed the license and scene filters")
    groups = sorted({r["group"] for r in rows}, key=natural)
    test = choose(groups, options["seed"], options["test_fraction"])
    tune = choose(groups, options["seed"] + 1, options["tune_fraction"], exclude=test)
    if len(groups) - len(test) - len(tune) < 1:
        tune = set()
    for row in rows:
        g = row["group"]
        row["split"] = "test" if g in test else "tune" if g in tune else "train"
    assignment = {
        "unit": "batch folder",
        **{s: sorted({r["group"] for r in rows if r["split"] == s}, key=natural) for s in SPLITS},
    }
    return rows, thumbs, assignment


PARSERS = {"hd10k": parse_hd10k, "taco": parse_taco}


# ---------------------------------------------------------------- checks


def screen(thumbs, splits):
    """family_pack rule: cross-split 32x20 RGB thumbnails with RMS <= 3 levels are hits."""
    if not len(thumbs):
        return [], 0
    stack = np.stack(thumbs).reshape(len(thumbs), -1)
    flat = stack.astype(np.float64)
    limit = flat.shape[1] * 9
    norms = (flat**2).sum(1)
    splits = np.array(splits)
    hits, pairs = [], 0
    for a, b in (("train", "tune"), ("train", "test"), ("tune", "test")):
        ia, ib = np.flatnonzero(splits == a), np.flatnonzero(splits == b)
        pairs += len(ia) * len(ib)
        if not len(ia) or not len(ib):
            continue
        for start in range(0, len(ia), 512):
            chunk = ia[start : start + 512]
            # Macs' BLAS can raise spurious FP warnings here. Any non-finite
            # or near value falls through to the exact integer check below.
            with np.errstate(all="ignore"):
                d = norms[chunk, None] + norms[None, ib] - 2 * flat[chunk] @ flat[ib].T
            for i, j in np.argwhere(~(d > limit + 64)):
                x, y = chunk[i], ib[j]
                diff = stack[x].astype(np.int64) - stack[y].astype(np.int64)
                if int((diff * diff).sum()) <= limit:
                    hits.append((int(x), int(y)))
    return hits, pairs


def check_rows(rows, classes):
    ids, owner = set(), {}
    for r in rows:
        if set(r) != ROW_KEYS:
            fail(f"row keys differ from the schema: {sorted(set(r) ^ ROW_KEYS)}")
        if r["id"] in ids:
            fail(f"duplicate row id {r['id']}")
        ids.add(r["id"])
        if r["split"] not in SPLITS or r["clean"] not in (True, False, "unknown"):
            fail(f"invalid split or clean in {r['id']}")
        if not HEX.fullmatch(r["sha256"]) or r["orientation"] not in ("stored", "exif"):
            fail(f"invalid digest or orientation in {r['id']}")
        safe_relative(r["path"], r["id"])
        for k in ("bytes", "width", "height"):
            if type(r[k]) is not int or r[k] <= 0:
                fail(f"invalid {k} in {r['id']}")
        if set(r["present"]) != set(classes) or any(
            v not in (True, False, "unknown") for v in r["present"].values()
        ):
            fail(f"invalid present in {r['id']}")
        if r["clean"] != clean_from(r["present"]):
            fail(f"clean disagrees with present in {r['id']}")
        if (r["sequence"] is None) != (r["frame"] is None) or (
            r["sequence"] is None
        ) != (r["time_s"] is None):
            fail(f"partial sequence fields in {r['id']}")
        for o in r["objects"]:
            if set(o) != OBJECT_KEYS or o["class"] not in classes:
                fail(f"invalid object in {r['id']}")
            if r["present"][o["class"]] is not True:
                fail(f"object class not marked present in {r['id']}")
            left, top, right, bottom = o["box"]
            if not (0 <= left < right <= r["width"] and 0 <= top < bottom <= r["height"]):
                fail(f"box outside the image in {r['id']}")
        if not isinstance(r["scene_tags"], list) or not all(
            isinstance(t, str) for t in r["scene_tags"]
        ):
            fail(f"invalid scene_tags in {r['id']}")
        for o in r["ignore"]:
            if set(o) != {"class", "box"} or o["class"] not in classes:
                fail(f"invalid ignore box in {r['id']}")
        for key in ("group", "sequence"):
            if r[key] is not None and owner.setdefault((key, r[key]), r["split"]) != r["split"]:
                fail(f"{key} {r[key]} appears in two splits")


def summarize(rows, classes):
    counts = {}
    for split in SPLITS:
        group = [r for r in rows if r["split"] == split]
        counts[split] = {
            "images": len(group),
            "groups": len({r["group"] for r in group}),
            "sequences": len({r["sequence"] for r in group if r["sequence"]}),
            "clean": {
                str(k): sum(r["clean"] == k and type(r["clean"]) == type(k) for r in group)
                for k in (True, False, "unknown")
            },
            "present": {
                c: {
                    str(k): sum(
                        r["present"][c] == k and type(r["present"][c]) == type(k)
                        for r in group
                    )
                    for k in (True, False, "unknown")
                }
                for c in classes
            },
            "objects": {
                c: {
                    "count": sum(o["class"] == c for r in group for o in r["objects"]),
                    "bins_640": dict(
                        Counter(
                            o["bin"]["640"]
                            for r in group
                            for o in r["objects"]
                            if o["class"] == c
                        )
                    ),
                }
                for c in classes
            },
        }
    return counts


def environment():
    return {
        "opencv": cv.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "sources": {
            name: hashlib.sha256(Path(__file__).with_name(name + ".py").read_bytes()).hexdigest()
            for name in SOURCES
        },
    }


def write_manifest(root, manifest):
    data = json.dumps(manifest, sort_keys=True, indent=1, allow_nan=False).encode()
    key = family_pack.save(root / "manifest.json", data)
    print(f"manifest SHA-256 {key}  {root / 'manifest.json'}")
    print("Retain this SHA-256 separately; readers pass it to realdata.load.")
    return key


# ---------------------------------------------------------------- build


def build(
    source_id,
    archive,
    pin,
    out,
    allow_unlicensed=(),
    taco_all=False,
    seed=0,
    tune_fraction=0.15,
    test_fraction=0.2,
    taco_scene="all",
    hd10k_empty_masks_negative=False,
):
    source = registry.get(source_id, allow_unlicensed)
    if source.id not in PARSERS:
        fail(f"no parser for {source.id}")
    if source.sha256 and pin != source.sha256:
        fail(f"--sha256 differs from the registry pin for {source.id}")
    if taco_scene not in ("all", "indoor"):
        fail("--taco-scene must be all or indoor")
    if not (0 <= tune_fraction < 1 and 0 <= test_fraction < 1):
        fail("fractions must be in [0, 1)")
    options = {
        "seed": seed,
        "tune_fraction": tune_fraction,
        "test_fraction": test_fraction,
        "taco_all": taco_all,
        "taco_scene": taco_scene,
        "allow_unlicensed": sorted(set(allow_unlicensed)),
    }
    if hd10k_empty_masks_negative:
        options["hd10k_empty_masks_negative"] = True
    with output(out) as root:
        data = root / "data"
        data.mkdir(mode=0o700)
        archive_info = extract(archive, pin, data, ALLOW[source.id])
        notes = Counter()
        rows, thumbs, assignment = PARSERS[source.id](data, options, notes)
        hits, pairs = screen(thumbs, [r["split"] for r in rows])
        screen_info = {
            "rule": "cross-split 32x20 RGB INTER_AREA thumbnails, RMS <= 3 levels",
            "pairs_checked": pairs,
            "hits": [[rows[a]["id"], rows[b]["id"]] for a, b in hits[:100]],
            "hit_count": len(hits),
        }
        if hits:
            (root / "screen.json").write_text(json.dumps(screen_info, indent=1))
            fail(
                f"{len(hits)} cross-split near-duplicate pairs, e.g. "
                f"{screen_info['hits'][0]}; see screen.json. Build left INCOMPLETE."
            )
        check_rows(rows, REAL_CLASSES)
        if options["tune_fraction"] > 0:
            check_tune(rows, REAL_CLASSES)
        manifest = {
            "version": VERSION,
            "source": source.id,
            "license": source.license,
            "terms": source.terms,
            "citation": source.citation,
            "homepage": source.homepage,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "root": "data",
            "classes": list(REAL_CLASSES),
            "archive": {**archive_info, "skipped": dict(archive_info["skipped"])},
            "options": options,
            "splits": assignment,
            "screen": screen_info,
            "notes": dict(notes),
            "counts": summarize(rows, REAL_CLASSES),
            "environment": environment(),
            "rows": rows,
        }
        key = write_manifest(root, manifest)
    return root, key


def pack(pack_dir, pin, out):
    """Map the fictional pack to the real-1 schema. Files stay where they are."""
    path = family_pack.directory(pack_dir)
    accepted, _ = family_pack.inspect_pack(path, pin)
    rows, notes = [], Counter()
    for r in accepted:
        if r.get("parents"):
            notes["edits_skipped"] += 1
            continue
        _, _, (w, h) = family_pack.pixels(path, r)
        objects = [
            make_object(c, box, w, h, False, c) for c in PACK_CLASSES for box in r.get(c, [])
        ]
        ignore = [
            {"class": c, "box": [float(v) for v in box]}
            for c in PACK_CLASSES
            for box in r.get("ignore_" + c, [])
        ]
        # family_pack.check_records ties these kinds to their reviewed boxes.
        # Hazard and unknown views stay unknown for both classes.
        known = set(PACK_CLASSES) if r["kind"] in ("clean", "loose", "mark", "mixed") else set()
        # Uncertain regions never make a class known-absent.
        known -= {o["class"] for o in ignore}
        present = present_from(objects, PACK_CLASSES, known)
        file = path / (r["id"] + ".png")
        rows.append(
            {
                "id": f"pack:{r['id']}",
                "source": "pack",
                "group": f"pack:{r['sheet']}",
                "sequence": None,
                "frame": None,
                "time_s": None,
                "split": r["split"],
                "path": file.name,
                "sha256": r["sha256"],
                "bytes": file.stat().st_size,
                "width": w,
                "height": h,
                "orientation": "stored",
                "license": "private fictional pack",
                "objects": objects,
                "ignore": ignore,
                "present": present,
                "clean": clean_from(present),
                "scene_tags": [],
            }
        )
    check_rows(rows, PACK_CLASSES)
    with output(out) as root:
        manifest = {
            "version": VERSION,
            "source": "pack",
            "license": "private fictional pack",
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "root": str(path),
            "classes": list(PACK_CLASSES),
            "pack": {"sha256": pin},
            "splits": {"unit": "pack split as recorded"},
            "screen": {"rule": "family_pack.inspect_pack (32x20 RGB RMS <= 3)", "hit_count": 0},
            "notes": dict(notes),
            "counts": summarize(rows, PACK_CLASSES),
            "environment": environment(),
            "rows": rows,
        }
        key = write_manifest(root, manifest)
    return root, key


# ---------------------------------------------------------------- readers


def load(manifest_dir, pin):
    """Verified rows of a completed manifest; each dict adds `file`, an absolute path."""
    root = family_pack.directory(manifest_dir, complete=True)
    doc = parse(family_pack.read(root / "manifest.json", pin, 1024 * MB))
    if not isinstance(doc, dict) or doc.get("version") != VERSION:
        fail("manifest version must be real-1")
    classes = PACK_CLASSES if doc.get("source") == "pack" else REAL_CLASSES
    if doc.get("source") not in ("pack", *PARSERS) or doc.get("classes") != list(classes):
        fail("manifest source or classes")
    if not isinstance(doc.get("rows"), list) or not doc["rows"]:
        fail("manifest has no rows")
    check_rows(doc["rows"], classes)
    if any(r["source"] != doc["source"] for r in doc["rows"]):
        fail("row source differs from the manifest")
    base = Path(doc["root"])
    base = family_pack.directory(base if base.is_absolute() else root / base)
    rows = [dict(r, file=str(base.joinpath(*r["path"].split("/")))) for r in doc["rows"]]
    return iter(rows)


def image(row):
    """BGR uint8 pixels of a loaded row, after its SHA-256 and size check."""
    data = family_pack.read(Path(row["file"]), row["sha256"], row["bytes"])
    flags = cv.IMREAD_COLOR
    if row["orientation"] == "stored":
        flags |= cv.IMREAD_IGNORE_ORIENTATION
    pixels = decode(data, flags, row["id"])
    if (
        pixels.dtype != np.uint8
        or pixels.shape != (row["height"], row["width"], 3)
    ):
        fail(f"decoded image differs from its row: {row['id']}")
    return pixels


# ---------------------------------------------------------------- CLI


def sources_table():
    for s in registry.SOURCES.values():
        print(f"{s.id:11} {s.status:12} {s.license:45} {s.reason or s.url}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("sources", help="print the registry")
    allow = dict(
        action="append",
        default=[],
        choices=sorted(registry.SOURCES),
        metavar="ID",
        help="opt in to a source that states no license (local private research only)",
    )
    f = sub.add_parser("fetch", help="download one registry archive")
    f.add_argument("--source", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--allow-unlicensed", **allow)
    b = sub.add_parser("build", help="verify, extract, label and split one archive")
    b.add_argument("--source", required=True)
    b.add_argument("--archive", required=True)
    b.add_argument("--sha256", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--allow-unlicensed", **allow)
    b.add_argument("--taco-all", action="store_true", help="keep TACO images with no explicit license")
    b.add_argument(
        "--taco-scene",
        choices=("all", "indoor"),
        default="all",
        help="keep only TACO images tagged 'Indoor, Man-made'",
    )
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--tune-fraction", type=float, default=0.15)
    b.add_argument("--test-fraction", type=float, default=0.2)
    b.add_argument(
        "--hd10k-empty-masks-negative",
        action="store_true",
        help="record present['liquid_stain']=False on HD10K train/liquid_dirts "
        "frames with verified all-zero liquid masks (opt-in v2)",
    )
    k = sub.add_parser("pack", help="map the fictional pack to the manifest schema")
    k.add_argument("--pack", required=True)
    k.add_argument("--sha256", required=True)
    k.add_argument("--out", required=True)
    a = p.parse_args(argv)
    try:
        if a.command == "sources":
            sources_table()
        elif a.command == "fetch":
            fetch(a.source, a.out, a.allow_unlicensed)
        elif a.command == "build":
            build(
                a.source,
                a.archive,
                a.sha256,
                a.out,
                a.allow_unlicensed,
                a.taco_all,
                a.seed,
                a.tune_fraction,
                a.test_fraction,
                a.taco_scene,
                hd10k_empty_masks_negative=a.hd10k_empty_masks_negative,
            )
        else:
            pack(a.pack, a.sha256, a.out)
    except (ValueError, OSError, zipfile.BadZipFile, cv.error) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
