"""Pinned, local, reviewed PNG packs for the family experiment."""

import json
import os
import platform
import re
from collections import Counter
from pathlib import Path

from debris_model import CLASSES, digest, verified, versions
from generate_scenes import H, W
from localio import MB, cv, local, np

TARGETS = {"train": 175, "tune": 25, "test": 50}
FAMILIES = ("sheet", "floor", "subject", "prompt_family")
BOXES = (*CLASSES, "ignore_loose", "ignore_mark")
KINDS = {"clean", "loose", "mark", "mixed", "hazard", "unknown", "reject"}
SOURCES = (
    "family_pack",
    "generate_family",
    "train_family",
    "debris_model",
    "generate_scenes",
    "train_debris",
    "localio",
    "target",
)


def environment():
    return {
        **versions(),
        "python": platform.python_version(),
        "sources": {
            name: digest(Path(__file__).with_name(name + ".py").read_bytes())
            for name in SOURCES
        },
    }


def directory(path, complete=False):
    path = local(path).absolute()
    if ".." in path.parts or path.resolve(strict=True) != path or not path.is_dir():
        raise ValueError("direct local directory required")
    for p in (path, *path.parents):
        if p.name == ".git" or os.path.lexists(p / ".git"):
            raise ValueError("outside git only")
    if complete:
        marker = path / "COMPLETE"
        if (
            os.path.lexists(path / "INCOMPLETE")
            or marker.is_symlink()
            or not marker.is_file()
            or marker.stat().st_nlink != 1
            or marker.stat().st_size
        ):
            raise ValueError("incomplete")
    return path


def read(path, pin, limit=32 * MB):
    if path.lstat().st_nlink != 1:
        raise ValueError("aliased input")
    return verified(path, pin, limit)


def save(path, data):
    with path.open("xb") as f:
        f.write(data)
    key = digest(data)
    read(path, key, len(data))
    return key


def save_manifest(path, info):
    return save(
        path, json.dumps(info, sort_keys=True, allow_nan=False, indent=2).encode()
    )


def check_records(rows):
    if not isinstance(rows, list) or not 1 <= len(rows) <= 1000:
        raise ValueError("pack size")
    owners = {}
    ids = {}
    for r in rows:
        s = r["split"]
        if (
            not isinstance(r.get("parents", []), list)
            or type(r.get("preview", False)) != bool
        ):
            raise ValueError("invalid provenance")
        for name in BOXES:
            if not isinstance(r.get(name, []), list):
                raise ValueError("box list required")
        if s not in TARGETS or r["kind"] not in KINDS:
            raise ValueError("split or kind")
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", r["id"]) or r["id"].lower() in ids:
            raise ValueError("invalid or duplicate id")
        ids[r["id"].lower()] = r
        for k in (*FAMILIES, "prompt"):
            if (
                not isinstance(r[k], str)
                or not r[k].strip()
                or owners.setdefault((k, " ".join(r[k].casefold().split())), s) != s
            ):
                raise ValueError("missing or shared family")
        if r.get("preview") and s == "test":
            raise ValueError("preview reserved")
        if r["kind"] == "reject":
            if not r.get("reason"):
                raise ValueError("missing rejection reason")
            continue
        if r.get("reviewed_full") is not True or r.get("reviewed_model") is not True:
            raise ValueError("unreviewed")
        if (
            r.get("surface", "unknown") not in ("supported", "unsupported", "unknown")
            or type(r.get("hazard", False)) != bool
        ):
            raise ValueError("review evidence")
        kind = {
            (False, False): "clean",
            (True, False): "loose",
            (False, True): "mark",
            (True, True): "mixed",
        }[tuple(bool(r.get(k)) for k in CLASSES)]
        if r["kind"] not in (kind, "unknown", "hazard") or (
            r["kind"] == "clean" and any(r.get(k) for k in BOXES)
        ):
            raise ValueError("inconsistent regions")
    for r in rows:
        for parent in r.get("parents", []):
            source = ids.get(parent.lower())
            if (
                not source
                or source["id"] != parent
                or source["split"] != r["split"]
                or source.get("parents")
                or source["kind"] == "reject"
                or source is r
            ):
                raise ValueError("invalid source")


def pixels(pack, r):
    data = read(pack / (r["id"] + ".png"), r["sha256"], 64 * MB)
    if data[:8] != b"\x89PNG\r\n\x1a\n" or data[24:26] != b"\x08\x02":
        raise ValueError("8-bit RGB PNG required")
    im = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
    if im is None or min(im.shape[:2]) < 96:
        raise ValueError("invalid PNG")
    h, w = im.shape[:2]
    masks = []
    for name in BOXES:
        mask = np.zeros((h, w), np.uint8)
        for x, y, right, bottom in r.get(name, []):
            if not all(type(n) == int for n in (x, y, right, bottom)) or not (
                0 <= x < right <= w and 0 <= y < bottom <= h
            ):
                raise ValueError("invalid annotation")
            mask[y:bottom, x:right] = 1
        resized = cv.resize(mask, (W, H), interpolation=cv.INTER_NEAREST)
        # Preserve subpixel uncertainty even if nearest-neighbor resizing
        # drops every pixel of a small reviewed region.
        if name.startswith("ignore_"):
            resized |= (
                cv.resize(mask.astype(np.float32), (W, H), interpolation=cv.INTER_AREA)
                > 0
            ).astype(np.uint8)
        masks.append(resized)
    for i, k in enumerate(CLASSES):
        if r.get(k) and not masks[i].any():
            masks[i + 2].fill(1)
    return cv.resize(im, (W, H), interpolation=cv.INTER_AREA), masks, (w, h)


def inspect_pack(pack, key):
    doc = json.loads(read(pack / "pack.json", key))
    if (
        type(doc["version"]) is not int
        or doc["version"] != 1
        or set(doc) != {"version", "originals"}
    ):
        raise ValueError("pack schema")
    rows = doc["originals"]
    check_records(rows)
    seen = set()
    thumbs = []
    sizes = {}
    accepted = []
    for r in rows:
        if r["kind"] == "reject":
            read(pack / (r["id"] + ".png"), r["sha256"], 64 * MB)
            continue
        image, _, size = pixels(pack, r)
        if sizes.setdefault(r["sheet"], size) != size:
            raise ValueError("misaligned sheet")
        sha = digest(image.tobytes())
        if sha in seen:
            raise ValueError("duplicate render")
        seen.add(sha)
        thumb = cv.resize(image, (32, 20), interpolation=cv.INTER_AREA)
        for split, other in thumbs:
            if (
                split != r["split"]
                and cv.norm(thumb, other, cv.NORM_L2SQR) <= thumb.size * 9
            ):
                raise ValueError("near duplicate")
        thumbs.append((r["split"], thumb))
        accepted.append(r)
    summary = {}
    for split, target in TARGETS.items():
        group = [r for r in accepted if r["split"] == split]
        originals = [r for r in group if not r.get("parents")]
        summary[split] = {
            "target": target,
            "accepted": len(originals),
            "edits": len(group) - len(originals),
            "rejected": sum(
                r["kind"] == "reject" and r["split"] == split for r in rows
            ),
            "kinds": Counter(r["kind"] for r in originals),
            "families": {k: len({r[k] for r in originals}) for k in FAMILIES},
        }
    return accepted, summary
