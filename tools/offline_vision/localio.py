"""Local, bounded inputs and exclusive output runs."""

import json
import os
import stat
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

# Set before importing OpenCV, even for malformed headers in a JPEG stream.
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = "16777216"
os.environ["OPENCV_IO_MAX_IMAGE_WIDTH"] = "8192"
os.environ["OPENCV_IO_MAX_IMAGE_HEIGHT"] = "8192"
import cv2 as cv
import numpy as np

cv.ocl.setUseOpenCL(False)
cv.setNumThreads(4)
NS = 10**9
STEP = NS // 2
MB = 1024**2


def local(name):
    s = os.fspath(name)
    if not s or s.isdecimal() or ":" in s or s.startswith(("//", "\\", "/dev/")):
        raise ValueError("local paths only")
    return Path(s)


@contextmanager
def regular(name, limit):
    path = local(name)
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
        raise ValueError("file type or size")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        if not os.path.samestat(info, os.fstat(fd)):
            raise ValueError("input changed")
        yield f


def write_json(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


@contextmanager
def run_dir(name):
    os.umask(0o077)
    path = local(name)
    parent = path.parent.resolve(strict=True)
    if any(
        os.path.lexists(p / ".git") or p.name == ".git"
        for p in [parent, *parent.parents]
    ):
        raise ValueError("output inside git")
    root = parent / path.name
    root.mkdir(mode=0o700)
    marker = root / "INCOMPLETE"
    marker.touch(exist_ok=False)
    yield root
    marker.rename(root / "COMPLETE")


def decode(data, limit=4 * MB):
    if (
        not 4 < len(data) <= limit
        or data[:2] != b"\xff\xd8"
        or data[-2:] != b"\xff\xd9"
    ):
        raise ValueError("JPEG framing")
    img = cv.imdecode(
        np.frombuffer(data, np.uint8), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION
    )
    if img is None or min(img.shape[:2]) < 96 or img.size > 3 * 16777216:
        raise ValueError("JPEG dimensions")
    return img


class Frame(NamedTuple):
    id: int
    ns: int
    offset: int
    length: int


def index(f, size):
    end = 0
    previous = -1
    for i, line in enumerate(iter(lambda: f.readline(100), b""), 1):
        fields = line.rstrip(b"\r\n").split(b"\t")
        if len(line) >= 100 or len(fields) != 3 or not all(v.isdigit() for v in fields):
            raise ValueError("index fields")
        stamp, offset, length = map(int, fields)
        if i == 1:
            start = stamp
        if (
            not previous < stamp < 2**63
            or stamp - start > 86400 * NS
            or offset != end
            or not 4 < length <= 4 * MB
            or offset + length > size
        ):
            raise ValueError("index range")
        previous = stamp
        end = offset + length
        yield Frame(i, stamp - start, offset, length)
    if not end or end != size:
        raise ValueError("empty or incomplete index")


def samples(rows, excluded=()):
    """Only index metadata may look ahead. Never seek to a future image."""
    tick = 0
    latest = eligible = None
    gap = False
    for row in rows:
        while tick < row.ns:
            yield tick, latest, eligible, gap
            gap = False
            tick += STEP
        gap |= latest is not None and row.ns - latest.ns > STEP
        latest = row
        if row.id not in excluded:
            eligible = row
    if latest and tick == latest.ns:
        yield tick, latest, eligible, gap
