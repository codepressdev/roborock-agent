"""Hash-pinned registry and safe loading for official detector weights.

Only the URLs below are ever fetched, and only by the explicit `fetch` step.
Every load re-reads the bytes, checks the size, the registry hash where one is
published and the operator's retained SHA-256 pin. A PyTorch checkpoint's
pickle globals are inspected without unpickling, and anything outside a small
tensor-rebuild set is refused before `torch.load(..., weights_only=True)`.
No hub entry point and no remote code is ever used.
"""

import argparse
import hashlib
import io
import pickletools
import sys
import urllib.request
import zipfile
from typing import NamedTuple

from localio import MB, regular, run_dir


class Weight(NamedTuple):
    url: str
    size: int
    sha256: str | None  # published full hash, or None (operator pin only)
    prefix: str  # published hash prefix ("" when none)
    kind: str  # "onnx" or "torch"
    license: str
    source: str


REGISTRY = {
    "yolox_nano.pth": Weight(
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.pth",
        7694953,
        None,
        "",
        "torch",
        "Apache-2.0",
        "Megvii-BaseDetection/YOLOX release 0.1.1rc0; size from the release page",
    ),
    "yolox_nano.onnx": Weight(
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx",
        3659407,
        None,
        "",
        "onnx",
        "Apache-2.0",
        "Megvii-BaseDetection/YOLOX release 0.1.1rc0; size from the release page",
    ),
    "yolox_s.onnx": Weight(
        "https://huggingface.co/opencv/object_detection_yolox/resolve/"
        "78c368f74ce73ee28fc7a1be418a598c71b58b52/object_detection_yolox_2022nov.onnx",
        35858002,
        "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
        "c5c2d13e",
        "onnx",
        "Apache-2.0",
        "OpenCV Zoo YOLOX-S 2022nov; Hugging Face LFS pointer oid at revision "
        "78c368f7, equal to hazards.SHA",
    ),
    "nanodet_plus_m_1.5x_416.onnx": Weight(
        "https://huggingface.co/opencv/object_detection_nanodet/resolve/"
        "5bfd47077350a726ad440dd7bd1e1e35e8ebcfb2/object_detection_nanodet_2022nov.onnx",
        3800954,
        "4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186",
        "4b82da99",
        "onnx",
        "Apache-2.0",
        "OpenCV Zoo NanoDet-Plus-m-1.5x-416 2022nov; Hugging Face LFS pointer "
        "oid and size at revision 5bfd4707, read 2026-12-12",
    ),
    "ssdlite320_mobilenet_v3_large_coco.pth": Weight(
        "https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth",
        14069355,
        None,
        "a79551df",
        "torch",
        "BSD-3-Clause",
        "torchvision SSDLite320-MobileNetV3 COCO fallback; hash prefix from the "
        "file name, size observed 2026-12-12",
    ),
}
URLS = {w.url: name for name, w in REGISTRY.items()}

# The only pickle globals a weights checkpoint may reference.
SAFE_GLOBALS = frozenset(
    {
        ("collections", "OrderedDict"),
        ("torch._utils", "_rebuild_tensor_v2"),
        ("torch", "FloatStorage"),
        ("torch", "LongStorage"),
    }
)
STRINGS = {
    "UNICODE",
    "BINUNICODE",
    "SHORT_BINUNICODE",
    "BINUNICODE8",
    "STRING",
    "BINSTRING",
    "SHORT_BINSTRING",
}
MEMO_GET = {"GET", "BINGET", "LONG_BINGET"}
MEMO_PUT = {"PUT", "BINPUT", "LONG_BINPUT"}
REFUSED_OPS = {"EXT1", "EXT2", "EXT4"}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def entry(name):
    if name not in REGISTRY:
        raise ValueError("not a registry weight")
    return REGISTRY[name]


def registry_url(url):
    if url not in URLS:
        raise ValueError("not a registry URL")
    return URLS[url]


def check(name, data, pin):
    """Size, published hash and operator pin. Returns the SHA-256."""
    w = entry(name)
    if (
        not isinstance(pin, str)
        or len(pin) != 64
        or pin != pin.lower()
        or any(c not in "0123456789abcdef" for c in pin)
    ):
        raise ValueError("SHA-256 pin required")
    if len(data) != w.size:
        raise ValueError("size mismatch")
    key = sha256(data)
    if key != pin:
        raise ValueError("SHA-256 mismatch")
    if (w.sha256 and key != w.sha256) or not key.startswith(w.prefix):
        raise ValueError("registry hash mismatch")
    return key


def read(name, path, pin):
    w = entry(name)
    with regular(path, w.size) as f:
        data = f.read(w.size + 1)
    check(name, data, pin)
    return data


def pickle_globals(data):
    """Every (module, name) a pickle references, found without unpickling."""
    found = []
    recent = []  # values pushed by the immediately preceding opcodes
    memo = {}
    try:
        ops = list(pickletools.genops(data))
    except Exception as e:
        raise ValueError("malformed pickle") from e
    for op, arg, _ in ops:
        name = op.name
        if name in REFUSED_OPS:
            raise ValueError("pickle extension registry refused")
        if name in ("GLOBAL", "INST"):
            module, _, attr = arg.partition(" ")
            found.append((module, attr))
            recent = []
        elif name == "STACK_GLOBAL":
            if len(recent) < 2 or not all(isinstance(v, str) for v in recent[-2:]):
                raise ValueError("unresolved pickle global")
            found.append((recent[-2], recent[-1]))
            recent = []
        elif name in STRINGS:
            recent.append(arg if isinstance(arg, str) else None)
        elif name in MEMO_PUT:
            memo[arg] = recent[-1] if recent else None
        elif name == "MEMOIZE":
            memo[len(memo)] = recent[-1] if recent else None
        elif name in MEMO_GET:
            recent.append(memo.get(arg))
        else:
            recent = []
    return found


def inspect_checkpoint(data, limit=256 * MB):
    """Check a zip-format torch checkpoint and its data.pkl globals."""
    if not zipfile.is_zipfile(io.BytesIO(data)):
        raise ValueError("zip checkpoint required")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        infos = z.infolist()
        if not 0 < len(infos) <= 100000:
            raise ValueError("member count")
        names = [i.filename for i in infos]
        roots = {n.split("/", 1)[0] for n in names}
        if (
            len(roots) != 1
            or len(set(names)) != len(names)
            or any(
                n.startswith("/") or "\\" in n or ".." in n.split("/") for n in names
            )
            or sum(i.file_size for i in infos) > limit
        ):
            raise ValueError("checkpoint members")
        pickles = [n for n in names if n.endswith(".pkl")]
        if pickles != [roots.pop() + "/data.pkl"]:
            raise ValueError("exactly one data.pkl required")
        refs = pickle_globals(z.read(pickles[0]))
    bad = sorted({f"{m}.{n}" for m, n in refs if (m, n) not in SAFE_GLOBALS})
    if bad:
        raise ValueError("disallowed pickle globals: " + ", ".join(bad))
    return sorted({f"{m}.{n}" for m, n in refs})


def load_checkpoint(name, path, pin):
    """Verified, inspected, then weights_only loaded on CPU."""
    if entry(name).kind != "torch":
        raise ValueError("not a checkpoint")
    data = read(name, path, pin)
    return load_checked_bytes(data)


def load_checked_bytes(data):
    inspect_checkpoint(data)
    import torch

    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


def load_onnx(name, path, pin):
    if entry(name).kind != "onnx":
        raise ValueError("not an ONNX model")
    return read(name, path, pin)


class HttpsOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith("https://"):
            raise ValueError("non-HTTPS redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(name, out, opener=None):
    """Download one registry weight into a fresh 0700 directory."""
    w = entry(name)
    registry_url(w.url)
    opener = opener or urllib.request.build_opener(HttpsOnly)
    request = urllib.request.Request(w.url, headers={"User-Agent": "offline-vision"})
    with run_dir(out) as root:
        target = root / name
        h = hashlib.sha256()
        total = 0
        with opener.open(request, timeout=60) as response, target.open("xb") as f:
            while chunk := response.read(MB):
                total += len(chunk)
                if total > w.size:
                    raise ValueError("size exceeded")
                h.update(chunk)
                f.write(chunk)
        key = h.hexdigest()
        if total != w.size:
            raise ValueError("size mismatch")
        if (w.sha256 and key != w.sha256) or not key.startswith(w.prefix):
            raise ValueError("registry hash mismatch")
        if w.kind == "torch":
            inspect_checkpoint(target.read_bytes())
        (root / (name + ".sha256")).write_text(f"{key}  {name}\n")
    return target, key


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch", help="download one registry weight")
    f.add_argument("--name", required=True, choices=sorted(REGISTRY))
    f.add_argument("--out", required=True, help="fresh directory outside git")
    v = sub.add_parser("verify", help="check a local weight against its pin")
    v.add_argument("--name", required=True, choices=sorted(REGISTRY))
    v.add_argument("--path", required=True)
    v.add_argument("--sha256", required=True)
    sub.add_parser("list", help="print the registry")
    args = p.parse_args(argv)
    if args.command == "list":
        for name, w in REGISTRY.items():
            print(name, w.size, w.sha256 or f"prefix:{w.prefix or '-'}", w.url)
    elif args.command == "fetch":
        path, key = fetch(args.name, args.out)
        print(f"{key}  {path.name}")
        print("Retain this SHA-256 separately; every load verifies it.")
    else:
        data = read(args.name, args.path, args.sha256)
        if REGISTRY[args.name].kind == "torch":
            print("globals:", ", ".join(inspect_checkpoint(data)))
        print("verified", args.name)


if __name__ == "__main__":
    sys.exit(main())
