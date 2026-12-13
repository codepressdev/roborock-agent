"""Where roborock-agent keeps its private files: sign-in, camera pattern, room nicknames, images and the helper socket."""
import os
import pathlib
import tempfile

HOME = pathlib.Path(os.environ.get("ROBOROCK_AGENT_HOME", pathlib.Path.home() / ".roborock-agent")).expanduser()
AUTH_FILE = HOME / "auth.json"
CAMERA_FILE = HOME / "camera.env"
NAMES_FILE = HOME / "names.json"
CALIBRATION_FILE = HOME / "calibration.json"
CACHE_FILE = HOME / "device_cache.pickle"
OUT_DIR = HOME / "out"
RUN_DIR = HOME / "run"
SOCKET = RUN_DIR / "agent.sock"
LOG_FILE = RUN_DIR / "helper.log"
WAKER_LOG = RUN_DIR / "serve.log"
# Roborock Live (a CodePress App): ROBOROCK_LIVE_URL and ROBOROCK_LIVE_TOKEN, the App backend's external access.
CLOUD_FILE = HOME / "cloud.env"


def ensure_home() -> None:
    for d in (HOME, OUT_DIR, RUN_DIR):
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)


def write_private(path: pathlib.Path, text: str) -> None:
    ensure_home()
    path.write_text(text)
    os.chmod(path, 0o600)


def read_camera_off(directory: pathlib.Path) -> list[str] | None:
    """Presence means off, even if the list of recent offer hashes is empty."""
    try:
        return (directory / "camera-off").read_text(encoding="ascii").splitlines()
    except FileNotFoundError:
        return None


def write_camera_off(directory: pathlib.Path, offers: list[str]) -> None:
    # The helper owns this home's private run directory. Publish only a complete
    # file, created with mode 0600 even if the process umask is permissive.
    temp = tempfile.NamedTemporaryFile(dir=directory, delete=False)
    path = pathlib.Path(temp.name)
    try:
        with temp as f:
            f.write("\n".join(offers).encode("ascii"))
            f.flush()
            os.fsync(f.fileno())
        path.replace(directory / "camera-off")
    finally:
        path.unlink(missing_ok=True)


def clear_camera_off(directory: pathlib.Path) -> None:
    (directory / "camera-off").unlink(missing_ok=True)


VIEWER_PORT = int(os.environ.get("ROBOROCK_AGENT_PORT", "8765"))


def read_env(path: pathlib.Path) -> dict[str, str]:
    """KEY=VALUE lines from a private env file; empty when the file is missing."""
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def claim_helper():
    """Claim one home. An auto-started helper inherits the launcher's locked file."""
    import fcntl

    ensure_home()
    path = RUN_DIR / "helper.lock"
    fd = os.environ.pop("ROBOROCK_AGENT_LOCK_FD", None)
    lock = os.fdopen(int(fd), "ab") if fd else path.open("ab")
    try:
        if not os.path.samestat(os.fstat(lock.fileno()), path.stat()):
            raise RuntimeError("Wrong helper lock.")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return None
    except BaseException:
        lock.close()
        raise
    return lock


def sheet_directory(*, restart: bool = False) -> pathlib.Path:
    """Only the owner of the helper lock sweeps crash leftovers at startup."""
    directory = OUT_DIR / "observations"
    if OUT_DIR.is_symlink() or directory.is_symlink():
        raise RuntimeError("Private output unavailable.")
    directory.mkdir(mode=0o700, exist_ok=True)
    directory.chmod(0o700)
    if restart:
        for pattern in ("sheet-*", "spot-*", "scan-*", "crop-*"):
            for path in directory.glob(pattern):
                path.unlink(missing_ok=True)
    return directory
