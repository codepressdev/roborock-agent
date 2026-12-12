"""Where roborock-agent keeps its private files: sign-in, camera pattern, room nicknames, images and the helper socket."""
import os
import pathlib

HOME = pathlib.Path(os.environ.get("ROBOROCK_AGENT_HOME", pathlib.Path.home() / ".roborock-agent")).expanduser()
AUTH_FILE = HOME / "auth.json"
CAMERA_FILE = HOME / "camera.env"
NAMES_FILE = HOME / "names.json"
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
