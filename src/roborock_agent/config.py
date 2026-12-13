"""Where roborock-agent keeps its private files: sign-in, camera pattern, room nicknames, images and the helper socket."""
import hashlib
import os
import pathlib
import stat
import sys
import tempfile

# macOS sun_path holds 104 bytes including the trailing NUL (Linux: 108). Stay well under both.
MAX_SOCKET_PATH_BYTES = 100
_CS_DARWIN_USER_TEMP_DIR = 65537  # <unistd.h>; Python's os.confstr_names does not list it


def resolve_home(raw: str | os.PathLike[str]) -> pathlib.Path:
    """Absolute, symlink-free form of a home path, even when it does not exist yet.

    The longest existing ancestor is resolved and the missing tail is appended
    unchanged, so the CLI and the helper always agree on one canonical path.
    """
    path = pathlib.Path(os.path.abspath(pathlib.Path(raw).expanduser()))
    missing: list[str] = []
    probe = path
    while True:
        try:
            return probe.resolve(strict=True).joinpath(*reversed(missing))
        except (FileNotFoundError, NotADirectoryError):
            if probe.parent == probe:
                return path
            missing.append(probe.name)
            probe = probe.parent
        except (OSError, RuntimeError):  # symlink loop or unreadable ancestor: keep the literal path
            return path


def socket_path(home: pathlib.Path) -> pathlib.Path:
    """The helper socket: inside home/run when short enough, else a per-home name in a private temp dir.

    The fallback name hashes the resolved home, so every process using one home
    computes the same socket and different homes never share one.
    """
    preferred = home / "run" / "agent.sock"
    if len(os.fsencode(str(preferred))) <= MAX_SOCKET_PATH_BYTES:
        return preferred
    digest = hashlib.sha256(os.fsencode(str(home))).hexdigest()[:16]
    short = _fallback_socket_dir() / f"{digest}.sock"
    if len(os.fsencode(str(short))) > MAX_SOCKET_PATH_BYTES:
        short = pathlib.Path("/tmp") / f"roborock-agent-{os.getuid()}" / f"{digest}.sock"
    return short


def _fallback_socket_dir() -> pathlib.Path:
    # On macOS ask for the per-user temp dir directly: it is private to this user and,
    # unlike $TMPDIR, the same for a terminal, a sandboxed agent and a launchd service,
    # so they all find one helper.
    base = None
    if sys.platform == "darwin":
        try:
            base = os.confstr(_CS_DARWIN_USER_TEMP_DIR)
        except (ValueError, OSError):
            base = None
    base = os.path.normpath(base or tempfile.gettempdir())
    return pathlib.Path(base) / f"roborock-agent-{os.getuid()}"


def ensure_socket_dir(directory: pathlib.Path) -> None:
    """Create or verify a socket directory: a real directory owned by this user with mode 0700.

    Refuses a symlink or a directory owned by someone else rather than binding inside it.
    """
    try:
        directory.mkdir(mode=0o700, parents=False)
    except FileExistsError:
        pass
    st = os.lstat(directory)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise RuntimeError(f"Helper socket directory {directory} is not a private directory.")
    if st.st_uid != os.getuid():
        raise RuntimeError(f"Helper socket directory {directory} is owned by another user.")
    if stat.S_IMODE(st.st_mode) != 0o700:
        os.chmod(directory, 0o700)


HOME = resolve_home(os.environ.get("ROBOROCK_AGENT_HOME", pathlib.Path.home() / ".roborock-agent"))
AUTH_FILE = HOME / "auth.json"
CAMERA_FILE = HOME / "camera.env"
NAMES_FILE = HOME / "names.json"
CALIBRATION_FILE = HOME / "calibration.json"
CACHE_FILE = HOME / "device_cache.pickle"
OUT_DIR = HOME / "out"
RUN_DIR = HOME / "run"
SOCKET = socket_path(HOME)
LOG_FILE = RUN_DIR / "helper.log"
WAKER_LOG = RUN_DIR / "serve.log"
# Roborock Live (a CodePress App): ROBOROCK_LIVE_URL and ROBOROCK_LIVE_TOKEN, the App backend's external access.
CLOUD_FILE = HOME / "cloud.env"


def ensure_home() -> None:
    for d in (HOME, OUT_DIR, RUN_DIR):
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)
    prepare_socket_dir()


def prepare_socket_dir() -> None:
    """Create and verify the fallback socket directory; home/run is handled by ensure_home."""
    if SOCKET.parent != RUN_DIR:
        ensure_socket_dir(SOCKET.parent)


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
