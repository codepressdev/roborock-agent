"""Helper socket path: symlink-resolved homes and a short private fallback for long paths."""

import os
import socket
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from roborock_agent import config

LIMIT = config.MAX_SOCKET_PATH_BYTES


def _nbytes(path: Path) -> int:
    return len(os.fsencode(str(path)))


def _bind(path: Path) -> None:
    """Bind and close a real AF_UNIX socket, as the helper's start_unix_server does."""
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.bind(str(path))
    finally:
        s.close()
        path.unlink(missing_ok=True)


class SocketPath(unittest.TestCase):
    def setUp(self):
        # Short real root (the per-user temp dir): the limits below must not depend on a long $TMPDIR.
        self.root = Path(tempfile.mkdtemp(prefix="rba", dir=config._fallback_socket_dir().parent))
        self.addCleanup(self._rmtree, self.root)
        self.root = config.resolve_home(self.root)

    @staticmethod
    def _rmtree(root: Path) -> None:
        for dirpath, dirnames, filenames in os.walk(root, topdown=False):
            for name in filenames:
                os.unlink(os.path.join(dirpath, name))
            for name in dirnames:
                path = os.path.join(dirpath, name)
                os.unlink(path) if os.path.islink(path) else os.rmdir(path)
        os.rmdir(root)

    def _long_dir(self, base: Path, total: int, tag: str = "nested") -> Path:
        """A real directory under base whose path is at least total bytes long."""
        path = base
        i = 0
        while _nbytes(path) < total:
            path = path / f"{tag}-directory-{i:02d}"
            i += 1
        path.mkdir(parents=True)
        return path

    def test_symlinked_home_with_long_unresolved_path_resolves_to_short_socket(self):
        real = self.root / "h"
        real.mkdir()
        link_parent = self._long_dir(self.root, 110)
        link = link_parent / ".roborock-agent"
        link.symlink_to(real, target_is_directory=True)
        unresolved = link / "run" / "agent.sock"
        self.assertGreater(_nbytes(unresolved), 104)  # what crashed the helper on hardware

        home = config.resolve_home(str(link))
        self.assertEqual(home, real)
        sock = config.socket_path(home)
        self.assertEqual(sock, real / "run" / "agent.sock")
        self.assertLessEqual(_nbytes(sock), LIMIT)
        (real / "run").mkdir()
        _bind(sock)

    def test_resolve_home_handles_missing_custom_home_under_symlinked_parent(self):
        real = self.root / "real"
        real.mkdir()
        (self.root / "alias").symlink_to(real, target_is_directory=True)
        self.assertEqual(config.resolve_home(self.root / "alias" / "not" / "yet"), real / "not" / "yet")
        self.assertEqual(config.resolve_home("~"), Path.home().resolve())

    def test_long_real_home_falls_back_to_deterministic_private_short_socket(self):
        home = self._long_dir(self.root, 120)
        preferred = home / "run" / "agent.sock"
        self.assertGreater(_nbytes(preferred), 104)
        # Without the fallback the helper cannot bind at all.
        (home / "run").mkdir()
        with self.assertRaises(OSError):
            _bind(preferred)

        sock = config.socket_path(home)
        self.assertNotEqual(sock, preferred)
        self.assertLessEqual(_nbytes(sock), LIMIT)
        self.assertEqual(sock, config.socket_path(home))  # CLI and helper agree
        other = self._long_dir(self.root, 120, tag="other")
        self.assertNotEqual(config.socket_path(other), sock)  # different homes never share
        self.assertEqual(sock.parent.name, f"roborock-agent-{os.getuid()}")
        self.assertRegex(sock.name, r"^[0-9a-f]{16}\.sock$")

        config.ensure_socket_dir(sock.parent)
        st = os.lstat(sock.parent)
        self.assertTrue(stat.S_ISDIR(st.st_mode))
        self.assertEqual(stat.S_IMODE(st.st_mode), 0o700)
        self.assertEqual(st.st_uid, os.getuid())
        _bind(sock)

    def test_fallback_directory_refuses_symlink_and_foreign_owner(self):
        target = self.root / "attacker"
        target.mkdir()
        link = self.root / "sockdir-link"
        link.symlink_to(target, target_is_directory=True)
        with self.assertRaisesRegex(RuntimeError, "not a private directory"):
            config.ensure_socket_dir(link)

        owned = self.root / "sockdir"
        owned.mkdir(mode=0o755)
        with patch.object(config.os, "getuid", return_value=os.getuid() + 1):
            with self.assertRaisesRegex(RuntimeError, "owned by another user"):
                config.ensure_socket_dir(owned)
        config.ensure_socket_dir(owned)  # our own: permissions tightened to 0700
        self.assertEqual(stat.S_IMODE(os.lstat(owned).st_mode), 0o700)

        not_dir = self.root / "file"
        not_dir.write_text("x")
        with self.assertRaises((RuntimeError, OSError)):
            config.ensure_socket_dir(not_dir)

    def test_prepare_socket_dir_checks_fallback_but_not_home_run(self):
        home = self._long_dir(self.root, 120)
        fallback = self.root / "fb"
        link = self.root / "fb-link"
        link.symlink_to(self.root, target_is_directory=True)
        with patch.object(config, "RUN_DIR", home / "run"):
            with patch.object(config, "SOCKET", link / "x.sock"):
                with self.assertRaises(RuntimeError):
                    config.prepare_socket_dir()
            with patch.object(config, "SOCKET", fallback / "x.sock"):
                config.prepare_socket_dir()
                self.assertEqual(stat.S_IMODE(os.lstat(fallback).st_mode), 0o700)
            with patch.object(config, "SOCKET", home / "run" / "agent.sock"):
                config.prepare_socket_dir()  # home/run is ensure_home's job; nothing created here
                self.assertFalse((home / "run").exists())

    def test_module_level_paths_use_resolved_home_and_keep_private_files_in_home(self):
        real = self.root / "h"
        real.mkdir()
        link_parent = self._long_dir(self.root, 110)
        link = link_parent / ".roborock-agent"
        link.symlink_to(real, target_is_directory=True)
        code = ("from roborock_agent import config; "
                "print(config.HOME); print(config.SOCKET); print(config.RUN_DIR / 'helper.lock'); "
                "print(config.AUTH_FILE); print(config.OUT_DIR)")
        env = dict(os.environ, ROBOROCK_AGENT_HOME=str(link),
                   PYTHONPATH=os.pathsep.join((str(Path("src").resolve()), os.environ.get("PYTHONPATH", ""))))
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        home, sock, lock, auth, out_dir = map(Path, out.stdout.split("\n")[:5])
        self.assertEqual(home, real)
        self.assertEqual(sock, real / "run" / "agent.sock")
        self.assertLessEqual(_nbytes(sock), LIMIT)
        for private in (lock, auth, out_dir):
            self.assertTrue(str(private).startswith(str(real) + os.sep))


if __name__ == "__main__":
    unittest.main()
