"""Race real Python entry points against an isolated, slow fake connection."""

import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from roborock_agent import config

# Only injected into the test children. No account, device or service is used.
FAKE = """
from roborock_agent import config, robot
import asyncio, os

async def connect(self):
    with (config.HOME / "owners").open("a") as f:
        print(os.getpid(), file=f)
    await asyncio.sleep(0.7)

async def status(self):
    return os.getpid()

robot.Robot.start = connect
robot.Robot.status = status
"""

WAKE = """
from roborock_agent import cloud
cloud.settings = lambda: ("fixture", "fixture")
class Done(Exception): pass
def done(*args): raise Done
def peek(*args):
    cloud._peek = done
    return {"waiting":1}
cloud._peek = peek
cloud.POLL_IDLE_S = 0
try:
    cloud.serve()
except Done:
    pass
"""


class Ownership(unittest.TestCase):
    def test_race_and_dead_owner(self):
        with tempfile.TemporaryDirectory(prefix="") as tmp:
            home = Path(tmp)
            (home / "sitecustomize.py").write_text(FAKE)
            (home / "auth.json").write_text("{}")
            env = dict(os.environ, ROBOROCK_AGENT_HOME=tmp, ROBOROCK_AGENT_PORT="0",
                       PYTHONPATH=os.pathsep.join((tmp, str(Path("src").resolve()))))
            # The children resolve the home, so a long resolved temp path uses the short fallback socket.
            socket = config.socket_path(config.resolve_home(tmp))
            owners = home / "owners"

            def launch(*args):
                return subprocess.Popen([sys.executable, *args], env=env, stdout=subprocess.PIPE, text=True)

            def result(child):
                out, _ = child.communicate(timeout=25)
                self.assertEqual(child.returncode, 0)
                return out.strip()

            def cli():
                return launch("-m", "roborock_agent.cli", "status")

            pid = None
            try:
                wake, first, second = launch("-c", WAKE), cli(), cli()
                result(wake)
                pid = int(result(first))
                self.assertEqual(result(second), str(pid))
                self.assertEqual(owners.read_text().splitlines(), [str(pid)])
                inode = socket.stat().st_ino
                result(launch("-m", "roborock_agent.helper"))
                self.assertEqual(socket.stat().st_ino, inode)
                self.assertEqual(result(cli()), str(pid))
                os.kill(pid, signal.SIGKILL)
                pid = None
                time.sleep(0.2)
                self.assertTrue(socket.exists())
                pid = int(result(cli()))
                self.assertEqual(len(owners.read_text().splitlines()), 2)
                self.assertEqual(result(cli()), str(pid))
                result(launch("-m", "roborock_agent.cli", "quit"))
                for _ in range(100):
                    if not socket.exists():
                        break
                    time.sleep(0.1)
                self.assertFalse(socket.exists())
                pid = None
            finally:
                if pid:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
