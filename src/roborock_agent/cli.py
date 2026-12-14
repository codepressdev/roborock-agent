"""roborock-agent: command line for an AI agent (or you) to see through and drive a Roborock vacuum.

Every robot command prints JSON. Commands that make a picture save it and print its path under "image".
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import getpass
import json
import os
import pathlib
import subprocess
import sys
import time
from typing import Any

from . import config, projection


# ---- talking to the helper ---------------------------------------------------
async def _request(cmd: str, args: dict[str, Any]) -> dict[str, Any]:
    reader, writer = await asyncio.open_unix_connection(str(config.SOCKET), limit=2**24)
    request = {"cmd": cmd, "args": args.copy()}
    if cmd in ("observe", "steer", "spot-inspect", "spot-scan", "project-box"):
        # Legacy helpers record args in Live even on an unknown command.
        request["private"] = {
            k: request["args"].pop(k)
            for k in ("before", "from", "photo_b64")
            if k in args
        }
    writer.write((json.dumps(request) + "\n").encode())
    await writer.drain()
    line = await reader.readline()
    writer.close()
    return json.loads(line)


def _helper_alive() -> bool:
    try:
        # Never talk to a socket in a temp directory someone else controls.
        config.prepare_socket_dir()
    except (OSError, RuntimeError) as exc:
        sys.exit(f"Cannot use the helper socket: {exc}")
    if not config.SOCKET.exists():
        return False
    try:
        return asyncio.run(asyncio.wait_for(_request("ping", {}), 5)).get("ok", False)
    except (OSError, asyncio.TimeoutError, json.JSONDecodeError):
        return False


def _start_helper() -> None:
    deadline = time.monotonic() + 155  # include a possible quiet period after restart
    child = None
    while time.monotonic() < deadline:
        if _helper_alive():
            return
        if child is None and (lock := config.claim_helper()):
            # Close our copy after spawn. The child's copy keeps the same flock
            # continuously through import, slow connect, service and cleanup.
            with lock, config.LOG_FILE.open("ab") as log:
                if _helper_alive():
                    return
                fd = lock.fileno()
                child = subprocess.Popen(
                    [sys.executable, "-m", "roborock_agent.helper"], stdout=log, stderr=log,
                    stdin=subprocess.DEVNULL, start_new_session=True, pass_fds=(fd,),
                    env={**os.environ, "PYTHONUNBUFFERED": "1", "ROBOROCK_AGENT_LOCK_FD": str(fd)},
                )
        if child is not None and child.poll() is not None:
            break
        time.sleep(0.25)
    sys.exit(f"The robot helper did not start. See {config.LOG_FILE}")


def call(cmd: str, quiet: bool = False, **args: Any) -> Any:
    if not config.AUTH_FILE.exists():
        sys.exit("Not signed in. Run: roborock-agent login <your Roborock email>")
    if not _helper_alive():
        if cmd == "steer" or (cmd == "observe" and (args.get("end") or args.get("before") is not None)):
            print(json.dumps({"error": "Helper unavailable. Stop and reassess. Do not resend."}))
            sys.exit(1)
        _start_helper()
    try:
        resp = asyncio.run(_request(cmd, {k: v for k, v in args.items() if v is not None}))
    except (OSError, json.JSONDecodeError):
        if cmd not in ("observe", "steer"):
            raise
        print(json.dumps({"error": "Reply lost. Stop and reassess. Do not resend."}))
        sys.exit(1)
    if not resp.get("ok"):
        error = str(resp.get("error") or "")
        if "Unknown command" in error:
            print(json.dumps({
                "error": f"Running helper does not support '{cmd}' ({error}). Restart it with: roborock-agent quit",
            }, indent=1))
            sys.exit(1)
        print(json.dumps({"error": resp.get("error")}, indent=1))
        sys.exit(1)
    if not quiet:
        print(json.dumps(resp["result"], indent=None if cmd in ("observe", "steer") else 1, default=str))
    return resp["result"]


# ---- setup commands (run here, not in the helper) ---------------------------------
def login(email: str) -> None:
    from roborock.web_api import RoborockApiClient

    async def run() -> None:
        client = RoborockApiClient(email)
        await client.request_code_v4()
        print(f"Roborock sent a login code to {email}. Check your inbox and spam folder.")
        code = input("Code: ").strip()
        user_data = await client.code_login_v4(code)
        config.write_private(config.AUTH_FILE, json.dumps({"email": email, "user_data": user_data.as_dict()}))
        print(f"Signed in. Saved to {config.AUTH_FILE} (readable only by you).")

    asyncio.run(run())


def set_pattern() -> None:
    print("Camera pattern: enter the dots in order as digits, 1-2-3 top row, 4-5-6 middle, 7-8-9 bottom.")
    print("A line that passes through a dot includes it (corner to corner across the middle passes 5).")
    digits = getpass.getpass("Pattern digits (hidden): ").strip()
    if not digits.isdigit() or not 4 <= len(digits) <= 9:
        sys.exit("Use 4 to 9 digits from 1 to 9.")
    config.write_private(config.CAMERA_FILE, f"PATTERN={digits}\n")
    print(f"Saved to {config.CAMERA_FILE} (readable only by you). Test it with: roborock-agent look")


def names(action: str, nickname: str | None, room: str | None) -> None:
    data = json.loads(config.NAMES_FILE.read_text()) if config.NAMES_FILE.exists() else {"aliases": {}}
    aliases = data.setdefault("aliases", {})
    if action == "set":
        if not (nickname and room and room.isdigit()):
            sys.exit('Usage: roborock-agent name set "my bedroom" <room number from `roborock-agent rooms`>')
        aliases[nickname.lower()] = int(room)
    elif action == "remove":
        aliases.pop((nickname or "").lower(), None)
    config.write_private(config.NAMES_FILE, json.dumps(data, indent=2) + "\n")
    print(json.dumps(aliases, indent=1))


def cloud_setup(url: str | None, token_stdin: bool) -> None:
    """Save Roborock Live's address (and, from stdin, its token) in the private cloud.env, keeping other lines."""
    env = config.read_env(config.CLOUD_FILE)
    if url:
        env["ROBOROCK_LIVE_URL"] = url.rstrip("/")
    if token_stdin:
        env["ROBOROCK_LIVE_TOKEN"] = sys.stdin.readline().strip()
    if url or token_stdin:
        config.write_private(config.CLOUD_FILE, "".join(f"{k}={v}\n" for k, v in env.items()))
    print(json.dumps({"url": env.get("ROBOROCK_LIVE_URL"), "token": "set" if env.get("ROBOROCK_LIVE_TOKEN") else "missing",
                      "file": str(config.CLOUD_FILE)}, indent=1))


def _read_photo_b64(photo_path: str | None) -> str | None:
    """Read a local reference photo in the CLI without ever passing its filesystem path to the helper."""
    if not photo_path:
        return None
    p = pathlib.Path(photo_path).expanduser()
    try:
        data = p.read_bytes()
    except OSError as exc:
        sys.exit(f"Cannot read reference photo: {exc}")
    if not data or len(data) > 20 * 1024 * 1024:
        sys.exit("Reference photo must be non-empty and at most 20 MB.")
    return base64.b64encode(data).decode("ascii")


def calibrate_cmd(
    points: list[str] | None,
    width: int,
    height: int,
    verify: bool,
    reset: bool,
) -> None:
    """Write, verify, or reset ~/.roborock-agent/calibration.json locally."""
    try:
        if reset:
            if config.CALIBRATION_FILE.is_symlink():
                raise projection.CalibrationError("Refusing to unlink a symlink calibration file.")
            removed = config.CALIBRATION_FILE.exists()
            config.CALIBRATION_FILE.unlink(missing_ok=True)
            print(json.dumps({"calibrated": False, "reset": removed, "file": str(config.CALIBRATION_FILE)}, indent=1))
            return
        if points:
            parsed = [projection.parse_calibration_pair(spec) for spec in points]
            model = projection.save_calibration_points(parsed, image_size=(width, height))
        else:
            model = projection.load_camera_model()
        hy = model.horizon_y()
        print(json.dumps({
            "calibrated": model.calibrated,
            "source": model.source,
            "file": str(config.CALIBRATION_FILE),
            "image_size": list(model.image_size),
            "horizon_y_px": round(hy, 2) if hy is not None else None,
            "reprojection_error_mm": model.reprojection_error_mm,
            "verified": bool(verify or points or model.calibrated),
        }, indent=1))
    except projection.CalibrationError as exc:
        print(json.dumps({"error": f"CalibrationError: {exc}"}, indent=1))
        sys.exit(1)


def _offline_names(raw_path: pathlib.Path) -> dict[str, dict[str, Any]]:
    """Room names for --from-raw: a rooms.json saved next to the blob, else the local nicknames."""
    sibling = raw_path.parent / "rooms.json"
    try:
        saved = json.loads(sibling.read_text()).get("rooms", {})
        names = {str(k): {"app_name": v.get("name"), "aliases": v.get("aliases", [])}
                 for k, v in saved.items() if isinstance(v, dict)}
        if names:
            return names
    except (OSError, ValueError, AttributeError):
        pass
    names: dict[str, dict[str, Any]] = {}
    try:
        aliases = json.loads(config.NAMES_FILE.read_text()).get("aliases", {})
        for nickname, seg in aliases.items():
            names.setdefault(str(seg), {"app_name": None, "aliases": []})["aliases"].append(nickname)
    except (OSError, ValueError, AttributeError):
        pass
    return names


def floorplan_cmd(out: str | None, from_raw: str | None, px_per_cell: int, calibrate: str | None = None,
                  no_dxf: bool = False) -> None:
    """Measured floor plan from the raw map grid. --from-raw runs here only: no helper, no sign-in."""
    from . import floorplan

    def fail(message: str) -> None:
        print(json.dumps({"error": message}, indent=1))
        sys.exit(1)

    if not 1 <= px_per_cell <= 32:
        fail("--px-per-cell must be between 1 and 32.")
    cal = None
    if calibrate is not None:  # checked before the robot is asked for anything
        try:
            cal = floorplan.parse_calibration(calibrate)
        except ValueError as exc:
            fail(str(exc))
    if from_raw:
        path = pathlib.Path(from_raw).expanduser()
        try:
            raw = path.read_bytes()
        except OSError as exc:
            fail(f"Cannot read raw map: {exc.strerror or exc}")
        names = _offline_names(path)
    else:
        result = call("floorplan", quiet=True)
        try:
            raw = base64.b64decode(result["raw_b64"], validate=True)
        except (KeyError, TypeError, ValueError):
            fail("The helper returned no usable raw map.")
        names = result.get("rooms") or {}
    try:
        summary = floorplan.export(raw, out, names, px_per_cell, calibrate=cal, dxf=not no_dxf)
    except ValueError as exc:
        fail(f"ValueError: {exc}")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


# ---- argument parsing -------------------------------------------------------------
def main() -> None:
    _main()


def _main() -> None:
    p = argparse.ArgumentParser(prog="roborock-agent", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("login", help="sign in with a code Roborock emails you")
    s.add_argument("email")
    sub.add_parser("set-pattern", help="save the camera pattern lock (needed for look)")
    s = sub.add_parser("name", help="room nicknames: set \"my bedroom\" 1 | remove \"my bedroom\" | list")
    s.add_argument("action", choices=["set", "remove", "list"])
    s.add_argument("nickname", nargs="?")
    s.add_argument("room", nargs="?")

    sub.add_parser("status", help="state, battery, cleaning mode, position and room")
    sub.add_parser("rooms", help="room numbers, app names and nicknames")
    s = sub.add_parser("floorplan", help="measured floor plan from the raw 50 mm map: rooms.json, floorplan.png/.svg/.dxf, map.raw.gz")
    s.add_argument("--out", metavar="DIR", help="new output folder (default ~/.roborock-agent/floorplans/<time>)")
    s.add_argument("--from-raw", metavar="FILE", help="rebuild offline from a saved map.raw.gz (no robot, no sign-in)")
    s.add_argument("--px-per-cell", type=int, default=8, metavar="N", help="picture pixels per 50 mm cell (1..32)")
    s.add_argument("--calibrate", metavar="\"X0,Y0 X1,Y1=MM\"",
                   help="one tape-measured wall: its two ends in map mm and its length; scales every size (0.9..1.1)")
    s.add_argument("--no-dxf", action="store_true", help="do not write floorplan.dxf")
    s = sub.add_parser("map", help="map picture with a mm grid (saved to a file) plus positions and rooms")
    s.add_argument("--room", help="crop to one room")
    s.add_argument("--zone", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"), help="draw a zone")
    sub.add_parser("look", help="photo from the front camera (saved to a file)")
    s = sub.add_parser("spot-inspect", help="stationary native-res frame, floor pre-screen, and 1:1 candidate crops")
    s.add_argument("--photo", help="optional local reference photo to rank candidate crops against")
    s = sub.add_parser("spot-scan", help="stationary 360-degree in-place pivot scan across 2..6 headings")
    s.add_argument("--headings", type=int, default=4, help="number of headings around 360 deg (2..6, default 4)")
    s.add_argument("--photo", help="optional local reference photo to rank candidate crops against")
    s = sub.add_parser("project-box", help="project a camera pixel box onto world map mm and a clean-zone rectangle")
    s.add_argument("box", nargs=4, type=float, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    s.add_argument("--margin-mm", type=int, default=300, help="clean-zone margin in mm around footprint (default 300)")
    s.add_argument("--from", dest="source", metavar="ID", help="inspection or scan ID from spot-inspect / spot-scan")
    s.add_argument("--heading", dest="heading_index", type=int, default=None, help="heading index from spot-scan")
    s = sub.add_parser("calibrate", help="write, verify, or reset camera-to-floor calibration.json")
    s.add_argument("--points", nargs=4, metavar="U,V=FWD,LEFT",
                   help="4 pixel-to-robot-floor-mm pairs, e.g. 400,500=500,200")
    s.add_argument("--width", type=int, default=1280, help="reference camera image width (default 1280)")
    s.add_argument("--height", type=int, default=720, help="reference camera image height (default 720)")
    s.add_argument("--verify", action="store_true", help="verify existing calibration.json")
    s.add_argument("--reset", action="store_true", help="remove calibration.json and revert to default profile")
    s = sub.add_parser("observe", help="read recent video as one labelled image")
    group = s.add_mutually_exclusive_group()
    group.add_argument("--wait", type=float, help="gather up to 6 seconds of new arrivals")
    group.add_argument("--before", metavar="ID", help="read older frames without opening video")
    group.add_argument("--end", action="store_true", help="forget this history and its images")
    s = sub.add_parser("steer", help="one visual step with automatic feedback")
    s.add_argument("speed", type=float, help="m/s, -0.3..0.3")
    s.add_argument("turn", type=float, help="deg/s, -90..90, positive = left")
    s.add_argument("ms", type=int, help="100..1000")
    s.add_argument("--from", dest="source", required=True, metavar="ID")
    sub.add_parser("camera-off", help="turn the camera off now")
    s = sub.add_parser("watch", help="open a live page: camera, map and the agent's commands (this machine only)")
    s.add_argument("--no-open", action="store_true", help="print the address without opening a browser")

    s = sub.add_parser("go-to", help="drive to a room or map point; the robot plans the route")
    s.add_argument("room", nargs="*")
    s.add_argument("--x", type=int)
    s.add_argument("--y", type=int)
    s = sub.add_parser("approach", help="glide smoothly to an open-floor standoff point short of a target")
    s.add_argument("--room", help="target room name")
    s.add_argument("--x", type=int, help="target x in map mm")
    s.add_argument("--y", type=int, help="target y in map mm")
    s.add_argument("--stop-at-mm", type=int, default=1000, help="standoff distance in mm (300..2500, default 1000)")
    s.add_argument("--step-mm", type=int, default=None, help="optional stepped hop size in mm (200..2000)")
    s.add_argument("--max-hops", type=int, default=12, help="max hops in stepped mode (1..25, default 12)")
    s = sub.add_parser("vantage-points", help="well-spaced open-floor viewpoints covering a room")
    s.add_argument("--room", required=True, help="room name")
    s.add_argument("--max-points", type=int, default=3, help="maximum viewpoints (1..8, default 3)")
    s.add_argument("--min-spacing-mm", type=int, default=1800, help="minimum spacing in mm (300..6000, default 1800)")
    s = sub.add_parser("move", help="one manual burst: move SPEED [TURN] [MS]")
    s.add_argument("speed", type=float, help="m/s, -0.3..0.3, negative = reverse")
    s.add_argument("turn", type=float, nargs="?", default=0.0, help="deg/s, -90..90, positive = left")
    s.add_argument("ms", type=int, nargs="?", default=1000, help="100..3000")
    sub.add_parser("stop", help="stop now: end manual driving, or pause a job")
    sub.add_parser("cancel", help="abort a paused or active job without docking")
    sub.add_parser("dock", help="go back to the dock")

    s = sub.add_parser("mode", help="set cleaning mode, suction, water and route")
    s.add_argument("mode", nargs="?", choices=["vacuum", "mop", "vac_and_mop"])
    s.add_argument("--suction", choices=["quiet", "balanced", "turbo", "max", "max_plus"])
    s.add_argument("--water", choices=["off", "low", "medium", "high"])
    s.add_argument("--route", choices=["standard", "deep", "deep_plus", "fast"])
    s = sub.add_parser("clean-room", help="clean one room")
    s.add_argument("room", nargs="+")
    s.add_argument("--repeats", type=int, default=1)
    s = sub.add_parser("clean-zone", help="clean a rectangle in map mm")
    s.add_argument("zone", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"))
    s.add_argument("--repeats", type=int, default=1)
    s = sub.add_parser("clean-here", help="clean a square around the robot")
    s.add_argument("--size", type=int, default=1000, help="side in mm (default 1000)")
    s.add_argument("--repeats", type=int, default=1)
    sub.add_parser("spot", help="Roborock's built-in spot clean around the robot")
    s = sub.add_parser("coverage", help="how much of a zone the last job covered, with missed cells in red")
    s.add_argument("zone", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"))
    s = sub.add_parser("wait", help="wait until the current job ends")
    s.add_argument("--timeout", type=int, default=900, help="seconds (default 900)")
    sub.add_parser("quit", help="stop the background helper now")

    s = sub.add_parser("cloud", help="set up Roborock Live (the CodePress App): show or save its address and token")
    s.add_argument("--url", help="the App backend's external access URL, ending in /proxy")
    s.add_argument("--token-stdin", action="store_true", help="read the external access token from stdin")
    sub.add_parser("serve", help="the waker: start the helper for pending remote video requests (runs until stopped)")
    s = sub.add_parser("service", help="run the waker at login: install | uninstall | status")
    s.add_argument("action", choices=["install", "uninstall", "status"])

    a = p.parse_args()
    if a.cmd == "login":
        return login(a.email)
    if a.cmd == "set-pattern":
        return set_pattern()
    if a.cmd == "name":
        return names(a.action, a.nickname, a.room)
    if a.cmd == "cloud":
        return cloud_setup(a.url, a.token_stdin)
    if a.cmd == "calibrate":
        return calibrate_cmd(a.points, a.width, a.height, a.verify, a.reset)
    if a.cmd == "floorplan":
        return floorplan_cmd(a.out, a.from_raw, a.px_per_cell, a.calibrate, a.no_dxf)
    if a.cmd == "serve":
        from . import cloud
        return cloud.serve()
    if a.cmd == "service":
        from . import cloud
        print(json.dumps(cloud.service(a.action), indent=1))
        return
    if a.cmd == "quit":
        if _helper_alive():
            print(json.dumps(asyncio.run(_request("quit", {}))["result"]))
        else:
            print('{"helper": "not running"}')
        return
    if a.cmd == "observe":
        return call("observe", wait=a.wait, before=a.before, end=a.end or None)
    if a.cmd == "spot-inspect":
        return call("spot-inspect", photo_b64=_read_photo_b64(a.photo))
    if a.cmd == "spot-scan":
        return call("spot-scan", headings=a.headings, photo_b64=_read_photo_b64(a.photo))
    if a.cmd == "project-box":
        return call("project-box", box=a.box, margin_mm=a.margin_mm,
                    heading=a.heading_index, **({"from": a.source} if a.source is not None else {}))
    if a.cmd == "steer":
        return call("steer", speed=a.speed, turn=a.turn, ms=a.ms, **{"from": a.source})
    if a.cmd == "map":
        return call("map", room=a.room, zone=a.zone)
    if a.cmd == "watch":
        url = call("watch", quiet=True)["url"]
        print(json.dumps({"url": url}, indent=1))
        if not a.no_open:
            import webbrowser
            webbrowser.open(url)
        return
    if a.cmd == "go-to":
        return call("go-to", room=" ".join(a.room) or None, x=a.x, y=a.y)
    if a.cmd == "approach":
        return call("approach", room=a.room, x=a.x, y=a.y,
                    stop_at_mm=a.stop_at_mm, step_mm=a.step_mm, max_hops=a.max_hops)
    if a.cmd == "vantage-points":
        return call("vantage-points", room=a.room, max_points=a.max_points, min_spacing_mm=a.min_spacing_mm)
    if a.cmd == "move":
        return call("move", speed=a.speed, turn=a.turn, ms=a.ms)
    if a.cmd == "mode":
        return call("mode", mode=a.mode, suction=a.suction, water=a.water, route=a.route)
    if a.cmd == "clean-room":
        return call("clean-room", room=" ".join(a.room), repeats=a.repeats)
    if a.cmd == "clean-zone":
        return call("clean-zone", zone=a.zone, repeats=a.repeats)
    if a.cmd == "clean-here":
        return call("clean-here", size=a.size, repeats=a.repeats)
    if a.cmd == "coverage":
        return call("coverage", zone=a.zone)
    if a.cmd == "wait":
        return call("wait", timeout=a.timeout)
    return call(a.cmd)


if __name__ == "__main__":
    main()
