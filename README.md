# roborock-agent

Let an AI agent see through and drive your Roborock robot vacuum.

Tell your agent "go clean under the bed" or "there's a spill by the fridge, here's a photo", and it can drive the robot there with the camera and map, clean the spot in the right mode, and check that the area really got covered.

It is a command line tool plus a [Claude Code skill](skill/roborock/SKILL.md). Nothing sits in your agent's context until you ask about the robot, and the background helper that holds the robot connection quits after 10 idle minutes.

> Unofficial. Not affiliated with or endorsed by Roborock. Camera and remote-driving support comes from the reverse-engineered protocol in [python-roborock](https://github.com/Python-roborock/python-roborock) and may break with a firmware update.

## What it can do

- **See**: photos from the front camera, and a map picture with a millimetre grid the agent can read coordinates from.
- **Drive**: go to a room or map point (the robot plans the route), or short manual bursts for the last metre.
- **Clean**: a room, a rectangle, a square around the robot, or a spot clean, in vacuum, mop or vacuum-and-mop mode with chosen suction and water.
- **Check**: how much of an area the last job's path actually covered, with missed cells marked red on the map.
- **Watch**: `roborock-agent watch` opens a live page with the camera stream, the map with the robot's position, its status, and every command the agent sends, so you see what the agent sees. It is served on 127.0.0.1 only, never on your network.

Tested on a Roborock Qrevo Edge 3 Pro (`roborock.vacuum.a296`). Robots using Roborock's V1 protocol with a camera should work; robots without a camera can do everything except `look`.

## Install

Requires Python 3.11+. Works on macOS and Linux; not available on Windows yet (the helper uses a Unix socket).

```sh
uv tool install git+https://github.com/codepressdev/roborock-agent
# or: pipx install git+https://github.com/codepressdev/roborock-agent
```

Set up:

```sh
roborock-agent login you@example.com     # Roborock emails you a code
roborock-agent set-pattern               # the camera pattern lock from the Roborock app, as digits
roborock-agent rooms                     # see room numbers and names
roborock-agent name set "my bedroom" 1   # optional nicknames
```

Add the skill to Claude Code:

```sh
mkdir -p ~/.claude/skills && cp -r skill/roborock ~/.claude/skills/
```

Your sign-in, camera pattern, nicknames and pictures live in `~/.roborock-agent` (override with `ROBOROCK_AGENT_HOME`), readable only by you.

## Commands

```
status | rooms | map [--room NAME] [--zone X0 Y0 X1 Y1] | look | camera-off | watch [--no-open]
go-to NAME | go-to --x X --y Y | move SPEED [TURN] [MS] | stop | dock
mode [vacuum|mop|vac_and_mop] [--suction ...] [--water ...] [--route ...]
clean-room NAME | clean-zone X0 Y0 X1 Y1 | clean-here [--size MM] | spot
wait [--timeout S] | coverage X0 Y0 X1 Y1 | quit
cloud [--url URL] [--token-stdin] | serve | service install|uninstall|status
```

Manual driving is capped at 0.3 m/s, 90°/s and 3-second bursts.

## Watch from anywhere (optional)

`watch` is local to your machine. To watch from your phone or another network, the helper can stream to a web page you host, such as a private CodePress App ("Roborock Live"), whose backend implements a small handshake API (`/api/roborock_live/...`: `stream/offer`, `stream/answer`, `helper/poll`, `helper/answer`, `ingest`, `live`).

1. Save the backend's address and token: `roborock-agent cloud --url https://…/proxy`, then `roborock-agent cloud --token-stdin` (or write `ROBOROCK_LIVE_URL` and `ROBOROCK_LIVE_TOKEN` into `~/.roborock-agent/cloud.env`).
2. Run the waker at login: `roborock-agent service install` (launchd on macOS, a systemd user service on Linux; on Windows, which is not supported for the waker, run `roborock-agent serve` yourself).

Opening the page wakes the helper, which connects to the robot and turns on the camera. Video goes straight from your machine to the browser over WebRTC at the camera's own rate (about 12 frames a second on a Qrevo Edge); the backend only passes the handshake, status, map and a still picture. Networks that block direct connections (some phone carriers) fall back to the still picture. The waker makes one small request every few seconds and never talks to the robot.

## How it works

- `python-roborock` connects to the robot over your local network or Roborock's cloud.
- The camera is a WebRTC stream, signalled through Roborock's cloud, received with `aiortc`. The robot ignores large offers, so only IPv4 candidates are sent.
- `go-to` uses the robot's own go-to-point navigation; room targets are picked well inside the room's floor on the map.
- The live viewer is an aiohttp server inside the helper: an MJPEG stream of the camera and a page polling status and the map. While it is open the camera stays on and the helper does not idle out; change the port with `ROBOROCK_AGENT_PORT` (default 8765).
- Live video to a browser re-sends each robot frame on a separate WebRTC connection per viewer (`stream.py`). If the robot's stream stalls while someone watches, the camera is restarted.
- Coverage compares the cleaning path the robot reports with the floor cells of the rectangle.

## License

MIT
