# roborock-agent

Let an AI agent see through and drive your Roborock robot vacuum.

Tell your agent "go clean under the bed" or "there's a spill by the fridge, here's a photo", and it can drive the robot there with the camera and map, clean the spot in the right mode, and check that the area really got covered.

It is a command line tool plus a [Claude Code skill](skill/roborock/SKILL.md). Nothing sits in your agent's context until you ask about the robot, and the background helper that holds the robot connection quits after 10 idle minutes.

> Unofficial. Not affiliated with or endorsed by Roborock. Camera and remote-driving support comes from the reverse-engineered protocol in [python-roborock](https://github.com/Python-roborock/python-roborock) and may break with a firmware update.

## What it can do

- **See**: front camera stills, recent frames in one labelled image, and a map picture with a millimetre grid the agent can read coordinates from.
- **Drive**: go to a room or map point (the robot plans the route), or short manual bursts for the last metre.
- **Clean**: a room, a rectangle, a square around the robot, or a spot clean, in vacuum, mop or vacuum-and-mop mode with chosen suction and water.
- **Check**: how much of an area the last job's path actually covered, with missed cells marked red on the map.
- **Watch**: `roborock-agent watch` opens a live page with the camera stream, the map with the robot's position, its status, and agent activity, so you see what the agent sees. It is served on 127.0.0.1 only, never on your network.

Tested on a Roborock Qrevo Edge 3 Pro (`roborock.vacuum.a296`). Robots using Roborock's V1 protocol with a camera should work; robots without a camera can still use status, maps, navigation and cleaning. The visual steering workflow below has only been exercised offline.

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
observe [--wait SECONDS | --before ID | --end] | steer SPEED TURN MS --from ID
go-to NAME | go-to --x X --y Y | move SPEED [TURN] [MS] | stop | dock
mode [vacuum|mop|vac_and_mop] [--suction ...] [--water ...] [--route ...]
clean-room NAME | clean-zone X0 Y0 X1 Y1 | clean-here [--size MM] | spot
wait [--timeout S] | coverage X0 Y0 X1 Y1 | quit
cloud [--url URL] [--token-stdin] | serve | service install|uninstall|status
```

Legacy `move` is capped at 0.3 m/s, 90°/s and 3 seconds. Visual `steer` rejects requests outside ±0.3 m/s, ±90°/s and 100–1000 ms. Positive turns go left.

You can run `stop` from another terminal during `move` or `steer`. Once the helper receives it, it interrupts the startup or burst wait, cancels pending manual moves and requests an end to manual driving. Outside manual mode, `stop` pauses the robot. Treat an interruption as possible motion even when the command reports an error.

A write already in progress can delay `stop`. A connection failure or cloud rate limit can leave the stop unconfirmed. The helper reports the error and does not retry the write. After an unconfirmed manual command, the helper blocks further moves until a successful `stop`. Check the robot before driving again. A successful reply confirms the command only. There is no guaranteed physical stopping time or distance.

## Steer by sight

Only use images you are authorized to capture and share. Reading a sheet with an agent sends that image to its configured model. Observation adds no continuous upload or automatic model calls. Existing Live viewers can still see their own video and motion activity.

1. Run `roborock-agent observe` while safely idle, before starting navigation. Open the one JPEG under `image` and choose a visible landmark. You do not need `watch`. Opening Live alone never starts a history.
2. Optionally use `go-to Hall` for a broad destination. During travel, `observe --wait 2` gathers two seconds of new arrivals (range 0–6). Plain `observe` returns as soon as a fresh sample is available. Neither waits for arrival. Read left to right, top to bottom. A passing landmark may already be gone in the last tile. Use `observe --before ID` with the returned `before` cursor for older evidence only. This cannot open the camera or authorize motion.
3. Stop navigation with `stop`, check `status` and confirm a safe handover. Allow the 30-second job grace from dispatch. If position matters, request a fresh `map` after confirmed arrival. Observe again and inspect the newest view for a clear path.
4. For **one** step, supply the latest result's `from` value, for example `roborock-agent steer 0 30 400 --from ID` for a short left turn. A reference expires 10 seconds after receipt, works once and cannot survive a stop, competing control, session change or superseding read. A feed more than one second behind also prevents steering.
5. Read the returned sheet before deciding anything else. It shows a fresh pre-command view, available intermediate samples and a newer arrival after settling. Check `motion` (`sent`, `interrupted`, `failed`, `uncertain`) separately from `evidence`. Even `sent` only confirms the reply. The small-image comparison (`view_change`) can be fooled by lighting and scene movement. It cannot measure angle, distance, safety or arrival. Stop on obstacles, ambiguity, little change or missing feedback. After lost feedback or an inconclusive or unchanged view, steering requires stop and a new assessment. Never resend or fall back to blind movement.
6. `stop` ends manual control or pauses a job. `observe --end` forgets just this history and its sheets. `camera-off` separately requests a guarded preview shutdown.

### Timing, retention and recovery

The helper samples the shared decoded stream about twice a second regardless of CLI latency or model thinking time. It can sample more densely during a burst. Slow conversions drop frames. Up to 48 thumbnails (480 × 300 maximum) cover up to 24 seconds in memory. Each JPEG has at most 12 actual samples. Labels and `offsets_s` use helper receipt time relative to the newest tile or, for steering, command dispatch. They cannot establish exposure times. Check `newest_age_s`, `gaps_after`, `truncated` and `status`. An empty result has no image. Post-settle evidence waits at most two seconds.

The helper keeps the last eight sheets in private output (0600). Read each promptly. Ending observation, 120 seconds without an observation or steering request, preview replacement, successful camera-off or orderly shutdown clears the history and sheets. Sampling never extends camera idle time. After a crash, files can remain until the next helper start cleans them. Old IDs no longer work. Verify the robot is stopped before starting again. No camera, an old helper or unavailable video means no visual steering. Use matching CLI, skill and helper versions. Roll back together only when safely idle after ending observation and closing viewers.

For an offline rehearsal in an existing development environment with dependencies available, run `PYTHONPATH=src python -m unittest discover -s tests -p test_journey.py -v`. Each run varies synthetic scenes, uses a temporary home and a simulated robot behind a Unix socket, and reads the real CLI's JPEGs with Pillow. Set `SYNTHETIC_SHEETS` to an existing private scratch directory to retain the synthetic sheets locally. This measures local tools only. No Claude session or physical device takes part.

## Watch from anywhere (optional)

`watch` is local to your machine. To watch from your phone or another network, the helper can stream to a web page you host, such as a private CodePress App ("Roborock Live"), whose backend implements a small handshake API (`/api/roborock_live/...`: `stream/offer`, `stream/answer`, `helper/poll`, `helper/answer`, `ingest`, `live`).

1. Save the backend's address and token: `roborock-agent cloud --url https://…/proxy`, then `roborock-agent cloud --token-stdin` (or write `ROBOROCK_LIVE_URL` and `ROBOROCK_LIVE_TOKEN` into `~/.roborock-agent/cloud.env`).
2. Run the waker at login: `roborock-agent service install` (launchd on macOS, a systemd user service on Linux; on Windows, which is not supported for the waker, run `roborock-agent serve` yourself).

Opening the page wakes the helper, which connects to the robot and normally turns on the camera. Video goes straight from your machine to the browser over WebRTC at the camera's own rate (about 12 frames a second on a Qrevo Edge); the backend only passes the handshake, status, map and a still picture. Networks that block direct connections (some phone carriers) fall back to the still picture. The waker makes one small request every few seconds and never talks to the robot.

### What camera-off does

`roborock-agent camera-off` ends the shared preview and prevents background restarts, even if the preview was already closed. A private marker in this agent home survives helper restarts. Status and maps still work. Live polls, fallback stills, old peers and automatic local stream retries cannot turn the camera back on. Previously delivered images can remain visible and cannot be recalled. An ordinary idle timeout leaves automatic recovery enabled.

- To resume locally, run a new `roborock-agent observe`, `roborock-agent look` or `roborock-agent watch`. This includes `watch --no-open`. Reloading the local viewer alone cannot reopen the camera.
- A new valid Live video offer can also resume the preview. The helper sees only an offer ID and SDP. It ignores offers from polls already in flight at shutdown and remembers the most recent 512 offer IDs as hashes across camera-off. An older pending offer first seen afterward can look new. Opening the page, a cloud-busy retry, or up to two retries after unclaimed offers expire (30 seconds each) can produce new IDs without a person pressing Start. Close Live viewers if you want to avoid these requests.
- Reopening requires a safe idle state and a successful preview start. If a job or unknown state prevents a stop, the command reports failure. If saving the marker fails, the running helper keeps the camera off, but a restart may lose that protection. Retry `camera-off` after fixing storage.

Use an updated CLI and helper together. Older helpers ignore the marker and can restart video on polls. Close viewers before rolling back.

## Refresh and recovery

The CLI and waker share one helper per `ROBOROCK_AGENT_HOME`. They wait for the same startup even on a slow connection. The helper releases its lock on exit, and the next start can replace a leftover socket.

- `status` reads the robot state over the local network when available. Position and room come from the last successful map and can be older than the battery or state. Both are unknown until a map is available. `map_age_s` is null until then. `map_fresh` requires a position sampled during known stationary state, at most 15 seconds old, with no intervening job or control invalidation. A mid-trip map cannot verify arrival.
- Local and remote viewers share a map. The first refresh waits for camera setup to finish or proceeds without a camera. The helper refreshes about once a minute while watched and keeps the previous picture if a read fails. The fallback still updates about every ten seconds when new frames are arriving.
- `rooms`, `map`, `coverage`, and commands that look up a target request a fresh map. They can share a read already in progress. If a fresh map is unavailable, the command fails. The helper never uses a saved picture to pick a destination or retries a movement command on another connection.
- Viewers and `look` share one preview through the first frame. During a job or when the robot state is unknown, the helper leaves the preview alone. If the camera was off, wait until the job finishes to open it.
- A robot cloud timeout pauses cloud requests for 75 seconds, including across helper restarts. Local commands and working video can continue. During recovery, status can include `cloud_retry_s`, the whole seconds remaining when sampled. The helper can resume map refreshes and camera setup once the pause ends. A viewer whose video request failed can then request video again.

## How it works

- `python-roborock` connects to the robot over your local network or Roborock's cloud.
- When the helper has a V1 connection to the robot on the local network, it starts and stops the camera over that connection. It uses only local IPv4 addresses for the robot's WebRTC offer and skips the TURN lookup. The robot and helper must be able to exchange video directly. Discovery and map reads can still use Roborock's cloud.
- If there is no local connection at startup, the preview uses paced cloud signaling with STUN and TURN. Each preview keeps its original transport. If local setup fails, the helper waits 15 seconds before another attempt and never resends the camera password over the cloud as a fallback. If the local connection drops after the robot acknowledges a start, cleanup waits for a safe local connection.
- `go-to` uses the robot's own go-to-point navigation; room targets are picked well inside the room's floor on the map.
- The live viewer is an aiohttp server inside the helper: an MJPEG stream of the camera and a page polling status and the map. While it is open the helper does not idle out and the camera stays on unless explicitly closed. Change the port with `ROBOROCK_AGENT_PORT` (default 8765).
- Live video to a browser re-sends each robot frame on a separate WebRTC connection per viewer (`stream.py`). If the stream stalls while someone watches, the helper can restart it once the robot is idle.
- Coverage compares the cleaning path the robot reports with the floor cells of the rectangle.

## License

MIT
