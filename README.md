# roborock-agent

Let an AI agent see through and drive your Roborock robot vacuum.

Tell your agent "go clean under the bed" or "there's a spill by the fridge, here's a photo", and it can drive the robot there with the camera and map, clean the spot in the right mode, and check that the area really got covered.

It is a command line tool plus a [Claude Code skill](skill/roborock/SKILL.md). Nothing sits in your agent's context until you ask about the robot, and the background helper that holds the robot connection quits after 10 idle minutes.

> Unofficial. Not affiliated with or endorsed by Roborock. Camera and remote-driving support comes from the reverse-engineered protocol in [python-roborock](https://github.com/Python-roborock/python-roborock) and may break with a firmware update.

## What it can do

- **See**: front camera stills, stationary native-resolution 1:1 spot crops (`spot-inspect`), 360° in-place pivot scans (`spot-scan`), recent frames in one labelled image, and a map picture with a millimetre grid the agent can read coordinates from.
- **Drive**: smooth single-glide open-floor standoff approaches (`approach`), well-spaced room viewpoints (`vantage-points`), room or point navigation (`go-to`), safe paused-job teardown (`cancel` / automatic `app_stop`), or short manual bursts when needed.
- **Project & Clean**: project a verified camera pixel box from the robot's own camera + fresh LiDAR pose onto exact map millimetres (`project-box` + optional 4-point `calibrate`), then clean a room, a rectangle (`clean-zone`), a square around the robot, or a spot clean in vacuum, mop or vacuum-and-mop mode.
- **Check**: how much of an area the last job's path actually covered, with missed cells marked red on the map, plus post-clean `spot-inspect` verification.
- **Watch**: `roborock-agent watch` opens a live page on this machine with the camera stream, the map with the robot's position, its status, and agent activity, so you see what the agent sees. It is served on 127.0.0.1 only, never on your network.

Tested on a Roborock Qrevo Edge 3 Pro (`roborock.vacuum.a296`). Robots using Roborock's V1 protocol with a camera should work; robots without a camera can still use status, maps, navigation and cleaning. The visual steering and closed-loop spot-cleanup workflows below have only been exercised offline.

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
floorplan [--out DIR] [--from-raw FILE] [--px-per-cell N] [--calibrate "X0,Y0 X1,Y1=MM"] [--no-dxf]
spot-inspect [--photo FILE] | spot-scan [--headings N] [--photo FILE]
project-box LEFT TOP RIGHT BOTTOM [--margin-mm MM] [--from ID] [--heading N]
calibrate [--points U,V=FWD,LEFT ...] [--width W] [--height H] [--verify] [--reset]
observe [--wait SECONDS | --before ID | --end] | steer SPEED TURN MS --from ID
go-to NAME | go-to --x X --y Y | approach [--room NAME | --x X --y Y] [--stop-at-mm MM] [--step-mm MM] [--max-hops N]
vantage-points --room NAME [--max-points N] [--min-spacing-mm MM]
move SPEED [TURN] [MS] | stop | cancel | dock
mode [vacuum|mop|vac_and_mop] [--suction ...] [--water ...] [--route ...]
clean-room NAME [--repeats N] | clean-zone X0 Y0 X1 Y1 [--repeats N] | clean-here [--size MM] [--repeats N] | spot
wait [--timeout S] | coverage X0 Y0 X1 Y1 | quit
cloud [--url URL] [--token-stdin] | serve | service install|uninstall|status
```

Legacy `move` is capped at 0.3 m/s, 90°/s and 3 seconds. Visual `steer` rejects requests outside ±0.3 m/s, ±90°/s and 100–1000 ms. Positive turns go left.

You can run `stop` from another terminal during `move` or `steer`. Once the helper receives it, it interrupts the startup or burst wait, cancels pending manual moves and requests an end to manual driving. Outside manual mode, `stop` pauses the robot. Treat an interruption as possible motion even when the command reports an error.

A write already in progress can delay `stop`. A connection failure or cloud rate limit can leave the stop unconfirmed. The helper reports the error and does not retry the write. After an unconfirmed manual command, the helper blocks further moves until a successful `stop`. Check the robot before driving again. A successful reply confirms the command only. There is no guaranteed physical stopping time or distance.

## Floor plan

`roborock-agent floorplan` turns the robot's raw 50 mm LiDAR map (the grid itself, not the rendered map picture) into a measured floor plan. It only reads the map: it sends no cleaning or driving command and leaves the camera alone. It writes a new private folder (mode 0700, files 0600), by default `~/.roborock-agent/floorplans/<YYYYmmdd-HHMMSS>/`:

- `rooms.json`: for each room, its app name and nicknames, area in m² and ft², width × depth along the house's own walls, perimeter, bounding box in map millimetres, neighbouring rooms and its straightened outline (`plan_polygon_mm`, plus `plan_holes_mm` for islands over 0.25 m²). It also holds house totals, the house's dominant wall angle, the plan's rotation (`plan.rotation_deg`), the scale (`scale_factor` and `scale_source`), every doorway (`doorways`: the two rooms, width in mm and feet-inches, centre in map millimetres and in the plan) and the floor the robot left out of every room (`unassigned_floor`, for example a hallway).
- `floorplan.svg`: a clean vector plan at true scale (1 unit = 1 mm), turned so the house's main walls run horizontally. It has straightened room outlines, wall strokes with gaps at doorways, room names with width × depth and area in metric and imperial, a width and a depth dimension line per room, unassigned floor in a neutral tint, a 1 m scale bar, the dock and carpet hatching. Label sizes follow each room's size and never drop below a size that stays readable with the whole house in view, so it works zoomed out and zoomed in.
- `floorplan.dxf`: the same plan as an ASCII DXF R12 file in millimetres (`$INSUNITS` 4), for CAD or for lining up with an iPhone RoomPlan scan. It has layers `WALLS`, `ROOMS`, `DOORS` (a line across each doorway) and `TEXT`. Leave it out with `--no-dxf`.
- `floorplan.png`: a true-scale picture (`--px-per-cell` pixels per 50 mm cell, default 8) with walls, tinted rooms, lightly hatched carpet, room labels in metres and feet-inches, a 1 m scale bar and the dock.
- `map.raw.gz`: the raw map, so you can rebuild later with `floorplan --from-raw FILE`. That runs entirely on this machine, with no helper and no sign-in, and reuses the room names saved in a `rooms.json` next to the file.

The command prints JSON with the file paths, house totals, scale factor, plan rotation, doorways and a summary of each room.

How the plan is straightened:

- Each room's outline is traced from its map cells and simplified (Douglas–Peucker, tolerance one cell).
- An edge is snapped to the house's main axes only when it is within ±10° of them, so a diagonal wall stays diagonal. Short ±1-cell wiggles and rounded corners are smoothed out, but a step of two cells (100 mm) or more is kept when the wall runs straight on both sides of it.
- Each wall is then refitted to every cell along it, and corners are where the walls meet.
- A doorway is where two rooms, or a room and unassigned floor, touch with no wall cell between them (directly, or across at most two unassigned cells). Openings narrower than 300 mm are ignored as noise.

`--calibrate "X0,Y0 X1,Y1=MM"` corrects the overall scale from one tape measurement. Give the two ends of a wall in map millimetres (as `map` and `rooms.json` show them) and its tape length, for example `--calibrate "5000,8200 8600,8200=3650"`. The command works out one factor (tape length ÷ map distance). It applies that factor to every exported length, area (by its square), plan polygon and DXF coordinate, and records it in `rooms.json`. Factors outside 0.9–1.1 are refused and nothing is written. Robot map coordinates (`bbox_mm`, `label_mm`, `dock_mm`, doorway `centre_mm`) are not scaled, so they still match the robot's own map.

Accuracy limits:

- Each edge is accurate to about one map cell, ±50 mm.
- A sofa, bed or cabinet standing against a wall hides that wall from the LiDAR, so the room can measure small. Widths and depths use trimmed extents (2nd to 98th percentile along each axis) so a few stray cells do not inflate them.
- Rooms come from the robot's own room division in the Roborock app. With no rooms, only house totals are measured and `warnings` says so.
- Check any size that matters with a tape measure or an iPhone RoomPlan scan.

## Closed-loop spot cleanup

For a spill or mess described by text or a phone photo, separate the **coarse initial photo guess** from **exact robot-camera lock-on**:

1. **Coarse approach (single smooth glide):** Infer the room and rough landmark from the photo and `map [--room NAME]` (or list open-floor viewpoints with `vantage-points --room NAME`), then run `roborock-agent approach --x X --y Y --stop-at-mm 1000` (or `--room NAME`) for one continuous smooth LiDAR glide to an open-floor standoff ~1.0 m short. If a prior job was `paused`, `approach`, `go-to`, and cleaning commands automatically send `app_stop` and confirm `idle` first so firmware never falls back to a whole-home clean; `cancel` aborts a paused or active job explicitly without docking.
2. **Stationary inspect and miss recovery:** Run `roborock-agent spot-inspect [--photo FILE]` while stationary to pre-screen the floor locally and save an annotated overview plus 1:1 native-resolution crops (`0600` files in this machine's private sheet directory; reference photo paths are never sent to the helper or logged in Live). If the arrival heading faces away or the photo guess was 1–2 m off, run stationary 360° `roborock-agent spot-scan --headings 4 [--photo FILE]`. If all 360° at Vantage 1 is clear, glide smoothly to Vantage 2/3 from `vantage-points` (stopping to ask after at most 3 vantages). If spotted at `1.8–2.8 m` (`reapproach_only: true`), make one smooth `approach` glide to its `reapproach_mm` 1.0 m standoff and inspect again.
3. **Stationary crop decision and projection:** Read the 1:1 crop once to classify dry debris (`vacuum`), dried stain (`mop`), or wet liquid / cable / pet hazard (`stop` / `cancel` and alert the person — never vacuum liquids). Once confirmed safe within 1.8 m, run `roborock-agent project-box LEFT TOP RIGHT BOTTOM --from ID [--heading K] [--margin-mm 300]` to map the pixel box from the **robot's own camera + fresh stationary LiDAR pose** into a padded `[x0, y0, x1, y1]` zone (minimum 600×600 mm by default; stale poses and horizon boxes are refused). With `--from`, an inspection up to 120 s old still works while the robot stayed put: the helper re-reads status and map and refuses if anything moved, or if the pose drifted more than 50 mm or 5°. If `spot-scan` returns a `warning`, its headings are unverified: run it again before projecting. Optional 4-point local floor calibration can be stored on this machine with `roborock-agent calibrate --points ...`.
4. **Targeted clean and coverage:** Run `mode` (`vacuum` or `mop`), `clean-zone X0 Y0 X1 Y1 --repeats 2`, `wait`, and `coverage X0 Y0 X1 Y1`.
5. **Post-clean check and dock:** Run a post-clean `spot-inspect` to confirm the mess cleared, then `observe --end` (if observation was used), `camera-off`, and `dock`.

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

For offline rehearsals in an existing development environment on this local machine with dependencies available, run `PYTHONPATH=src python -m unittest discover -s tests -p "test_*journey.py" -v` (covering both `test_journey.py` for visual steering and `test_spot_journey.py` for the closed-loop spot-cleanup workflow). Each run varies synthetic scenes, uses a temporary home and a simulated robot behind a Unix socket, and reads the real CLI's JPEGs with Pillow. Set `SYNTHETIC_SHEETS` to an existing private scratch directory to retain the synthetic sheets locally. This measures local tools only. No Claude session or physical device takes part.

## Watch from anywhere (optional)

The local `watch` command and remote viewing have separate controls. Remote viewing needs a compatible page, backend, helper and waker. The backend must require a signed-in staff viewer for page requests and machine authentication for helper requests. Use the v2 viewing protocol under `/api/roborock_live/v2/` and keep the existing `/ingest` endpoint for status, activity and maps.

1. Save the backend's address and token: `roborock-agent cloud --url https://…/proxy`, then `roborock-agent cloud --token-stdin` (or write `ROBOROCK_LIVE_URL` and `ROBOROCK_LIVE_TOKEN` into `~/.roborock-agent/cloud.env`).
2. Run the waker at login: `roborock-agent service install` (launchd on macOS, a systemd user service on Linux; on Windows, which is not supported for the waker, run `roborock-agent serve` yourself).

Opening or restoring the page shows the last available status, map and activity. These can be stale. Only an explicit request for video can wake the helper. The waker checks for a pending request every few seconds and never talks to the robot.

One remote viewer at a time can request video. The active page must confirm a fresh challenge for this helper and camera generation. The helper negotiates a direct WebRTC connection, waits for the sender to request frames and rechecks the lease before accessing the camera. No camera stills are sent to the backend.

Stopping ends this remote session. Closing the page or losing connectivity can leave cleanup pending until the lease expires. The helper closes a preview it started solely for this session when safe. Local viewing may continue. Already dispatched requests and delivered frames cannot be recalled, and ending the session does not confirm physical shutdown.

If setup times out, frames stall, or a lease is lost, request video again when ready. There is no automatic restart or fallback image. Check version compatibility, robot availability and whether the network permits direct WebRTC connections. Wait out any reported cloud cooldown before trying again.

### What camera-off does

`roborock-agent camera-off` ends the shared preview and prevents background restarts, even if the preview was already closed. A private marker in this agent home survives helper restarts. Status and maps still work. Remote polls, old peers and automatic local stream retries cannot turn the camera back on. Previously delivered images can remain visible and cannot be recalled. An ordinary idle timeout leaves local recovery enabled.

- To resume locally, run a new `roborock-agent observe`, `roborock-agent look` or `roborock-agent watch`. This includes `watch --no-open`. Reloading the local viewer alone cannot reopen the camera.
- A new remote request can open a preview with fresh confirmation. It leaves local automatic retries suppressed. A local camera-off request invalidates outstanding remote work, including setup in progress. A helper restart requires a new challenge.
- Reopening requires a safe idle state and a successful preview start. If a job or unknown state prevents a stop, the command reports failure. If saving the marker fails, the running helper keeps the camera off, but a restart may lose that protection. Retry `camera-off` after fixing storage.

Update the helper and waker together. Older servers cannot authorize viewing. Keep legacy video requests disabled on the backend, including during rollback.

## Refresh and recovery

The CLI and waker share one helper per `ROBOROCK_AGENT_HOME`. They wait for the same startup even on a slow connection. The helper releases its lock on exit, and the next start can replace a leftover socket.

- `status` reads the robot state over the local network when available. Position and room come from the last successful map and can be older than the battery or state. Both are unknown until a map is available. `map_age_s` is null until then. `map_fresh` requires a position sampled during known stationary state, at most 15 seconds old, with no intervening job or control invalidation. A mid-trip map cannot verify arrival.
- Local and remote viewers share a map. Map reads never request video. They can wait for setup already underway. The helper refreshes about once a minute while watched and keeps the previous picture if a read fails.
- `rooms`, `map`, `coverage`, and commands that look up a target request a fresh map. They can share a read already in progress. If a fresh map is unavailable, the command fails. The helper never uses a saved picture to pick a destination or retries a movement command on another connection.
- Viewers and `look` share one preview through the first frame. During a job or when the robot state is unknown, the helper leaves the preview alone. If the camera was off, wait until the job finishes to open it.
- A robot cloud timeout pauses cloud requests for 75 seconds, including across helper restarts. Local commands and working video can continue. During recovery, status can include `cloud_retry_s`, the whole seconds remaining when sampled. The helper can resume map refreshes and camera setup once the pause ends. A viewer whose video request failed can then request video again.

## How it works

- `python-roborock` connects to the robot over your local network or Roborock's cloud.
- When the helper has a V1 connection to the robot on the local network, it starts and stops the camera over that connection. It uses only local IPv4 addresses for the robot's WebRTC offer and skips the TURN lookup. The robot and helper must be able to exchange video directly. Discovery and map reads can still use Roborock's cloud.
- If there is no local connection at startup, the preview uses paced cloud signaling with STUN and TURN. Each preview keeps its original transport. If local setup fails, the helper waits 15 seconds before another attempt and never resends the camera password over the cloud as a fallback. If the local connection drops after the robot acknowledges a start, cleanup waits for a safe local connection.
- `go-to` uses the robot's own go-to-point navigation; room targets are picked well inside the room's floor on the map.
- The live viewer is an aiohttp server inside the helper: an MJPEG stream of the camera and a page polling status and the map. While it is open the helper does not idle out and the camera stays on unless explicitly closed. Change the port with `ROBOROCK_AGENT_PORT` (default 8765).
- Remote video uses a dedicated WebRTC peer (`stream.py`). Its subscription never authorizes idle recovery.
- Coverage compares the cleaning path the robot reports with the floor cells of the rectangle.

## License

MIT
