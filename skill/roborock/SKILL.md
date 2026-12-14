---
name: roborock
description: See through and drive the person's Roborock robot vacuum - send it to a room, clean under a bed or a missed spot, mop up a spill from a photo, change vacuum/mop mode, and check the area really got cleaned. Use when the person mentions their Roborock, robot vacuum, mopping or vacuuming a spot or room.
---

# Driving the Roborock

Use the `roborock-agent` command on this machine. Commands print JSON. Only capture and share authorized images. Opening a file under `image` or `crop_image` with Read shares that image with your configured model. Observation and inspection make no automatic model calls or continuous uploads. The first command may take longer while the background helper connects. The helper quits by itself after 10 idle minutes.

## Commands

| Command | What it does |
|---|---|
| `status` | state, battery, cleaning mode, suction, water, position, current room |
| `rooms` | room numbers, app names and the person's nicknames |
| `map [--room NAME] [--zone X0 Y0 X1 Y1]` | map picture with a labelled grid in millimetres (x across, y up), optionally cropped to a room, with a zone drawn |
| `floorplan [--out DIR] [--from-raw FILE] [--px-per-cell N] [--calibrate "X0,Y0 X1,Y1=MM"] [--no-dxf]` | read-only measured floor plan from the raw 50 mm map, in a new private folder: per-room width × depth, area (m², ft²), neighbours and doorways in `rooms.json`; a straightened, dimensioned `floorplan.svg` (true scale, turned square to the house); `floorplan.dxf` for CAD or RoomPlan (layers WALLS/ROOMS/DOORS/TEXT, mm; skip with `--no-dxf`); a true-scale PNG; and the raw map. ±50 mm per edge, and furniture against walls can make rooms measure small. `--calibrate` takes one tape-measured wall (both ends in map mm, then its length) and scales every size by that factor (refused outside 0.9–1.1). `--from-raw` rebuilds offline |
| `approach [--room NAME \| --x X --y Y] [--stop-at-mm MM] [--step-mm MM] [--max-hops N]` | one continuous smooth LiDAR glide to an open-floor standoff ~1.0 m short of a target (default `--stop-at-mm 1000`, range 300–2500); tears down any `paused` job via `app_stop` first |
| `vantage-points --room NAME [--max-points N] [--min-spacing-mm MM]` | up to `N` (1–8, default 3) well-spaced open-floor viewpoints in a room for searching when a photo guess is coarse |
| `spot-inspect [--photo FILE]` | stationary native-resolution camera frame, fast floor pre-screen, and 1:1 zoomed candidate crops (`crop_image`); optional `--photo` ranks crops against a local reference photo |
| `spot-scan [--headings N] [--photo FILE]` | stationary 360° in-place pivot scan across `N` headings (2–6, default 4) when the arrival view misses the mess; returns a labelled contact sheet and top 1:1 crops |
| `project-box LEFT TOP RIGHT BOTTOM [--margin-mm MM] [--from ID] [--heading N]` | project a verified camera pixel box from the robot's own camera + fresh stationary LiDAR pose onto map mm and a padded `clean-zone` rectangle (default `--margin-mm 300`, at least 600×600 mm) |
| `calibrate [--points U,V=FWD,LEFT ...] [--width W] [--height H] [--verify] [--reset]` | write, verify, or reset 4-point camera-to-floor calibration in `~/.roborock-agent/calibration.json` on this machine |
| `observe [--wait SECONDS]` | one sheet of recent frames, optionally gather 0–6 seconds of new arrivals |
| `observe --before ID` | page back with the `before` cursor, no camera startup or steering permission |
| `steer SPEED TURN MS --from ID` | one visual step, ±0.3 m/s, ±90°/s (positive left), 100–1000 ms, with automatic feedback |
| `observe --end` | forget local history and its sheets, leave the shared preview alone |
| `look` | single photo for a standalone check |
| `go-to NAME` / `go-to --x X --y Y` | drive to a room or point; the robot plans its own route and avoids obstacles |
| `move SPEED [TURN] [MS]` | one manual burst: SPEED m/s (−0.3…0.3, negative reverses), TURN deg/s (−90…90, positive = left), MS 100…3000 |
| `stop` | request manual exit or job pause, then confirm |
| `cancel` | explicitly abort a paused or active job via `app_stop` without docking |
| `dock` | return to the dock |
| `mode [vacuum\|mop\|vac_and_mop] [--suction quiet\|balanced\|turbo\|max\|max_plus] [--water off\|low\|medium\|high] [--route standard\|deep\|deep_plus\|fast]` | set how it cleans |
| `clean-room NAME [--repeats N]` | clean one room |
| `clean-zone X0 Y0 X1 Y1 [--repeats N]` | clean a rectangle (each side at least 300 mm); tears down any `paused` job via `app_stop` first |
| `clean-here [--size MM] [--repeats N]` | clean a square centred on the robot (default 1000 mm) |
| `spot` | Roborock's built-in spot clean around the robot |
| `wait [--timeout S]` | block until the current job ends |
| `coverage X0 Y0 X1 Y1` | share of a rectangle's floor the last job's path covered, with a picture marking missed cells red |
| `watch [--no-open]` | open a live page on this machine: camera stream, map, status and your commands (prints its `url`) |
| `camera-off`, `quit` | turn the camera off; stop the helper |

## A spill or spot from a photo / description

Distinguish the **coarse initial photo guess** from **exact robot-camera lock-on**. A phone photo or description only gives you a room and rough landmark; never trust a photo-derived map guess directly for `clean-zone`, and never use blind manual `steer` bursts that push a mess under the front bumper. Always lock on from the **robot's own stationary camera + fresh LiDAR pose**:

1. **Coarse approach (one smooth glide):** From the person's message/photo and `map [--room NAME]`, infer the room and rough landmark coordinate (or query `vantage-points --room NAME` when the photo has no clear map anchor). Run `roborock-agent approach --x X --y Y --stop-at-mm 1000` (or `approach --room NAME --stop-at-mm 1000`) for **one continuous smooth LiDAR glide** to an open-floor standoff ~1.0 m short of the guessed area. If a prior job was `paused`, `approach` and `clean-zone` automatically send `app_stop` and confirm `idle` first so firmware never drops a zone into a whole-home clean (use `cancel` to abort a paused/active job explicitly).
2. **Stationary inspect and miss recovery:** Once parked (`map_fresh: true`), run `roborock-agent spot-inspect [--photo FILE]` (pass the local reference photo path on this machine if the person shared one; the CLI sends bytes privately without logging the path).
   - If the mess is **not** in the initial forward cone (arrival heading faces away or the coarse photo guess was 1–2 m off), run stationary 360° `roborock-agent spot-scan --headings 4 [--photo FILE]` to pivot smoothly in place (`speed=0`) and inspect all four directions.
   - If all 360° at Vantage 1 is clear, glide smoothly with `approach` to Vantage 2 (and if needed Vantage 3) from `vantage-points --room NAME` and run `spot-scan` there. Stop and ask the person for clarification after at most 3 vantages.
   - If a candidate is spotted far out at `1.8–2.8 m` (`reapproach_only: true`), make **one** smooth `approach --x RX --y RY --stop-at-mm 1000` glide using its `reapproach_mm` (or `target_mm` with `--stop-at-mm 1000`) to a ~1.0 m standoff and re-run `spot-inspect` / `spot-scan` before projecting a zone.
3. **Stationary crop decision and robot-camera projection:** Read the returned `image` and the 1:1 native-resolution `crop_image` once. Classify the target before authorizing any clean:
   - **Dry debris / crumbs:** safe to `vacuum`.
   - **Dried stain / shallow damp mark:** safe to `mop` (never vacuum liquids; a large wet puddle needs a person with a towel first).
   - **Wet liquid puddle, specular glare spill, cable, sock, pet mess, or uncertain hazard:** **hold immediately** — run `cancel` or `stop`, dispatch zero `clean-zone` commands, and alert the person.
   Once confirmed safe and within 1.8 m, run `roborock-agent project-box LEFT TOP RIGHT BOTTOM --from ID [--heading K] [--margin-mm 300]` using the `inspection_id` or `scan_id` (and `heading_index` from `spot-scan`). This projects from the **robot's own camera + fresh stationary LiDAR pose** to exact map millimetres and a padded `[x0, y0, x1, y1]` zone. (`project-box` refuses stale poses, moved generations, horizon boxes, and ranges beyond 1.8 m. With `--from`, an idle robot's inspection stays usable for up to 120 s; the helper re-checks the pose and refuses any motion or drift over 50 mm / 5°.) If `spot-scan` returns a `warning`, do not trust its headings: re-run `spot-scan` before projecting.
4. **Targeted clean and coverage check:** Set the cleaning mode (e.g., `mode vacuum --suction max` for dry debris, or `mode mop --water high` for a dried stain), dispatch `clean-zone X0 Y0 X1 Y1 --repeats 2` using the projected rectangle, run `wait`, then run `coverage X0 Y0 X1 Y1` and Read its picture to verify floor coverage and check for red missed cells.
5. **Post-clean check and shutdown:** Run a post-clean `spot-inspect` from the standoff to confirm the mess cleared (if residue remains, re-project or re-clean once, or report to the person). When finished and safely idle, run `observe --end` (if observation was used), `camera-off`, and `dock` (unless asked to leave the robot in place). Report what you verified.

## Steer by sight

Use `observe` + `steer` only when a task truly requires manual visual positioning (for example, peeking into a tight alcove where `approach` and `project-box` do not apply):

1. Run `roborock-agent observe` first while safely idle. Read the returned `image` once. Pick a visible landmark and check for hazards. Use `watch` only if the person wants a viewer.
2. Optionally use `go-to NAME` for a broad room. Prime video **before** leaving. While travelling, `observe --wait 2` returns without waiting for arrival. Read left to right, top to bottom. Check earlier tiles for a landmark that passed out of sight. Page back only if needed. Never steer from history.
3. Before manual control, run `stop` to pause active navigation and check `status`. Confirm idle or safely paused, no fault or other job, and clear surroundings. Allow the 30-second job grace from dispatch. If position matters, get a fresh `map` **after** confirmed arrival. Cached room and position, even a recent mid-trip map, cannot prove arrival. Treat missing or false `map_fresh` or unknown `map_age_s` as unverified.
4. After handover, observe and Read again. Use only a fresh result's `from` ID once within 10 seconds of receipt. Choose one small step from the newest view. For example, if a clear landmark is left, `roborock-agent steer 0 30 400 --from ID` requests a short left turn. For a clear approach, `steer 0.1 0 400 --from ID` requests one forward burst. Never queue steps.
5. **Read the automatic sheet before every further decision.** One CLI call and one Read per step. Check the view before, during (when available) and after settling. Require `motion: sent`, `evidence: received`, fresh video and a new `from` for another step. An acknowledgement and `view_change: changed` cannot prove distance, angle, safety or arrival. Lighting can change the hint. Stop on obstacles, uncertainty, an unchanged turn, `little_change`, `inconclusive`, gaps that hide the action, stale or empty video, missing feedback or an interrupted, failed or uncertain command. Never replay or fall back to blind `move`.
6. Finish manual control with `stop`. Verify the reply, status and actual situation. Cloud limits, a lost reply or a crash can leave motion or stop unconfirmed. Ask the person to check and stop the robot directly if needed. Do not resume until confirmed safe. End local retention with `observe --end`. Use `camera-off` separately for guarded shutdown when safely idle.

The helper samples arrivals about every 0.5 seconds independently of CLI and model latency. A sheet has up to 12 samples from a 24-second history. Times are relative to the latest receipt or steering dispatch. Check `newest_age_s`, `offsets_s`, `gaps_after` and `truncated`. Read promptly. The helper keeps the latest eight sheets locally. Two minutes without observation or steering, preview changes and restart invalidate the session. A crash can leave sheets until restart. Reassess and observe anew after a confirmed stop. With no camera or an old helper, report visual steering unavailable. Do not cycle video or restart mid-job.

## Cleaning

Use `clean-zone` or `clean-here` for brushes, suction and mop. Manual driving may not clean at all. Run `wait`, then `coverage` on the same rectangle and Read its picture. Check red missed cells. Consider a smaller zone or `--repeats 2` if needed. Dock when safe unless asked to leave it in place. Report what you verified.

### Under a bed

Observe before travelling. Identify the bed, confirm arrival, then use `map --room NAME` to locate its footprint. Clean a rectangle including about 200 mm around it and check coverage. Stop if clearance is too low.

## Safety

- If any view or 1:1 crop shows a cable, sock, pet mess, wet liquid on a vacuuming run, or a person or pet in the way, `stop` or `cancel`, dispatch no `clean-zone`, and tell the person.
- Never vacuum liquids. Never drive toward stairs; the robot's cliff sensors help but do not rely on them.
- Never project a clean-zone from a stale or mid-motion pose (`map_fresh: false`); always stop and re-run `spot-inspect` or `spot-scan` while stationary.
- The camera stays exactly as it is while the robot runs a job: `camera-off` is refused then, and the helper never restarts it mid-job, because switching the robot's camera on or off mid-job can make it drop the job and resume as a whole-home clean. You can observe an already healthy preview during a job.
- `--route` only applies when mopping; the robot refuses it in vacuum mode.
- Local and Live viewers share one preview. The Roborock app can occupy the camera separately.
- The robot's room names come from the Roborock app. The person's nicknames (like "my bedroom") are set with `roborock-agent name set "my bedroom" <room number>`.
