---
name: roborock
description: See through and drive the person's Roborock robot vacuum - send it to a room, clean under a bed or a missed spot, mop up a spill from a photo, change vacuum/mop mode, and check the area really got cleaned. Use when the person mentions their Roborock, robot vacuum, mopping or vacuuming a spot or room.
---

# Driving the Roborock

Use the `roborock-agent` command. Commands print JSON. Only capture and share authorized images. Opening the file under `image` with Read shares that sheet with your configured model. Observation makes no automatic model calls or continuous uploads. The first command may take longer while the background helper connects. The helper quits by itself after 10 idle minutes.

## Commands

| Command | What it does |
|---|---|
| `status` | state, battery, cleaning mode, suction, water, position, current room |
| `rooms` | room numbers, app names and the person's nicknames |
| `map [--room NAME] [--zone X0 Y0 X1 Y1]` | map picture with a labelled grid in millimetres (x across, y up), optionally cropped to a room, with a zone drawn |
| `observe [--wait SECONDS]` | one sheet of recent frames, optionally gather 0–6 seconds of new arrivals |
| `observe --before ID` | page back with the `before` cursor, no camera startup or steering permission |
| `steer SPEED TURN MS --from ID` | one visual step, ±0.3 m/s, ±90°/s (positive left), 100–1000 ms, with automatic feedback |
| `observe --end` | forget local history and its sheets, leave the shared preview alone |
| `look` | single photo for a standalone check |
| `go-to NAME` / `go-to --x X --y Y` | drive to a room or point; the robot plans its own route and avoids obstacles |
| `move SPEED [TURN] [MS]` | one manual burst: SPEED m/s (−0.3…0.3, negative reverses), TURN deg/s (−90…90, positive = left), MS 100…3000 |
| `stop` | request manual exit or job pause, then confirm |
| `dock` | return to the dock |
| `mode [vacuum\|mop\|vac_and_mop] [--suction quiet\|balanced\|turbo\|max\|max_plus] [--water off\|low\|medium\|high] [--route standard\|deep\|deep_plus\|fast]` | set how it cleans |
| `clean-room NAME [--repeats N]` | clean one room |
| `clean-zone X0 Y0 X1 Y1 [--repeats N]` | clean a rectangle (each side at least 300 mm) |
| `clean-here [--size MM] [--repeats N]` | clean a square centred on the robot (default 1000 mm) |
| `spot` | Roborock's built-in spot clean around the robot |
| `wait [--timeout S]` | block until the current job ends |
| `coverage X0 Y0 X1 Y1` | share of a rectangle's floor the last job's path covered, with a picture marking missed cells red |
| `watch [--no-open]` | open a live page for the person: camera stream, map, status and your commands (prints its `url`) |
| `camera-off`, `quit` | turn the camera off; stop the helper |

## Steer by sight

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

### A spill or spot from a photo

Match the room and landmarks. Use the visual workflow for any final positioning. Never vacuum liquids. A large puddle needs a person with a towel first. For a suitable damp spot use `mode mop --water high`, `clean-here --size 800`, then `wait` and check the result.

## Safety

- If any view shows a cable, sock, pet mess, liquid on a vacuuming run, or a person or pet in the way, `stop` and tell the person.
- Never drive toward stairs; the robot's cliff sensors help but do not rely on them.
- The camera stays exactly as it is while the robot runs a job: `camera-off` is refused then, and the helper never restarts it mid-job, because switching the robot's camera on or off mid-job can make it drop the job and resume as a whole-home clean. You can observe an already healthy preview during a job.
- `--route` only applies when mopping; the robot refuses it in vacuum mode.
- Local and Live viewers share one preview. The Roborock app can occupy the camera separately.
- The robot's room names come from the Roborock app. The person's nicknames (like "my bedroom") are set with `roborock-agent name set "my bedroom" <room number>`.
