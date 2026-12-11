---
name: roborock
description: See through and drive the person's Roborock robot vacuum - send it to a room, clean under a bed or a missed spot, mop up a spill from a photo, change vacuum/mop mode, and check the area really got cleaned. Use when the person mentions their Roborock, robot vacuum, mopping or vacuuming a spot or room.
---

# Driving the Roborock

Use the `roborock-agent` command. Every command prints JSON; commands that make a picture print its path under `"image"`. Open that file with your file-reading tool to see it. The first command takes about 10 seconds while a background helper connects; later ones take 1–3 seconds. The helper quits by itself after 10 idle minutes.

## Commands

| Command | What it does |
|---|---|
| `status` | state, battery, cleaning mode, suction, water, position, current room |
| `rooms` | room numbers, app names and the person's nicknames |
| `map [--room NAME] [--zone X0 Y0 X1 Y1]` | map picture with a labelled grid in millimetres (x across, y up), optionally cropped to a room, with a zone drawn |
| `look` | photo from the front camera |
| `go-to NAME` / `go-to --x X --y Y` | drive to a room or point; the robot plans its own route and avoids obstacles |
| `move SPEED [TURN] [MS]` | one manual burst: SPEED m/s (−0.3…0.3, negative reverses), TURN deg/s (−90…90, positive = left), MS 100…3000 |
| `stop` | stop at once (ends manual driving or pauses a job) |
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

## How to work

1. Run `roborock-agent watch` first and give the person the `url` it prints (or open it for them), so they can watch live. Then `status` and `map` (cropped with `--room` when you know the room). Read coordinates off the grid labels.
2. To get somewhere, use `go-to`. Use `move` only for the last metre, in short bursts, with a `look` after each one.
3. Clean with `clean-zone` or `clean-here` rather than by driving: the robot's own cleaning runs the brushes, suction and mop. Manual `move` may not clean at all.
4. After a job, run `wait`, then `coverage` on the same rectangle and open its picture. Red cells inside the zone were missed. If something important was missed, try again, for example a smaller zone or `--repeats 2`, and check again.
5. Finish with `dock` unless the person wants it left where it is. Tell the person what you did and what the coverage check showed.

### "Clean under the bed"

`go-to` the room, `look` to find the bed, then `map --room` to find the bed's footprint (often an outlined area the path loops around). Set the mode the person wants, `clean-zone` a rectangle covering the bed's footprint plus about 200 mm, `wait`, then `coverage` the same rectangle. If the robot will not go under (low clearance), say so; do not keep ramming it.

### A spill or spot from a photo

Work out from the photo which room it is and what is nearby (furniture, doorways, floor), `go-to` that room, then `look` and turn in place (`move 0 45 1000`) until the camera view matches the photo. Drive closer in short bursts. Then `mode mop --water high` (never vacuum liquids), `clean-here --size 800`, `wait`, and `look` to confirm it is gone. A large puddle needs a person with a towel first: say so instead of driving into it.

## Safety

- If a `look` shows a cable, sock, pet mess, liquid on a vacuuming run, or a person or pet in the way, `stop` and tell the person.
- Never drive toward stairs; the robot's cliff sensors help but do not rely on them.
- The camera stays exactly as it is while the robot runs a job: `camera-off` is refused then, and the helper never restarts it mid-job, because switching the robot's camera on or off mid-job can make it drop the job and resume as a whole-home clean. Take your `look`s before starting a job or after it ends.
- `--route` only applies when mopping; the robot refuses it in vacuum mode.
- Only one camera viewer at a time: if `look` fails, the Roborock app may be showing the camera.
- The robot's room names come from the Roborock app. The person's nicknames (like "my bedroom") are set with `roborock-agent name set "my bedroom" <room number>`.
