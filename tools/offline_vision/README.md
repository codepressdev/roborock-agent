# Offline dry debris experiment

Run these standalone scripts on **local regular files only**. They estimate whether a small cluster resembles a reference and separately explain why a tentative pixel rectangle should be withheld. A pause is a replay flag. No output can authorize motion. No camera, robot package, account, viewer, service, remote reviewer or network connection is needed for replay.

Read the [aggregate results and limitations](REPORT.md) before interpreting a match. On the available recording the first useful photo alert came later than the prior one. The return was missed and every real outline was withheld.

## Stage separately

Use a POSIX host and Python 3.11+ with compatible wheels. From this directory, set TMPDIR to a private scratch location outside git. Create the isolated environment and provision public dependencies **before** opening private inputs.

```sh
umask 077
work="$(mktemp -d "$TMPDIR/vision.XXXXXXXX")"
python3.12 -m venv "$work/env"
py="$work/env/bin/python"
"$py" -m pip install --only-binary=:all: -r requirements.txt
```

For a fully offline install add `--no-index --find-links "$wheels"` with both pinned wheels staged locally. No change to the project's installed dependencies or CLI is needed.

For model checks, independently obtain [OpenCV Zoo YOLOX-S 2022nov ONNX](https://github.com/opencv/opencv_zoo/blob/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/object_detection_yolox/object_detection_yolox_2022nov.onnx) as a local file. Use the full float model, avoiding the Git LFS pointer and quantized variants. Set `model` to its local path. Replay verifies SHA-256 `c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063` on the bytes it loads. No downloads occur at runtime.

The [model directory](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/object_detection_yolox) and OpenCV use Apache 2.0. NumPy uses BSD-3-Clause. These permissive dependencies can be used with the repository's MIT code. No dependency or model is redistributed here. Retain their licenses, notices and the wheels' separate third-party notices if staging copies elsewhere.

## Harmless smoke test

```sh
"$py" -m unittest -v
"$py" fixtures.py "$work/sample"
"$py" replay.py --photo "$work/sample/reference.jpg" \
  --movie "$work/sample/movie.mjpg" --index "$work/sample/index.tsv" \
  --out "$work/without-model"
```

This writes an interrupted replay with a pause and no outlines. The generator also writes a separate `hypothetical.json`. With the verified model, run the CPU path and independent drawing benchmark.

```sh
"$py" replay.py --photo "$work/sample/reference.jpg" \
  --movie "$work/sample/movie.mjpg" --index "$work/sample/index.tsv" \
  --model "$model" --out "$work/with-model"
"$py" benchmark.py --model "$model" --out "$work/proxies"
```

On the supported dry pair, look for a pause and bounded rectangle on frame 3. Cable, reflective patch, occlusion, solid shape, tall boundary, competing clusters, scattered flecks and clean floor should each withhold it. The benchmark makes simple labeled drawings in memory, measures localization and corridor failures independently, and writes `synthetic.json`. Its model requires the verified bytes. A slow machine may expire observations in timed replay.

## Recorded files

Use a fresh output directory name under an existing private parent outside any git tree. Each invocation creates a 0700 directory with private files. Existing paths, including links and aliases, cannot be reused. Keep inputs immutable, use trusted local directories and avoid network-mounted paths. Never commit, publish or transmit inputs, model weights, annotations or replay logs.

- `--photo` is a JPEG up to 16 MiB. Optionally use `--crop left top right bottom` in original encoded pixels, right and bottom exclusive. EXIF rotation is ignored. Choose the crop before scoring.
- `--movie` is concatenated JPEGs, up to 64 GiB. Each selected image is at most 4 MiB and 2,073,600 pixels with constant dimensions. JPEGs must be at least 96 pixels on each side. OpenCV decode limits are 8,192 per side and 16,777,216 pixels. Only selected frames are decoded. This is not an exhaustive corruption scan.
- `--index` is a headerless ASCII TSV up to 64 MiB. Each row has strictly increasing receipt nanoseconds, contiguous zero-based byte offset, and byte length. The index covers the file exactly over at most 24 hours. The first receipt defines zero. Row numbers start at one.
- `--start` inclusive and `--end` exclusive are whole relative seconds. By default replay continues through the last complete half-second tick. A window never decodes a pre-window image. The replay scans index metadata to validate the whole file. It seeks only to the latest eligible image already received at the tick.
- Optional `--labels` enables the saved comparison convention. Exclude the exact prior train and background frame IDs before sampling, retaining both the raw latest and selected IDs. No annotation positions or historical decisions enter detection. Without this option every ID is eligible.

```sh
"$py" replay.py --photo "$photo" --movie "$movie" --index "$index" \
  --model "$model" --labels "$labels" --start "$start" --end "$end" \
  --out "$work/window"
"$py" score.py --run "$work/window" --labels "$labels" --history "$history" \
  --out "$work/score"
```

Each replay writes `settings.json` with the core source digest and versions, `timing.json` and `events.jsonl`. Read only completed runs with a COMPLETE marker. INCOMPLETE invalidates the entire file including earlier outlines. An error or interrupt leaves a hold when writing remains possible. A new invocation starts with empty tracks. Nothing resumes automatically.

The JSONL records relative tick, receipt, processing, projected decision and evidence age in nanoseconds. The photo and ablated entries include ranking score, target rectangle, consecutive track count, pause onset, hazard boxes and regions, hold reasons and nullable footprint. All rectangles use image pixels in left, top, right, bottom order. The last record clears the outline and leaves later states unknown. No coordinates describe a map, distance or route.

## Decision rules

1. Estimate local floor intensity with a median filter. Group small dark connected components in three window sizes over the lower 55% of the image. Prefer dense clusters against a relatively uniform background. The photo contributes a median signature of up to eight strong reference patches comparing relative chroma, dark contrast, density, speck aspect and bright texture. A score is a ranking statistic that may exceed one. The ablation removes the signature multiplier while keeping proposals, cutoff and tracking fixed.
2. Require a score of at least 0.60 and reject close competing peaks. Track center displacement and width ratio across two distinct, spatially consistent observations. A discontinuity starts a fresh candidate. Border loss, frozen pixels, gaps over 500 ms or evidence older than 400 ms reset persistence. Only hit two raises a pause. A hazard does not erase it.
3. OpenCV DNN runs with CPU target and OpenCL disabled. Letterbox at top left into 640 square RGB with 114 padding and raw float values. Decode stride 8, 16 and 32 outputs. Multiply objectness by class confidence, keep scores at least 0.30, undo each actual resize axis, clip and apply per-class nonmaximum suppression at IoU 0.50. Unnamed labels use zero-based COCO IDs.
4. Test every model box against the padded target and a conservative rectangular corridor to bottom center. Independently test local floor color support, texture, edges, thin components, tall boundaries, solid regions and possible reflections. These heuristics cannot identify liquid or guarantee dry material. Any veto, unavailable model, ambiguity or missing positive support withholds the rectangle. Require two clear observations and a stable photo match. A rectangle is never permission to act.
5. `simulate.py` checks an explicit ordered synthetic evidence sequence against stage, time, mode, connection, freshness, motion and request-count expectations. The first discrepancy ends at hold. Only synthetic data demonstrates confirmation, recheck, hypothetical small clean, verification and docking stages.

## Scoring and timing

Freeze the split, buffer, settings, reference and annotation rules before evaluating the return. Use separate processes and output names for each window. Keep the first results, source snapshot and checksums privately. Record missing labels as unknown. The scorer accepts CSVs up to 4 MiB each with these columns. Extra columns are ignored.

| File | Columns and meaning |
| --- | --- |
| Labels | `frame_1based,seconds,role,x_min,y_min,x_max,y_max`. Use train or check for target boxes and background for target absence. |
| History | `decision_s,frame_1based,received_s,peak_x,peak_y,consecutive_hits`. One saved row per tick. IDs must match and receipts must agree within 0.1 ms. Two hits begin an event. |
| Optional `--obstacles` | `frame_1based,kind,x_min,y_min,x_max,y_max,conflict`. Use exact sampled IDs, an independent identity and box per object, and yes, no or unknown for corridor conflict. Blank identity or box is unscorable. Only explicit judgments support conflict rates. |

For each sparse target label use one nearest tick, ties forward. Use at most one label per tick. Count misses when persistence or center-in-box fails. Count false onsets separately from stable negative matches, with half a second of proxy exposure per labeled negative tick. For pause timing use the nearest label within 350 ms. Supply `--last-visible` in relative seconds only when independently known. Lead subtracts projected decision time from last visibility. A late match, no matched pause and a hazard without a stable target are different outcomes.

Obstacle localization uses positive-area overlap and matching model identity. Geometry needs overlap only. The combined localization counts either. Conflict scoring separately counts any review-region veto by each method, unsafe outlines on known conflicts and unverified outlines. A hold can coexist with an obstacle miss.

Timing uses a monotonic nanosecond clock. Decisions include measured sample work and accumulated serial backlog at the original cadence. Timing covers both variants together. Startup and JSON serialization are outside per-sample delay. Wall throughput includes setup and logging. The scorer reports first tick and warm median and p95 over the remaining ticks including invalid holds. Compare machine timings with caution.
