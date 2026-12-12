# Blind, exact-frame review

Use these standalone tools after replay. They read completed first results, audit the old nearest-tick scores and prepare separate CSVs for independent human judgment. No model, inference, tuning, installation or device is involved. Both views are development data. A review packet contains private pixels and identifiers. Keep the inputs, bindings, outputs, edits, diagnostics and checksums on the source machine. A local human may inspect the numbered sheets and edit the CSV offline. Never send them to an agent or remote service.

## Try a generated example

From this directory use the existing [offline Python environment](README.md#stage-separately) with Python 3.11+, NumPy and headless OpenCV. Set `py` to its interpreter and `TMPDIR` to private local scratch outside git. These commands generate tiny drawings and mock historical tables. They require no recorded inputs.

```sh
umask 077
"$py" -B -m unittest -v test_review
work="$(mktemp -d "$TMPDIR/review.XXXXXXXX")"
work="$(cd "$work" && pwd -P)"
"$py" -B -c 'import sys, pathlib, test_review; test_review.generated(pathlib.Path(sys.argv[1]))' "$work"
bindings="$work/bindings.json"
"$py" -B review_packet.py audit --inputs "$bindings" --out "$work/audit"
"$py" -B review_packet.py packet --inputs "$bindings" --audit "$work/audit" \
  --window prefix --grid 0 0 128 96 --out "$work/blind-prefix"
"$py" -B review_labels.py --packet "$work/blind-prefix" --audit "$work/audit" \
  --out "$work/unreviewed"
```

With no edits the exact prefix target task has 500 eligible, zero labeled, 500 unsupported and zero invalid. Its class counts are `null` (unavailable). The synthetic proxy totals exercise the audit, not recognition quality.

For a mixed example edit the first frame in `review.csv`. Leave its first eight cells intact. In a text editor replace everything after the eighth comma with the first line below. Add two lines with the same eight cells and comma, followed by the second and third lines respectively.

```csv
0,frame,40 20 50 25,present,yes,,,present,present,hard,,,,,,
1,loose,40 20 50 25,,,,,,,,,,,,,
2,mark,80 44 96 50,,,,,,,,,,,,,
```

Run the last command again with a fresh output such as `"$work/mixed"`. There is one visible target, one loose-debris observation and one adhered mark. Compatibility, liquid and both conflict judgments remain unknown. There is no mode label.

## Audit retained evidence

Only use previously approved immutable inputs under trusted, real local paths. Keep the first results, source snapshot, instructions and original manifests read-only. Check their retained SHA-256 manifests locally before and after. Do not regenerate expected digests from unverified data. Use the same commands with a **new** empty private work parent and an independently prepared private `$bindings`. Skip the example generator. Each invocation requires a fresh output name outside git. Linked files, symlinked ancestors, reused destinations and incomplete runs are invalid. A failure may leave `INCOMPLETE`. Never resume, edit markers or replace a prior result.

The bindings file is a UTF-8 JSON object. Each key below maps to a two-element array of absolute filename and retained lowercase SHA-256. Resolve the parent paths first. Keep the binding file unchanged across runs.

| Keys | File roles |
| --- | --- |
| `movie`, `index` | Concatenated JPEGs and the receipt TSV described in [Recorded files](README.md#recorded-files). |
| `labels`, `history` | Original sparse labels and saved baseline decisions in the [old CSV formats](README.md#scoring-and-timing). |
| `prefix.settings`, `prefix.timing`, `prefix.events` | The first prefix run's `settings.json`, `timing.json` and `events.jsonl` in one directory. |
| `return.settings`, `return.timing`, `return.events` | The corresponding fresh return run's three files. |
| `prefix.report`, `return.report` | The two original `report.json` files from separate first-score directories. |

All four result directories need their empty regular `COMPLETE` markers. Additional unique roles can pin other approved nonempty files for integrity checks only. The audit and packet commands hash bound files before and after processing. Hashing reads the encoded bytes without decoding them. Keep the audit directory away from the blind reviewer.

The audit scans the complete index on the original half-second clock, checks every selected frame against history within 0.1 ms, and compares both recomputed `score.py` reports with the saved reports. It writes the original exclusion IDs separately in `exclusions.json`. Only the old train and background IDs affect sampling. Never pass `review.csv` or a new label file to the old exclusion switch. The private `plan.json` freezes selections and clip order for both windows. `proxy_counts.json` contains the historical aggregates. Exact review cannot revise them.

The retained comparison has 979 selections and five substitutions. The 500-tick prefix ends before a 100-tick buffer. The 379-tick return starts with a held pre-window receipt. Only 878 images are eligible. The historical photo method had 52 onsets, 51 unscored, and three misses on three return positives. These are sparse proxies, including nearest-tick boxes and a 350 ms event match tolerance.

## Prepare and review each window independently

Run the packet command above without the example grid for the prefix. In a separate invocation use `--window return` and a new directory. Optional `--grid left top right bottom` adds a 1:1 crop with dotted lines every 50 pixels for every eligible image. Choose fixed bounds independently of predictions. The buffer and boundary hold never enter the sheets.

Each sheet contains up to twelve consecutive samples in reading order. The rulers show original image coordinates. Numbers match the CSV within this packet only. The first batches mix clips near sparse sightings and loss, the start of the return, fixed spans around prior backgrounds and all prior photo onsets including the earliest one. Remaining batches cover the rest. Sheet order is not chronological. Use the exact tick column for sequence order. Keep audit data and model outputs hidden throughout annotation.

Keep one `object=0,kind=frame` row for every number, including unattended frames. Leave unknown judgments blank or enter `unknown`. Never interpolate. For disagreements have a second person recheck independently or remove disputed boxes and mark the corresponding judgments unknown. For every additional rectangle copy the first eight columns exactly, use a separate positive object number (1–999, up to 128 regions per frame), set `kind` and `box`, and leave all later cells empty. Use four space-separated integers `left top right bottom` with exclusive right and bottom edges in encoded image pixels. The file limit is 16 MiB, with 16 KiB per line.

| Frame fields | How to fill them |
| --- | --- |
| `target`, `box`, `dry` | Use `present` with a tight box and a separate yes/no/unknown dry appearance judgment. For `absent`, `occluded` or unknown leave the box and dry judgment empty. Absence concerns identity alone. |
| `first`, `last` | Independently mark first and last visible targets in this window with yes, no or unknown. Mark yes only with evidence for the bound. There can be at most one of each, both on visible rows. |
| `loose`, `mark` | Independently enter present, absent or unknown. For each present class add one or more regions of the same kind. Retain overlapping materials separately. |
| `surface`, `compatible`, `source` | Use hard, rug, carpet, mixed, other or unknown. Mop compatibility needs an independent yes/no judgment with source owner, manufacturer or records. Leave both unknown if unsupported. Appearance cannot establish compatibility. |
| `hazards`, `possible_liquid` | Use present, absent or unknown for hazards. Add one region per observed hazard using cable, thin, shoe, person, stool, chair, bag, glare, possible_liquid or other. Use yes/no/unknown for possible liquid. Yes needs a corresponding hazard region. |
| `area_conflict`, `corridor_conflict` | Independently enter yes/no/unknown for the fixed regions below. Leave area conflict unknown without a visible target. Explicit positives survive partial coverage. Negative judgments need complete coverage. |

First mark examined visible floor rectangles or cells as `floor` and uncertain rectangles as `unknown`. Leave unexamined pixels unsupported. For the independent conflict judgments use the existing `hazards.regions` geometry on the **human** box. It pads by the greater of 12 pixels and one twentieth of image width, then spans from target center to bottom center with twice that horizontal margin. Without a visible target only the lower middle third corridor applies. Hazard overlap takes precedence. An unknown patch or even a one-pixel gap in the floor union prevents a supported negative.

## Validate and use the contract

Run `review_labels.py` as above for each packet with a new output. The validator checks the sealed audit, manifest, sheets, optional grids and exact CSV bindings. Keep `review.csv` unchanged while validating. A nonzero exit rejects the run. Invalid bound rows count against the whole frame for every task. Structural failures produce a generic error. A successful run seals `labels.json` and `counts.json` separately from historical scores. Save every version and pin its checksums independently.

- The count summary groups exact evidence by window, task and class. Occlusion is preserved but unsupported for identity. Blank rows produce no negatives. No labeled denominator means unavailable. `enriched` covers whole onset-containing clips and `fixed_background` uses preselected spans. These subsets can overlap. Never add them together or estimate prevalence from enriched or partially reviewed data.
- For post-replay scoring use `review_labels.read_labels(result_dir, window)`. Keys follow `review_packet.BINDING` in order, with version, window, number, tick_ns, frame, receipt_ns, width and height. Match the exact sample in the same window. Values include `sample`, frame judgments, target `box`, individual `regions` and fixed `reference` coverage. Unsupported negative conflicts become unknown in both the effective labels and counts. The raw CSV is unchanged.
- Separately call `review_labels.coverage(label, predicted_xyxy)` for each later proposed area. It returns `floor`, `hazard` or `unknown`. Floor coverage describes pixels only. Never transfer reference conflicts to different regions, infer compatibility or treat coverage as clearance. Keep raw scores, filtered suggestions and independent judgments separate. Mixtures and missing evidence require review.

Never supply future frames or truth to inference. Freeze settings, reference, code, windows, labels and metrics before each return comparison and preserve the first result. Further tuning creates a new development version. Reserve entire separately authorized unseen recordings and approaches for any future single-pass validation, including distractors and negatives. Never split adjacent frames randomly. No independent validation or real mop accuracy follows from these tools.
