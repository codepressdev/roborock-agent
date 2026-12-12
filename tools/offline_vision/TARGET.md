# Recovering the same target offline

This opt-in experiment emits target observations for later offline review. It makes no clearance decisions, outlines, commands or validation claims. Both approaches are development data. Nothing in the installed package calls these files.

## Run locally

Use the existing pinned Python environment in this directory. Use real, absolute local paths outside git for every input and output. Do not use links. Keep originals and first scores read-only. Check retained manifests locally before and after. Only the source operator should run saved inputs, without live sources or network access.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
"$py" -B target_compare.py --inputs "$bindings" --model "$run" --pin "$pin" --out "$fresh"
```

* Use a new binding with all twelve [audit roles](REVIEW.md) plus `photo`, a pair of the original approved JPEG filename and its retained SHA-256. Both saved settings must specify the same crop, including an explicit null for a whole photo. The experiment uses that crop unchanged. Never regenerate a pin from unverified inputs.
* Use the full generated-only [training run and independently retained manifest pin](DEBRIS.md). Loading checks the scorer, schema, versions, split, fingerprints, thresholds, forests, training settings and all thirteen reload fixtures. It never trains or reopens the sealed evaluation. Omitted or invalid weights disable trained results. A failed scorer invalidates that pass with no fallback.
* For independent exact review append `--audit "$audit" --prefix-labels "$prefix" --return-labels "$return"` using completed #22 results. Either or both label directories can be omitted. Unreviewed ticks stay unknown. Never submit new labels as sampling exclusions.
* Choose an unused output name in a private parent. A failure leaves the run unusable, including any completed subdirectories. Never resume, edit markers or replace a result. Preserve the first result and its checksums. Changing a threshold, reference, code, metric, window or judgment starts a new development version.
* Use only the generated controls below for automated testing. Keep recordings, crops, bindings, labels, outputs, model files and diagnostics local. Only allowlisted aggregate metrics may leave the source machine.

## Comparison

The audit recomputes both saved reports and checks 979 selections, including the five substitutions, on the original half-second clock. The prefix has 500 ticks. The next 100 ticks are skipped before any image reads. A fresh return has 379 ticks, including one boundary hold without decoding. The reported tables cover 500 and 378 samples. Index traversal and integrity hashing may read metadata or encoded bytes throughout. Labels, earlier predictions and saved scores never enter matching.

| Method | What is measured |
| --- | --- |
| `history` | Original saved peak and consecutive hits through `score.prior`. Only tick time is available. |
| `photo`, `ablated` | Original #15 photo and no-photo records with their shared saved processing time. |
| `original` | Fresh #15 candidates, photo score and raw track without the obstacle pipeline. |
| `scale` | Pyramid, normalized local contrast and speck layout with raw tracking. |
| `motion` | Fixed-window photo matching with local motion association. |
| `both` | Pyramid with local motion association. |
| `trained_` followed by any of the four fresh names | Corresponding proposal set with independent loose and mark vote scores and a required photo match. |

Each fresh method opens its own index and movie and starts with empty state and a separate clock in each window. The fixed reference and verified forests are reused read-only. Each service time includes seek, decode, pixel hashing, extraction, scoring and association. Decisions use the later of the tick and previous completion, plus this service time. An input gap over 500 ms, missing sample, duplicate, frozen pixels, age over 400 ms or expired decision erases confirmation. Throughput covers the timed per-method pass including index traversal, excluding shared setup, serialization and later scoring. Warm statistics skip the first actual inference. Shared #15 times cannot isolate either method. Receipt times are independent of physical capture or stopping time.

### Fixed development choices

* At 1, 0.72 and 1.35 times the original dimensions, run the unchanged three-window search. Map boxes back using actual image dimensions. The photo bank uses up to eight strong patches per level from the original crop. Normalize median-background dark contrast at the 95th percentile and compare unit-length 12 by 5 grids. Require an original photo score of at least 0.60 and, on pyramid branches, cosine similarity of at least 0.70. Weight by 0.65 plus 0.35 times similarity. Suppress nested pyramid duplicates at 45% overlap of the smaller box. Distinct peaks within 6% of the best score prevent confirmation.
* Score every speck box with both forests and retain the separate broad proposals from #23. Forest votes represent center pixels. Pool each class over observed centers inside each speck box, require a tuned class threshold and weight the photo rank by the larger vote. Generic regions alone cannot establish identity. A change of positive classes in the scene or matched box starts confirmation over.
* On motion branches, mask the prior box with 12 pixels of padding. Track up to 120 nearby corners, rejecting repeated patches and forward/backward errors over 1.25 pixels. Require at least ten consistent points and 35% retention. A partial affine RANSAC fit with seed 418 and a 2.5 pixel threshold needs ten inliers, at least 70% support, 32 pixels of spread on both axes and a 90th percentile residual at most two pixels. Require scale 0.78–1.28 and shift no greater than 120 pixels or 18% of the longer side, whichever is smaller. A fresh independently selected box must lie within half the predicted width (minimum 12 pixels) and between half and twice that width. Weak support or a jump starts again at one fresh observation. Border loss or competing matches clear the track. Prediction alone never emits a box.

## Reading the results

`aggregate.json` contains the media-free comparison. The command prints only the version, evaluated count and gates after successful checks. For each `windows[window][method]` read `status` first. A disabled trained branch has only `invalid_model`. The following fields describe each successful pass.

| Field | Interpretation |
| --- | --- |
| `timing`, `invalid`, `resets` | Clock source, warm sample count, median and p95 milliseconds, evaluated samples per wall second, queue delay, expirations and reasons for holds or broken persistence. Unavailable rates are null. |
| `proxy` | The historical nearest-tick stable test, including train proxies and a separate check subset. Event judgments use the nearest sparse label within 350 ms and the original inclusive box test. The original reports are recomputed and checked separately, without changing their first-localized-event metric. |
| `exact` | Only independently reviewed samples at the exact window, packet version, number, tick, frame, receipt and dimensions. Right and bottom edges are exclusive. Absent means a verified negative for identity. Unknown and occluded samples give no negative credit. |
| `first`, `later` within each table | Outcome of the very first pause, then separate counts of subsequent outcomes. A missing onset is null. A localized first pause has signed lead only with a known end. Exact lead uses the marked last-visible receipt minus decision time. Proxy lead uses the saved approximate bound. History has only `tick_lead_s`, without compute. Later hits cannot repair the first result. |
| `stable_hits`, `misses`, `losses`, `reacquire_s` | Stable center or saved peak inside the box, misses and diagnostic breakdown. Center error uses all stable positive ticks. Exact reacquisition runs from an independently marked first-visible receipt to the first stable localized decision. Missing bounds or matches yield null. |
| `negative_s`, `false_onsets`, `false_per_minute` | Half a second per labeled negative tick with the same exposure for every method. Only the exact table contributes verified exposure. |
| `materials` | Independent generic peaks and localization by class, raw class combinations, truth/prediction confusion, and separately filtered suggestions. Only trained methods supply these. The comparison makes no real mop accuracy claim. |

The filters run **after** matching, with independent judgments. `vacuum` and `mop` are review candidates for isolated loose material and an isolated dried mark respectively. Both require a fresh confirmed matching target and dry evidence. `none` requires supported clean floor. The comparison holds on mixtures, low confidence, uncertainty, hazards, glare, occlusion, possible liquid, unsupported pixels or a floor without independent compatibility evidence. It cannot replace a separate clearance check or override any footprint veto.

The development gate checks each exact first pause for correct localization and strictly positive adjusted lead. It requires at least two stable hits on three original return checks, prefix check performance at least as good as both saved comparators, and no higher false onset rate against either comparator in either window. At least 60 verified negative seconds overall and some in each window are necessary. Missing evidence is null in the checks. An observed failure takes precedence over unknown checks. The minimum exposure cannot establish generalization. No independent evaluation is available. Reserve entire separately authorized unseen recordings and approaches for any future frozen single pass, including distractors and negatives, and report each recording and approach separately.

### Private stream for subsequent offline processing

Keep every other file private. Pin the SHA-256 of the completed root `checksums.json` independently. Use the 979-row `selected` array from a verified #22 plan. When joining labels prepared with the older twelve-role binding, also pass `--audit-inputs "$original_bindings"` so the original audit stamp can be checked.

```python
from target_compare import load_stream

records = load_stream(root, "return", "trained_both", selected, retained_pin)
```

The reader verifies the root, window checksums and alignment before returning 500 or 378 eligible decisions. Each private `<window>/<method>.jsonl` includes the original boundary hold where applicable. The `target-1` key is `window, tick_ns, frame, receipt_ns`. Use only fresh observations. `target` is the current observed full-pixel box or null, `rank` is one-based, `track` counts matches, `pause` marks the second match and `first_onset` marks only the earliest pause. Check `invalid`, `reason`, `decision_ns` and `age_ns`. A single match after loss cannot inherit confirmation. `raw.regions` retains the two scores at each proposed center and `raw.peaks` retains separate maxima and locations. Treat missing evidence as unknown. Never send diagnostic files to an agent. The separate per-window diagnostics retain each scored onset and each positive's search coverage, overlap, rank, rejection, competition, displacement and persistence where measurable.

## Generated controls

From this directory with scratch outside git, run the following commands.

```sh
"$py" -B -m unittest -v test_target_compare
work="$(mktemp -d "$TMPDIR/target.XXXXXXXX")"
work="$(cd "$work" && pwd -P)"
"$py" -B -c 'import pathlib, sys, test_target_compare as t; t.generated(pathlib.Path(sys.argv[1]))' "$work"
"$py" -B target_compare.py --inputs "$work/inputs.json" --model "$run" --pin "$pin" --out "$work/result"
```

The mock saved history and sparse boxes are deliberately artificial. The buffer and boundary contain undecodable bytes. These controls exercise alignment and accounting only. Keep them separate from development measurements.
