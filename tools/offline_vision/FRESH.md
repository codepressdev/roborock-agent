# Freshness-aware offline comparison

This optional benchmark compares visible loose clusters and dried-looking marks. It never grants motion, establishes moisture or material, or tests physical suitability. The two recorded approaches are development data. Keep remote viewing off. Prior training, replay and scoring commands retain their existing defaults.

## Local commands

Use the pinned [family environment and locally built version 2 plan and fit](FAMILY.md), the [full #23 fit](DEBRIS.md) and the existing pinned CPU detector. Use one machine per independent run. Do not copy weights, source evidence or results between hosts. Run from this directory with physical absolute paths on a trusted local disk, no links, outside Git. Each output must be a new sibling directory under a private parent. Use independently retained SHA-256 pins.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
"$py" -B -m unittest
"$py" -B fresh_compare.py qa --plan "$plan" --plan-pin "$plan_pin" --out "$qa"

"$py" -B fresh_compare.py pack --plan "$plan" --plan-pin "$plan_pin" \
  --fit "$fit" --fit-pin "$fit_pin" --model "$old" --pin "$old_pin" \
  --detector "$detector" --out "$pack_result"
```

The optional blind QA export opens only tuning originals. Each numbered sheet shows original, half and quarter scale from top to bottom. Compare left pixels with right masks. Green indicates loose, magenta mark and amber excluded pixels. No predictions appear. Review all 25 originals and at least five related scaled views before the sealed pass. Document label limitations. Never use model agreement to adjudicate truth.

Only the Orchestrator runs the source command on the recording host, using the original [review audit](REVIEW.md) and the [extended photo binding](GUIDANCE.md).

```sh
"$py" -B fresh_compare.py source --plan "$plan" --plan-pin "$plan_pin" \
  --fit "$fit" --fit-pin "$fit_pin" --model "$old" --pin "$old_pin" \
  --detector "$detector" --inputs "$bindings" --audit-inputs "$original_bindings" \
  --audit "$audit" --out "$source_result"
```

Omit `--audit-inputs` only if the same binding created the audit. Append `--prefix-labels DIR` or `--return-labels DIR` only for existing completed independent judgments. Missing coverage is unknown. No new recording labels are requested.

Freeze code, inputs, arms and thresholds before evaluation. Keep the first completed result. Both scoring commands validate models, recipes, environment and digests before and after. The source command also verifies both historical reports, bindings, windows, exclusions, saved event streams and audit. Never edit the Python directory mid-run. An interrupted source run retains private completed window pairs in `partial-*.json`. Leave the run incomplete. Never resume or publish partial results. Retry failed runs with new paths. Only a run with an empty regular `COMPLETE`, no `INCOMPLETE` and intact `checksums.json` is usable. Keep every file local. Publish only reviewed aggregate findings from `aggregate.json` version `fresh-1`. Remove these drivers and the small matcher method extraction to roll back.

## Frozen arms

- `fixed15` uses the original photo matcher with its ambiguity rule and 0.60 cutoff. The pack uses the same generic fixture reference as the original evaluator. Mark performance is unavailable.
- `fixed23` uses the saved forests at 52/64 loose and 31/64 mark. Synthetic classification uses the original proposal scorer. Recorded comparison uses the trained scale and motion matcher from guidance replay. Saved history, photo and ablated streams remain separate.
- `family500` and `family2000` load the two fits bound to this plan. Both include training originals and nested whole-view variants. The drivers reject donor or trajectory fields in training recipes. All edits and donor tracks are outside scoring. The initial 40 tracks had visible pasted boundaries and copied seams. Version 2 excludes all 40 training, five tuning and five test tracks, including twins. See `excluded_tracks`.
- Pack-only `procedural500` and `procedural2000` train in memory on nested prefixes of procedural training parents. They match the total number of views, window features, positive caps, hard-negative mining and tune allocation. The procedural parents are independent draws, so the number of independent originals differs. Each paired comparison uses both `_common` (#23 cutoffs) and `_tune` (native tuning only).
- `grid_off` and `grid_on` score the same 10 by 6 local windows in the lower 60% plus the broad forest search. Ranking uses template similarity with a 0.70 minimum and the tuned larger fit. The off arm resets association before every observation. It cannot confirm a pair. The on arm uses the existing motion matcher. Neither changes the floor policy.

## Reading the pack

`cards[group][arm]` reports pooled scores. `families` repeats these tables by anonymous source sheet, withholding singletons. All groups use the same original sources. Only `native` is primary. `scaled` contains area-resized half and quarter views with replicated borders. After a complete tracking reset, `return` contains two half-size views shifted right five and seven pixels. All derivatives are correlated stress tests. Labels follow nearest-neighbor projection and any overlapping ignored pixels remain uncertain. Padding has no localization truth. Known negative interiors remain negative. A positive class below five loose or 22 mark pixels becomes unknown and contributes to visibility loss.

- Confusion counts use truth/prediction pairs including mixtures, unknown truth and abstention. A positive alert needs a peak at threshold. A hit needs its center on the visible class mask. A wrong known center counts as FP and FN. Ignored centers have no precision credit or penalty and still miss a visible target. A missing prediction cannot hit. Clean alerts count any positive class once per supported clean scene.
- Per-class TP, FP, FN and TN use scene peaks. Precision and recall include percentile intervals from 1,000 whole-sheet bootstrap resamples with seed 418, omitting undefined draws. With one sheet there is no interval. Undefined ratios are null. Region recall counts connected visible components below 64, 64–255 and at least 256 pixels. Empty bins are unavailable.
- Forest-only arms track the strongest positive box with the original track logic. Confirmed hits need consecutive observations of the same projected source component. Swaps count changed component or class among links with two known identities. Return recall scores only the second post-loss view against visible returns. The first view cannot confirm.
- Hazard misses count flagged scenes without a conflict in the assessed target and corridor or fallback area. Clean conflicts count vetoes on supported clean scenes. These are scene-level proxies. Masks provide no independent compatibility or clearance evidence, so all synthetic decisions hold.

## Reading source runs

Each of eight arms runs sequentially and with pre-decode expiry skipping. The second repeat reverses order. Each window starts afresh. Of 979 verified selections with five substitutions, 100 buffer ticks are skipped and one pre-window receipt is held. The two windows score 500 and 378 eligible samples. Simulated work starts at the later of tick and previous completion. Age includes receipt delay, backlog and actual monotonic processing through decision. Both schedules reject evidence older than 400 ms. Gaps, stale inputs, duplicates, frozen pixels, corrupt frames, failures, skips and expiry clear confirmation.

Each `runs` entry names the arm, schedule and repeat. Its `timing` covers all 879 visited ticks, including holds and zero stage costs on skips. Throughput includes traversal and excludes setup and post-scoring. Stage milliseconds include decode and hashing, proposal generation, classification, ranking and tracking, hazard and floor checks with decision overhead, and total service. See each window for separate timings.

The current arm occupies the historical `trained_both` slot in each window. Read `proxy` and `exact` separately. The first onset is irrevocable, with localization and lead measured independently. Later hits cannot repair it. Unknown onsets stay unscored. `check_losses` isolates the four initial and three return checks. `modes` separates all raw crossings from timely mark crossings. Neither provides independent labels. `clearance` and `gates` retain the existing independent review and veto rules. `vs_sequential23` also requires improved return hits, preserved initial checks and first localization, and no increase in verified false onsets against sequential #23 in that repeat. A measured failure takes priority over missing evidence. Inspect both repeats and report disagreement.

## Detector arms (version real-1)

The source command can add the fine-tuned detectors from `train_detector.py` and the zero-shot YOLOX-Nano from `zero_shot.py` as extra arms. Repeat `--detector-run NAME=PATH:PIN` once per arm. Use a COMPLETE `train_detector.py` run directory and its ONNX SHA-256 for `yolo_real`, `yolo_real_fict` and `yolo_fict`. Use the official YOLOX-Nano ONNX file and its retained pin for `nano0`. Without `--detector-run`, the command, its outputs and `aggregate.json` are unchanged.

```sh
"$py" -B fresh_compare.py source ... \
  --detector-run yolo_real="$real_run":"$real_pin" \
  --detector-run yolo_real_fict="$mixed_run":"$mixed_pin" \
  --detector-run yolo_fict="$fict_run":"$fict_pin" \
  --detector-run nano0="$nano_onnx":"$nano_pin"
```

- Fine-tuned arms load through `onnx_detector.load(run, pin)` and keep the per-class thresholds tuned in their `run.json`. `nano0` loads through `zero_shot.load("yolox_nano", path, pin)` at its default 0.30 score floor. The class list comes from each run.
- Classes map through the `real_eval` correspondence. `litter`, `loose` and every class-agnostic `nano0` box use the loose slot. `mark` stays mark. Any `liquid_stain` detection holds the whole frame, with no target, no streak and no candidate (reason `liquid_hold`).
- The best detection per slot enters the unchanged `trained_both` association: two consecutive hits, ambiguity, class change, motion registration and discontinuity. Detector confidence replaces the reference-photo signature for ranking. A present slot enters the frozen floor policy as 1.0 and an absent one as 0.0. Thresholds, the mixture rule, the 400 ms limit, schedules, windows and the YOLOX-S hazard and floor vetoes are unchanged, and they run after the detector. Without any detection a detector arm reports no candidate. It never suggests no action.
- All four arms are always listed in `real.arms`. An arm that was not supplied, failed to load (for example a pin mismatch) or has a class outside the correspondence is `unavailable`, with `reason` `not_supplied`, `load_failed` (only the exception type is kept) or `unmapped_class`. It does not run. Pins are recorded in `settings.json` only. Every pin is checked again after the run.
- Detector arms append `runs` entries with the same fields plus `version: "real-1"`, including `gates` and `vs_sequential23` against sequential #23 in the same repeat. Prior arms' `runs` entries are unchanged and run first in repeat 1.

With any `--detector-run`, OpenCV is set to `setNumThreads(0)` (sequential on this macOS build, where GCD ignores 1) before inputs are frozen and before every window. `aggregate.json` then also holds a `real` section, version `real-1`, with `limit_ms`, `threads`, `arms`, `caveats` and one `runs` entry per arm, schedule and repeat, prior arms included:

- `profile` (pooled, and per window under `windows`) gives median, p95, max and mean milliseconds for `read_decode` (read, decode and hash), `detector` (proposals, or the detector forward pass and decode), `classify_rank` (forest classification or slot mapping, plus ranking), `tracking` (association), `hazard_model` (YOLOX-S), `floor_geometry` (floor, geometry and small-object checks), `decision` (candidate and pairing) and `total`. Stage times cover eligible ticks that ran inference, with absent stages counted as 0. `unattributed` is total minus the stages, which is only the bookkeeping between laps. `read_only` and `not_read` count the other eligible ticks, and `read_decode_all` times every read. `over_limit_share` is the share of eligible ticks whose age at decision exceeded 400 ms, skips included.
- `startup_ms` is matcher and hazard-model setup summed over both windows. Detector load time is `real.arms[name].load_ms`. Prior arms load together during the frozen input check, so their load time is not separated. `peak_rss_mib` is the process peak RSS when the run finished. It only grows across runs.
- `attribution` labels every eligible sample once. `detected`: a confirmed (two-hit) target passed the floor and hazard checks. `vetoed`: a confirmed target was blocked, or a liquid hold applied (`vetoed_by` `liquid`, `hazard_model` or `floor_geometry`). `missed`: a valid decision without a confirmed target. `expired_before_decode`: skipped by the skip schedule. `expired_after_decision`: decision age above 400 ms. `invalid_input`: gaps, stale, duplicate, frozen or corrupt input, or a model failure (`invalid` gives the reasons). `by_truth` splits the counts by proxy label: present, absent or unknown. `hits` uses the proxy rule: a confirmed target centred in the labelled box. `would_hit_if_not_expired` counts expired-after-decision samples whose decision before expiry would have hit. It is diagnostic only, never granted (`would_hit_granted: false`), and expiry always applies.
- `checks` gives `return_checks` and `initial_checks` hits out of the available checks. `authorized` is always 0.

Only the Orchestrator runs this on private data. Tests use the generated recording, a stub predictor and a stub hazard model.

## Reviewed evidence

The Orchestrator inspected 25 native tuning views and ten related scaled derivatives blind to predictions. No obvious swaps were observed. One ambiguous view was correctly ignored. Coarse boxes missed some edge crumbs and included floor. One faint mark nearly disappeared at quarter scale. Padding artifacts limit interpretation of derivatives. No sealed performance or timely return improvement is established by this inspection.

### Sealed synthetic results

The Orchestrator scored 50 native originals from two sheets. Each class appeared in 20 views, including 10 mixed views. The first two score columns count localized TP/FP/FN/TN on originals. A wrong center can count as both FP and FN. Clean alerts count supported clean views with any alert. The last two columns count confirmed returns on related scaled views after simulated loss. NA means unavailable.

| Arm | Loose TP/FP/FN/TN | Mark TP/FP/FN/TN | Clean alerts /10 | Loose returns /20 | Mark returns /20 |
|---|---:|---:|---:|---:|---:|
| family2000_common | 10/1/10/30 | 6/11/14/21 | 2 | 5 | 6 |
| family2000_tune | 5/0/15/30 | 10/17/10/16 | 4 | 2 | 13 |
| family500_common | 10/1/10/30 | 7/7/13/25 | 1 | 6 | 6 |
| family500_tune | 2/0/18/30 | 8/10/12/22 | 1 | 2 | 9 |
| fixed15 | 2/15/18/21 | NA | 3 | 2 | NA |
| fixed23 | 10/21/10/14 | 10/19/10/14 | 10 | 10 | 8 |
| grid_off | 5/0/15/30 | 11/20/9/13 | 6 | 0 | 0 |
| grid_on | 5/0/15/30 | 11/20/9/13 | 6 | 0 | 0 |
| procedural2000_common | 10/21/10/14 | 10/18/10/15 | 10 | 8 | 9 |
| procedural2000_tune | 10/21/10/14 | 9/17/11/16 | 9 | 9 | 8 |
| procedural500_common | 9/21/11/14 | 9/18/11/15 | 10 | 9 | 8 |
| procedural500_tune | 9/21/11/14 | 8/16/12/16 | 9 | 9 | 8 |

At common cutoffs, the 2,000-augmentation family fit matched #23’s 10 loose hits and reduced clean alerts from 10 to 2, but mark hits fell from 10 to 6. With tuned cutoffs, it localized 5/10 and 0/10 loose targets across the two sheets and 7/10 and 3/10 marks, respectively. It missed all four small scaled loose regions. No tiny regions were available to score.

Every arm held on 50/50 originals and flagged conflicts on all 10 hazard views. Neither grid arm confirmed a simulated return. These synthetic results do not establish improvement on the source recording.
