# Offline floor evidence

The retained photo decisions are the control. The audit explains them without changing replay, loading weights, emitting outlines or running a support alternative. Both windows are development data.

## Reconcile one window at a time

Use the offline interpreter from [README](README.md) and the original immutable bindings and sealed audit from [REVIEW](REVIEW.md). Run only on the approved source machine under a trusted private parent outside git. Check the retained manifests locally before and after each run. Keep originals, first scores, source snapshot and replay instructions read-only. Always choose fresh output names. Preserve incomplete runs and never resume them.

```sh
umask 077
"$py" -B floor_audit.py --inputs "$bindings" --audit "$audit" \
  --window prefix --out "$new_prefix"
"$py" -B floor_audit.py --inputs "$bindings" --audit "$audit" \
  --window return --out "$new_return"
```

Freeze the code, reference, inputs, labels, windows, settings and metrics before each return comparison. Preserve each first result. Tuning again starts a new development version. Each invocation checks the full index and exclusions against the plan. It only decodes evaluated images of its own window. It uses the saved photo target and detector results, recomputes the original review and checks all regions, reasons and capped boxes against the saved record. Any mismatch invalidates the run. The historical sparse proxy report stays separate.

Only the following integer counts go to stdout on success. Selections, substitutions and buffer describe the shared index and must not be summed.

| Window | selections | substitutions | buffer | ticks | boundary | evaluated | parity | geometry_vetoes | model_problems | outlines | authorized |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefix | 979 | 5 | 100 | 500 | 0 | 500 | 500 | 500 | 0 | 0 | 0 |
| Return | 979 | 5 | 100 | 379 | 1 | 378 | 378 | 378 | 0 | 0 | 0 |

These are the source-machine operator's aggregate results for the unchanged audit at f94d64a. The detector conflicted on 518 samples. All 346 target margins, 346 corridors and 532 no-target fallback regions fell below 92% of pixels within 15 levels of the base. None failed low texture. No region had a sole veto. Even removing both support reasons in analysis freed zero samples. This identifies a ubiquitous check, but cannot tell us which rejections were wrong. There were no independent real floor judgments. Real thresholds remain frozen.

### Private results and scoring

Keep every file local. The run seals counts, per-sample diagnostics in `actual.jsonl` and aggregates in `scores.json`. Optional `--labels` takes the same window's completed `review_labels.py` result. After complete control parity, `read_labels` joins on all eight binding fields. Only the fixed probe takes reference coordinates from review. It writes `fixed.jsonl` separately. No judgment enters inference. Without review the fixed probe is absent and actual regions have unknown evidence.

- `area` is the padded target, `corridor` runs from its center to the bottom and `fallback` is the lower central region without a match. The control keeps the original shape cap per call. The per-region logs include separate support, conflict and model status. Missing support, model failure and no match do not count as hazard detections.
- Score coverage independently for every proposed region. An overlapping hazard or explicit conflict on identical bounds counts as blocked. Clear requires both a matching explicit negative and complete floor coverage. Unknown tiles, gaps and changed bounds without positive evidence remain unknown. Region counts can overlap. Box localization uses any positive intersection per object per region. Identity uses supported detector classes only.
- Combinations group sorted veto sets. Removing one reason can clear only regions with that sole veto. This is a count, never a new decision. A missed conflict counts even on a hold. Rates with no opportunities are null.
- Each adjacent pair remains within its window. A matched pair needs stable photo tracking and both predicted centers inside the exact target labels. False holds require two independently clear, dry observations with possible liquid ruled out. A raw proposal needs two eligible assessments and stable tracking. Final outlines in the retained audit are the saved photo results. Blocked and unknown opportunities are counted separately.

## Consume an assessment

```python
from floor_evidence import assess
from floor_support import with_small_objects

original = assess(sample, img, target, detections, problem)
stricter = with_small_objects(img, original)
```

Pass the exact eight-field sample dictionary, its decoded image, the matched pixel box or None and both values from `Detector.infer`. The optional second call adds a small dark component veto on that same image. It preserves existing support, conflicts, reasons and model failures. It never calls experimental support. The sample result has `regions` with `name`, `bounds`, `supported`, `conflict`, `model_problem`, `reasons` and `eligible`. Sample eligibility additionally needs a target. Eligibility alone cannot establish identity, independent clearance or a fresh pair.

For a mode comparison, pass two `floor_policy.Observation` values to `suggest` and supply the tracker's stable flag. Each observation needs a floor assessment, `Prediction(loose, mark)` from independent region scores and processing-adjusted receipt age in nanoseconds. Keep both scores, including mixtures. Missing scores hold. Raw labels use [the frozen cutoffs](DEBRIS_RESULTS.md) of 52 and 31 votes out of 64. The shared `debris_model.suggest` gate requires at least 56 votes for one candidate and fewer than three for the other. Two confident negatives on clear supported floor without a target can give no action.

Supply the same verified identity, independent clearance, hard surface with known compatibility and provenance, no possible liquid and no ambiguity for both fresh observations. The default is hold. No pixel color or detector silence establishes compatibility. Pass only independent pre-existing evidence, never scoring labels. The caller is responsible for rejecting invalid or frozen frames before constructing observations. No mode authorizes motion.

## Generated comparison

```sh
"$py" -B -m unittest -v
"$py" -B benchmark.py --model "$model" --out "$new_control"
"$py" -B floor_benchmark.py --model "$model" --out "$new_comparison"
```

Use the pinned public CPU detector from the README. No recorded input is accepted. The original benchmark supplies the five drawing families at three positions. Additional drawings place thin lines, small obstructions, reflective liquid proxies, glare and occlusion at the same offsets. Other pairs cover ambiguity, texture, missing coverage, gradients, flat or plain floor, dry controls and three model errors.

The generated-only `experimental` function fits a median on each tile across both sides and the full length. It requires at least 75% background per tile and 92% local agreement within 15 levels, bounded texture and color, adjacent median changes up to eight levels and a total span up to 16. Only tiny clustered dark specks inside the target are discounted for background fitting. Original surface, shape, detector and added small-object vetoes inspect the full regions. No real replay calls this estimator.

### Observed generated outcomes

The pinned detector ran on 41 pairs. The benchmark uses simulated material votes and positive external clearance even on blocked drawings to expose missed vetoes. Scoring uses generated truth only after both predictions. Fixed speck regions had 152/162 reviewed regions and actual proposals had 152/161. Pair outcomes below were identical in the two comparisons. Raw and final decisions are scored independently.

| Method | Raw proposals | Final outlines | Unsafe raw / final on 30 blocked | Unsupported raw / final on 5 unknown | False holds on 5 matched clear |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 5/41 | 5/41 | 3 / 3 | 1 / 1 | 4/5 |
| Original plus small-object veto | 2/41 | 2/41 | 0 / 0 | 1 / 1 | 4/5 |
| Experimental local support with added veto | 2/41 | 2/41 | 0 / 0 | 0 / 0 | 3/5 |

- All methods detected 12/12 target-margin conflicts. The original missed 3/30 corridor conflicts, all small obstructions. The added veto caught all three. It still accepted a flat patch with missing local texture. Only the tile estimator withheld that pair.
- Two supported dry pairs passed the local checks. A mild brightness gradient triggered only the original global agreement veto. The three remaining clear pairs deliberately lacked a working detector and correctly held. Plain supported floor yielded no action. No method authorized motion.
- The original drawing benchmark withheld all 15 conflicts. Each shape box overlapped its object. Detector boxes hit 3/3 stools and 3/3 cables and missed all bags, shoes and people. Neither supported identity succeeded (0/3 bags and 0/3 people). Stool, cable and shoe identity remain unknown. The new report counts each intersecting region separately.
- The policy tests hold the same drawn tread and mark scores on a rug, unknown or incompatible floor, or possible liquid. Only the compatible hard-floor control can suggest mop. These tests exercise the gate with supplied scores. They do not measure recognition accuracy.

Independent real clearance, material identity and mop accuracy remain unverified. Any future evaluation needs separately authorized unseen recordings and approaches held out in full, including negatives and distractors. Freeze before one pass and report by recording and approach. Never split adjacent frames randomly. These checks establish no trial readiness.
