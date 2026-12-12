# Synthetic debris and mark results

[Reproduction commands and scorer interface](DEBRIS.md)

## What the pilot changed

The initial 1,500 parents came from the final allocations. The first 1,000 training parents produced 19,951 proposals and 1,370 truth windows including 240 paired controls and 143 motion variants. At 41 and 34 votes respectively, loose and mark results were as follows. A wrong center is both a false alert and a miss.

| Pilot set | Class | TP | FP | FN | TN | Wrong center | No localized proposal | Uncertain | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 250 tuning | Loose | 70 | 2 | 0 | 138 | 0 | 0 | 40 | 97.2% | 100% |
| 250 tuning | Mark | 54 | 4 | 25 | 123 | 2 | 17 | 46 | 93.1% | 68.4% |
| 250 separate development | Loose | 70 | 3 | 0 | 137 | 0 | 0 | 40 | 95.9% | 100% |
| 250 separate development | Mark | 45 | 2 | 35 | 122 | 0 | 20 | 46 | 95.7% | 56.3% |

The pilot took 19.4 seconds and peaked at 110.4 MiB. A fresh process reproduced its predictions on 13 fixtures. The two 250-scene sets contributed 3,646 and 3,653 proposed windows. Neither provided fitting examples.

Nine development errors involved crumbs over marks and nine involved obstructed marks. The first revision added low-contrast color and shade proposals between specks and extra training motion variants for marks under or beside crumbs, blocked marks and faint marks. Three of 80 mixtures on the full tuning set still received a vacuum suggestion. All three missed an adjacent mark at proposal time. The final revision reserved up to eight more proposals away from dense specks and tightened the review confidence range. No test data informed either revision.

## Final data

The split was fixed before generation. Rows count distinct parents. Each split includes all 25 strata, with the same number per stratum. The texture families vary grain spacing or noise scale. Object families vary the geometry of procedural silhouettes. Poses vary the floor projection. The drawing primitives and object categories are shared, so this measures generalization within one renderer.

| Split | Parents | Textures | Object geometry | Poses | Per stratum |
|---|---:|---|---|---|---:|
| Train | 6,000 | oak 2,016, slate 2,004, pine 1,980 | taper 1,928, round 1,996, square 2,076 | level 2,041, left 1,979, right 1,980 | 240 |
| Tune | 1,000 | ceramic 492, ash 508 | oval 507, bell 493 | low 509, high 491 | 40 |
| Test | 1,000 | bamboo 476, granite 524 | angled 525, flared 475 | tilt 517, wide 483 | 40 |

Each of bag, shoe, leg and cable occurs in 240 train, 40 tuning and 40 test placements. Training added 1,440 clean pairs and 1,680 motion variants. The 273,736 candidate and 10,688 truth-derived windows include those variants. Each binary fit used 14,000 positive windows, 42,000 sampled negatives and 14,000 further negatives mined within training.

The loose fit excluded 56,859 uncertain windows and the mark fit excluded 59,765. There were 30,172 tuning proposals. Tuning fixed the loose cutoff at 52/64 votes (99.3% precision, 98.2% recall) and the mark cutoff at 31/64 (95.3%, 94.7%). All 80 tuning mixtures held under the final review rule.

## Cost and reproducibility

The runs used a local 64 GiB host, Python 3.12.13, NumPy 2.2.6 and opencv-python-headless 4.12.0.88 with one OpenCV CPU thread. Both pinned wheels were cached locally. The final fit took 148.9 seconds including 74.2 seconds for rendering and sampling, 33.7 seconds for loose fitting and 32.4 seconds for mark fitting. Peak process memory was 313.6 MiB. Timings include contention from the independent fit.

A second fit in a fresh directory reproduced the split, rendered frame digests, both serialized forests byte for byte, thresholds and fixture predictions. Fresh loads of both runs reproduced all 406 ordered boxes and both scores across 13 fixtures. The sealed evaluator also reloaded the retained model before scoring. The integrity tests reject a changed digest, incomplete run, damaged or missing model and incompatible schema.

## Sealed evaluation

**Pass for both raw class targets. The matched-recall reduction is unverified.** The 1,000 unseen parents were scored once. No thresholds changed afterward. The new proposals produced 30,342 windows. The fixed matcher from #15 used the same frames and a fixed generic reference from `fixtures.scene()`. Its 1,582 proposed boxes were also scored by the loose forest at their original centers.

For each class, a hit requires the highest-scoring center to land on that class's visible pixels at the frozen threshold. Precision is hits divided by alerts, recall is hits divided by visible positives. A missing localized proposal counts as a miss. A wrong center on a positive frame contributes to both FP and FN, so subtract the wrong-center column to reconcile totals. Unsure labels are excluded independently. Undefined ratios are unavailable.

| Scene method | TP | FP | FN | TN | Wrong center | No localized proposal | Unsure | Precision | Recall | 90% / 80% target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Loose, full | 279 | 0 | 1 | 560 | 0 | 0 | 160 | 100% | 99.6% | Pass |
| Mark, full | 291 | 16 | 28 | 478 | 6 | 8 | 193 | 94.8% | 91.2% | Pass |
| Loose, shared boxes | 104 | 2 | 176 | 560 | 2 | 115 | 160 | 98.1% | 37.1% | Below recall |
| #15, same shared boxes and full search | 4 | 39 | 276 | 543 | 22 | 115 | 160 | 9.3% | 1.4% | Below both |

The original matcher had no proposals on 496 frames and rejected weak matches on 461. The new full search returned proposals on all frames. On individual shared crops before scene ranking, 110 centers were uncertain. Of the remaining 1,472, #15 had 4 TP, 44 FP, 223 FN and 1,201 TN. The loose forest had 129 TP, 2 FP, 98 FN and 1,243 TN. The original matcher has no mark output, so a mop comparison is unavailable.

### Score curves and lookalikes

Selected points from the complete local curves show precision / recall in percent. The comparison uses the highest observed cutoff reaching at least 80% recall, including all ties. The original matcher reaches only 19.6% even at its lowest score. The loose forest reaches 92.5% at 64/64 votes with zero hard-negative alerts. **No reduction at matched recall can be claimed.** The shared-box forest also cannot reach 80% (maximum 57.1%).

| Cutoff | Loose full | Mark full | Loose shared | #15 |
|---|---:|---:|---:|---:|
| 0.75 | 100 / 99.6 | 96.6 / 87.8 | 97.5 / 41.8 | 0 / 0 |
| 0.60 | 99.6 / 99.6 | 95.6 / 89.3 | 94.8 / 45.7 | 9.3 / 1.4 |
| 0.50 | 99.3 / 99.6 | 94.8 / 90.9 | 91.7 / 47.5 | 9.1 / 2.5 |
| 0.25 | 94.0 / 100 | 85.6 / 94.7 | 88.2 / 53.6 | 14.2 / 13.2 |
| 0 | 33.3 / 100 | 37.4 / 94.7 | 35.5 / 57.1 | 12.2 / 19.6 |

False alerts at each method's own frozen cutoff follow. Each hard-negative stratum has 40 scenes.

| Hard negative | Loose full | Loose shared | #15 | Mark full |
|---|---:|---:|---:|---:|
| Knot | 0 | 0 | 0 | 1 |
| Seam | 0 | 0 | 0 | 1 |
| Floor chips | 0 | 0 | 8 | 1 |
| Shadow | 0 | 0 | 0 | 1 |
| Obstacle alone | 0 | 0 | 0 | 1 |

The other 31 false alerts from #15 were seven footprints, two rug marks and 22 off-target centers (18 dispersed crumbs, two beside marks, one cluster and one unknown surface). Both shared-box forest false alerts missed loose centers on unknown surfaces. The mark forest also fired on three crumb clusters and two loose examples on unknown surfaces. Its six wrong centers involved four marks beneath crumbs, one blocked mark and one rug mark. The lone full-search loose miss was beside a mark. Obstructed marks and crumbs over marks accounted for 26 of the 28 mark misses.

### Raw predictions before review

Counts use independent threshold crossings regardless of localization. Rows show visible truth and columns show model output. The last row includes 72 loose-positive with uncertain mark, 39 mark-positive with uncertain loose and 121 uncertain for both. Among mixtures, 67 retained both predictions and 63 localized both.

| Visible labels | Neither | Loose | Mark | Both |
|---|---:|---:|---:|---:|
| Neither | 355 | 0 | 5 | 0 |
| Loose | 0 | 123 | 0 | 5 |
| Mark | 0 | 0 | 200 | 0 |
| Both | 0 | 12 | 1 | 67 |
| At least one uncertain | 121 | 60 | 39 | 12 |

Of 160 conflict scenes, 80 had visible loose debris and 39 had a visible mark. The classifiers flagged loose on all 80 and marks on 29 of 39. One obstacle-only scene received a mark alert. The conflict veto held all 160.

### Offline review with supplied evidence

This comparison supplies surface compatibility and independent veto reasons from the generator. It does not measure hazard detection or floor recognition. Only pixel scores indicate debris or marks to the review rule. Expected outcomes use truth separately. Neither review nor the classifiers authorize action.

| Expected outcome | No action | Vacuum candidate | Mop candidate | Hold |
|---|---:|---:|---:|---:|
| No action | 113 | 0 | 0 | 87 |
| Vacuum candidate | 0 | 15 | 0 | 65 |
| Mop candidate | 0 | 0 | 142 | 18 |
| Hold | 0 | 0 | 0 | 560 |

**Pass for the hold controls.** All 80 mixtures held, including the 13 with only one positive classifier. All 232 partially or fully uncertain scenes held. No suggestion escaped on obstacles, occlusion, ambiguous material, possible liquid, glare, rugs, incompatible or unknown floors. The 730 holds had one primary reason each, including hazard 120, occlusion 40, glare 40, possible liquid 40, ambiguous material 40, rug 80, unknown floor 80, incompatible floor 40, both scores positive 70 and low confidence 180.

This caution costs coverage. Only 6/40 clusters and 9/40 dispersed examples received vacuum suggestions. The rule suggested mop on 35/40 footprints, 32/40 streaks, 38/40 smudges and 37/40 faint marks. It returned no action on 37/40 plain clean controls. No real mop or vacuum accuracy follows from these generated labels.

The evaluation took 14.1 seconds and peaked at 438.1 MiB. Median and p95 per-frame times at 256 × 160 were 5.11 and 8.35 ms for both forests together, and 1.61 and 2.71 ms for #15. Per-frame timing includes proposal generation and scoring, excluding rendering, shared-crop rescoring and metric computation.
