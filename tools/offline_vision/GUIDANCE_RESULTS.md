# Vacuum, mop or hold?

**Target improvement failed. Clearance and real mode accuracy remain unverified.** The fixed matcher missed all four initial checks and all three return checks in the source comparison. Keep it as a diagnostic. No result supports physical action.

[Run the opt-in comparison](GUIDANCE.md) · [Original report](REPORT.md) · [Training evidence](DEBRIS_RESULTS.md) · [Floor evidence](FLOOR.md)

## Combined source replay

The source operator verified original and new checksums and terminal markers at c923127. Both approaches are development data. The first combined pass ran under load with 1,075.23 ms startup and 927.7 MiB peak memory. No timing rerun or tuning followed.

| Measure | Initial | Return |
|---|---:|---:|
| Evaluated | 500 | 378 |
| Warm median / p95 ms | 376.40 / 589.51 | 384.95 / 451.57 |
| Samples per second | 2.37 | 2.56 |
| Ticks with backlog | 167 | 25 |
| Expired | 424 | 315 |
| Fresh / supported | 76 / 0 | 63 / 0 |
| Insufficient floor agreement | 76 | 63 |
| Small-object veto / detector overlap | 74 / 34 | 58 / 43 |
| First pause | None | None |
| Stable check hits | 0 of 4 | 0 of 3 |
| Unknown pairs | 499 | 377 |
| Raw proposals / shown / authorized | 0 / 0 / 0 | 0 / 0 / 0 |

**Target failed.** The combined run produced zero pauses, compared with 16 return onsets for matching alone. The 739 expired observations broke persistence. No first pause exists to localize or time. Both the initial non-regression and return criteria failed. No independent negative exposure was available.

**Clearance remains unverified.** There were no independently clear or blocked pairs. Every fresh sample lacked sufficient floor agreement. Vetoes overlap. Zero proposed boxes means zero observed wrong or unsupported proposals, with no evidence of improved detection. All 878 reviewed outcomes held.

Raw scores include expired samples for diagnostics only. Initial / return counts were loose alone 1 / 0, mark alone 433 / 144, both 32 / 231 and neither 34 / 3. Without independent identity, material and floor judgments there is no real confusion matrix or mop accuracy estimate.

## Earlier recognition on development data

The [source comparison in #18](https://github.com/codepressdev/roborock-agent/issues/18) measured matching alone for the fresh methods. The two figures in each cell are initial and return. The windows contain 500 and 378 evaluated samples. Stable hits include the train proxies. Check hits use only the original check subset.

| Method | First pause against sparse labels | Onsets | Stable hits / positives | Check hits | Warm median ms | p95 ms | Expired |
|---|---|---|---|---|---|---|---|
| Saved history | Localized / none | 1 / 0 | 3 of 8 / 0 of 3 | 1 of 4 / 0 of 3 | Unknown | Unknown | Unknown |
| Saved photo | Unknown / unknown | 30 / 22 | 3 of 8 / 0 of 3 | 1 of 4 / 0 of 3 | 94.8 / 96.0 | 124.3 / 115.2 | 0 / 0 |
| Saved without photo | Unknown / unknown | 40 / 4 | 1 of 8 / 0 of 3 | 1 of 4 / 0 of 3 | 94.8 / 96.0 | 124.3 / 115.2 | 0 / 0 |
| Trained scale and motion | None / unknown | 0 / 16 | 0 of 8 / 0 of 3 | 0 of 4 / 0 of 3 | 131.0 / 144.3 | 186.1 / 260.9 | 5 / 15 |

All eleven methods missed every return check. The fixed method processed 7.18 / 6.14 samples per second with backlog on 2 / 7 ticks. Its three return misses involved expiry, ranking and ambiguity. Its mark score crossed threshold on 840 of 878 samples, including 263 with both classes positive. No independent class labels establish how often those scores were correct.

The saved photo method had one later localized proxy onset and 51 unresolved onsets. The five sparse negative seconds provide zero verified negative seconds. Exact first-pause correctness, processing-adjusted lead, reacquisition time and false starts per verified negative minute remain unverified. The development minimum of 60 seconds would still be insufficient for generalization.

## Clearance on development data

The [original floor audit](FLOOR.md) reconciled 878 holds. All 346 target margins, 346 corridors and 532 fallback regions failed the agreement test. Detector conflicts affected 518 samples. No independent clear or blocked judgments establish how many were correct. No reviewed dry pair, reduction in false holds, missed-hazard comparison or real mop claim is established by these totals.

## Held-out synthetic recognition

The [sealed procedural results](DEBRIS_RESULTS.md) used 6,000 training, 1,000 tuning and 1,000 test parents. The fit used 273,736 candidate and 10,688 truth-derived windows including variants. Each binary forest used 14,000 positives and 56,000 negatives. Two fits reproduced both forests. Reloads reproduced 406 boxes and both scores across 13 fixtures. This replay checks the reload and leaves the sealed evaluation untouched.

| Method | True positives | False positives | Misses | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Full loose classifier | 279 | 0 | 1 | 100% | 99.6% |
| Full mark classifier | 291 | 16 | 28 | 94.8% | 91.2% |
| Loose classifier on shared boxes | 104 | 2 | 176 | 98.1% | 37.1% |
| Original matcher | 4 | 39 | 276 | 9.3% | 1.4% |

Both full classifiers met the synthetic precision and recall targets. Matched-recall improvement remains unverified because the original matcher reached only 19.6% maximum recall and has no mark output. Its hard-negative errors were eight chipped floors. The mark classifier produced one false alert each on knots, seams, chips, shadows and obstacles, five on loose examples and six wrong centers. Obstructed and overlapping marks accounted for 26 of 28 mark misses. The single loose miss was beside a mark.

The classifiers retained both labels on 67 of 80 mixtures. With generator-supplied review evidence the policy held all 80 mixtures and all 560 expected holds. It suggested vacuum on 15 of 80 eligible scenes, mop on 142 of 160 and no action on 113 of 200. The remaining 170 eligible cases held. There were 730 total abstentions and no cross-mode errors. These are single-scene controls.

## Sequence and conflict controls

The controlled sequence gave one first alert despite a cable veto, lost the target, reacquired it and showed one bounded rectangle after two fresh matches. The next conflict removed it immediately. Restart, delay, gap, repeat, frozen pixels, decoding failure, ambiguity, incomplete coverage and mode change broke persistence. Separate eligible pairs gave vacuum, mop and no action. Mixed scores including a mark elsewhere, weak scores, unknown compatibility, rugs, possible liquid, blocked and missing evidence withheld suggestions and outlines. Authorization remained false.

The original 15 drawings had zero missed combined conflicts and zero unsafe outlines. Its clear control showed an outline without authorization. The public CPU detector also ran the [41-pair benchmark](FLOOR.md) again. On actual proposals the original check passed five pairs including three small obstructions and one unsupported flat patch. The additive check passed only the dry pair and flat patch. It had zero unsafe proposals on 30 blocked cases, one unsupported proposal on five unknown cases and four false holds on five clear matched cases. The separate generated-only tile estimator passed the dry and mild-gradient pairs. The sequence test counted the unsupported flat proposal before review and withheld it without independent evidence. A deliberately missed labeled cable also counted before removal. These tests supply votes to isolate policy behavior.

## Combined CPU replay

The generated CLI smoke verified both local forests and the pinned public detector, checked 979 selections and five substitutions, skipped the undecodable buffer and held the boundary separately. Fourteen distinct images reached both components. The other 864 evaluated samples deliberately repeated pixels. This tests invalidation and the output contract. Its mock checks and high skip rate cannot measure recognition accuracy or sustained inference speed.

The independent 128 GB CPU check at c923127 used its own procedural checkpoint and the pinned public detector. It assessed 14 fresh samples, held 864 frozen samples, counted the boundary separately and produced zero outlines and zero authorizations. Peak process memory was 936.3 MiB. All 65 offline tests passed on both machines. Only generated fixtures and public assets were used for the second machine.

The full generated CLI run used 878 distinct selections and no frozen holds. Local startup was 591.53 ms and peak memory was 761.4 MiB. Initial / return median times were 265.02 / 295.28 ms and p95 times were 375.43 / 544.10 ms. It processed 3.58 / 1.20 samples per second under variable load. There were 33 / 151 expirations and 467 / 227 supported assessments. Raw scores flagged loose alone on every sample. The combined matcher produced no pauses. The artificial saved history, photo and no-photo streams produced 0 / 0, 30 / 22 and 0 / 0 onsets respectively. All methods missed the mock check boxes. No outlines or authorizations appeared.

The 128 GB full generated run peaked at 894.4 MiB. Warm medians were 245.32 / 245.28 ms. Two expirations per window left 498 / 376 fresh assessments with zero frozen samples, shown outlines or authorizations. Both machines verified both generated runs’ checksums. These are compatibility measurements on drawings.
