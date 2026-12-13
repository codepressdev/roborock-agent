# Real robot-camera data: detector results

These are aggregate, media-free findings from the real-data detector work (plan #33). Public data came from HD10K and TACO ([source verdicts](DATASETS.md)). The fine-tuned detector is YOLOX-Nano ([`train_detector.py`](train_detector.py)). The scorecard is [`real_eval.py`](real_eval.py), and the private replay is [`fresh_compare.py`](FRESH.md) with its `real-1` arms. No images, paths, identifiers, per-example rows or weights appear here or anywhere in this repository.

**Bottom line:** no arm found any of the 3 recorded return checks, and none authorized anything. That covers the 8 prior arms, the 3 fine-tuned detectors and zero-shot YOLOX-Nano, under both schedules in both orders. The single private recording is a development comparison only: it is not validation, and nothing here establishes readiness for physical work. On public robot-camera data, the real-only fine-tune finds litter far better than every prior arm. Its liquid class, however, collapsed into near-constant holds, and the YOLOX-S hazard stage alone takes about 224 ms of the 400 ms evidence limit on one CPU thread.

## Provenance

Every number below comes from an `aggregate.json` that the Orchestrator verified on the machine that produced it: an empty `COMPLETE`, no `INCOMPLETE`, and every `checksums.json` entry matching.

- **Code.** Training used main at 741976f. The replay used main at 0dae59a. Both ran from fresh local copies with no edits.
- **Data.** HD10K and TACO archives were downloaded independently on each machine, and their SHA-256 values matched. Both machines' manifests have identical rows, splits, counts, classes, duplicate screen and options; the file digests differ only by build time. Splits are by HD10K recording and by TACO batch.
- **Test split discipline.** The test split was scored once per arm. One TACO attempt per machine was refused before use and redone in a new folder: on the 128 GB machine by the one-look seal before any row was scored, and on the source machine by the prior-model frame-size limit after one prior-arm row, which was never read.
- **Training.** YOLOX-Nano was initialised from the official COCO checkpoint, verified by SHA-256 and a pickle-global allow-list before a weights-only load. Training ran 20 epochs at each of 416 and 640, with seed 0 on Apple GPU, keeping the epoch with the best mean F1 on the tune split. Every run's ONNX export matched its PyTorch predictions on 13 fixtures (max abs diff 0.0).
- **Machines.** The 128 GB machine used public inputs only and trained real-only, HD10K-only and TACO-only. The source machine retrained real-only independently and trained real + fictional and fictional-only. Only the source machine touched the fictional pack or the recording. No model, output or private input moved between machines.
- **Timing.** CPU timings are single-thread OpenCV (`setNumThreads(0)`, which runs sequentially on this macOS build), with nothing else training at the time.

## Honest labels

Real data has only `litter` (HD10K solid waste, TACO litter) and `liquid_stain` (HD10K coffee and tea stains).

- **Litter is not crumbs.** Large flyers and bottles are not proof that the robot could see vacuumable crumbs. Real-data recall here says nothing about crumbs.
- **Liquid holds.** A liquid stain is never scored as a dried mark or as clean, and any liquid detection holds the whole frame.
- **No real mark class.** Neither dataset has dried marks, so mark results exist only on the fictional pack.

## Reproduction across machines (real-only, tune split)

| | 416 pass | 640 pass (chosen) | Thresholds (litter / liquid) |
| --- | --- | --- | --- |
| 128 GB machine | best epoch 7: litter F1 0.575, liquid F1 0.224 | best epoch 15: litter 0.803, liquid 0.166 | 0.111 / 0.010 |
| Source machine | best epoch 7: litter F1 0.575, liquid F1 0.224 | best epoch 10: litter 0.843, liquid 0.042 | 0.132 / 0.010 |

The 416 pass reproduced exactly. The 640 pass diverged: PyTorch warns that an Apple-GPU scatter-add used in training is not deterministic, so small differences grow over epochs. On the HD10K test split the two real-only models then differ visibly (table below). Clean false alerts were 2/133 on one and 24/133 on the other. Treat single-model differences of that size as noise between equally valid trainings, not as an effect of the training data.

An earlier attempt with early stopping (patience 5) stopped the 416 pass at epoch 6, while the cosine schedule was still at a high learning rate. Both machines were rerun with a fixed 20-epoch budget, and the aborted runs are retained locally.

## Public scorecard: HD10K test

2,000 front-camera frames in 12 recordings (about 2 Hz), 133 of them clean, holding 2,603 litter and 1,661 liquid objects.

- **Hit rule.** A hit is a prediction centred in an unmatched box of the class.
- **Small.** Recall for objects under 64 px² at 416 input.
- **Returns.** A litter object found again after at least 1 s out of view: 23 events.
- **Clean alerts.** Litter or mark calls on the 133 clean frames.
- **Abstention.** Frames held, mostly liquid holds.
- **ms.** Median single-thread CPU time per frame for that detector alone, without the hazard or floor stages.

| Arm | Litter recall [95% sequence bootstrap] | Precision | Small | Returns | Clean alerts | Abstention | ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Real-only, source model (640) | 0.726 [0.698, 0.852] | 0.535 | 0.398 | 5/23 | 24/133 | 0.94 | 78 |
| Real-only, 128 GB model (640) | 0.680 [0.633, 0.882] | 0.458 | 0.351 | 2/23 | 2/133 | 0.91 | 76 |
| Real + fictional (640) | 0.614 [0.544, 0.910] | 0.606 | 0.355 | 4/23 | 4/133 | 0.94 | 78 |
| HD10K-only (416, 128 GB) | 0.510 [0.460, 0.733] | 0.530 | 0.152 | 1/23 | 8/133 | 0.89 | 32 |
| TACO-only (416, 128 GB) | 0.320 [0.059, 0.382] | 0.414 | 0.054 | 0/23 | 17/133 | 0 | 33 |
| Fictional-only (416) | 0 | n/a | 0 | 0/23 | 26/133 (marks) | 0 | 33 |
| #15 (`fixed15`) | 0 (abstains on every frame) | n/a | 0 | 0/23 | 0/133 | 1.00 | 12 |
| #23 (`fixed23`) | 0.015 | 0.047 | 0 | 0/23 | 69/133 | 0 | 30 |
| #31/#32 `family500_common` | 0 | n/a | 0 | 0/23 | 5/133 | 0 | 30 |
| #31/#32 `family500_tune` | 0 | n/a | 0 | 0/23 | 21/133 | 0 | 30 |
| #31/#32 `family2000_common` | 0 | 0 | 0 | 0/23 | 6/133 | 0 | 30 |
| #31/#32 `family2000_tune` | 0 | n/a | 0 | 0/23 | 41/133 | 0 | 30 |
| Zero-shot YOLOX-S | 0.030 | 0.281 | 0.001 | 0/23 | 22/133 | 0 | 234 |
| Zero-shot YOLOX-Nano | 0.009 | 0.047 | 0 | 0/23 | 51/133 | 0 | 35 |
| Zero-shot NanoDet-Plus | 0.115 | 0.081 | 0.004 | 0/23 | 131/133 | 0 | 30 |

Recall by size at 416 input for the source real-only model: under 64 px² 0.398, 64 to 255 px² 0.854, 256 px² and over 0.937. The zero-shot COCO detectors have no litter, crumb or stain class, so they are scored class-agnostically and fail. The #23 and #31/#32 arms emit mostly mark calls on real frames, and none of those can be right, because real data has no marks.

**Liquid.** The liquid class did not train usefully. Its tuned threshold fell to about 0.01 on every arm that had it, so liquid fires on almost every frame. Liquid recall looks high (0.83 to 0.84 on the source models) only because of that. The real-only and real + fictional detectors held 91% to 94% of HD10K test frames, including 22 to 28 of the 133 clean frames. Litter calls overlapped 849 to 1,027 of the 1,661 liquid objects; those frames were held, but the detector does not separate stains from debris. Holding is the safe failure, but as configured these detectors cannot alert usefully.

## Public scorecard: TACO test

200 handheld photos, mostly outdoors, holding 816 litter objects and no liquid.

| Arm | Litter recall | Precision | Frames held on false liquid |
| --- | --- | --- | --- |
| Real-only (source / 128 GB) | 0.320 / 0.436 | 0.784 / 0.686 | 89 / 182 of 200 |
| Real + fictional | 0.306 | 0.799 | 183/200 |
| TACO-only | 0.352 | 0.822 | 0 |
| HD10K-only | 0.123 | 0.671 | 131/200 |
| Fictional-only | 0.012 | 0.200 | 0 |
| #15 | 0.001 (abstains on 98% of frames) | 0.250 | 0 |
| Zero-shot YOLOX-S / YOLOX-Nano / NanoDet-Plus | 0.056 / 0.051 / 0.138 | 0.42 / 0.46 / 0.43 | 0 |

The #23 and #31/#32 models refuse frames larger than they were built for, which rules out TACO photos up to 4,000 px wide, so they have no TACO score. The false liquid holds on a dataset with no liquid confirm the collapsed liquid threshold.

## Fictional pack test

50 photorealistic fictional natives, 20 of them clean. Their source images are disjoint from every training split.

| Arm | Loose recall | Mark recall | Clean alerts |
| --- | --- | --- | --- |
| Fictional-only | 0.70 (17 false) | 0.55 | 10/20 |
| Real + fictional | 0.15 | 0.40 | 1/20 |
| Real-only | 0.50 | 0 | 4/20 |
| #23 | 0.50 | 0.50 | 20/20 |
| `family500_common` / `family2000_common` | 0.50 / 0.50 | 0.35 / 0.30 | 3/20 / 6/20 |
| `family500_tune` / `family2000_tune` | 0.10 / 0.25 | 0.40 / 0.50 | 5/20 / 10/20 |
| #15 | 0.10 (abstains on 66% of frames) | 0 | 6/20 |

Fictional training transfers to fictional test images but not to real ones: the fictional-only detector finds no real litter. Adding the fictional pack to real data cut clean false alerts on HD10K in this one comparison (24/133 to 4/133 on the source machine). That gap is the same size as the gap between the two real-only models, so it is not evidence that fictional data helps.

## Private replay: the recorded approach

This is one recording with 878 eligible samples (prefix and return windows), 4 initial checks and 3 return checks. It ran 12 arms × sequential and skip schedules × 2 orders = 48 runs, under the unchanged 400 ms evidence limit and every hazard, floor and liquid veto. Ranges below span the 4 runs of each arm.

| Arm | Return checks | Initial checks | Detected | Missed | Vetoed (by) | Expired after decision | Total ms p50 / p95 | Detector stage ms | Ticks over 400 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| #15 | 0/3 | 0/4 | 0 | 669–673 | 197–198 (floor 160–161, hazard 37) | 7–12 | 256–259 / 265–270 | 18 | 1% |
| #23 | 0/3 | 0/4 | 0 | 280–333 | 0 | 545–598 | 357–364 / 379–391 | 66–68 | 62–68% |
| `family500_tune` | 0/3 | 0/4 | 0 | 303–327 | 3 (floor) | 548–572 | 357–360 / 377–383 | 66–67 | 62–65% |
| `family500_common` | 0/3 | 0/4 | 0 | 314–321 | 0 | 557–564 | 359–360 / 379–388 | 67–68 | 63–64% |
| `family2000_tune` | 0/3 | 0/4 | 0 | 321–338 | 5–7 (floor, hazard) | 533–551 | 356–359 / 376–381 | 66–67 | 61–63% |
| `family2000_common` | 0/3 | 0/4 | 0 | 321–341 | 0 | 537–557 | 357–360 / 377–379 | 66–67 | 61–63% |
| `grid_off` | 0/3 | 0/4 | 0 | 764–818 | 0 | 60–114 | 299–302 / 311–321 | 5 | 7–13% |
| `grid_on` | 0/3 | 0/4 | 0 | 712–737 | 68–71 (floor 43–45, hazard 25–26) | 70–97 | 299–302 / 314–318 | 5 | 8–11% |
| Real-only | 0/3 | 0/4 | 0 | 149–153 | 515–528 (liquid 504–515, hazard 10–13) | 199–213 | 315–316 / 339–343 | 75–76 | 23–24% |
| Real + fictional | 0/3 | 0/4 | 0 | 119–126 | 520–562 (liquid) | 191–239 | 314–319 / 324–331 | 75–76 | 22–27% |
| Fictional-only | 0/3 | 0/4 | 0 | 716–723 | 131–136 (hazard 101–106, floor 30) | 21–30 | 272–274 / 301–306 | 32–33 | 2–3% |
| Zero-shot YOLOX-Nano | 0/3 | 0/4 | 0 | 747–756 | 59–97 (hazard 48–80, floor 11–17) | 34–63 | 276–284 / 310–323 | 35–36 | 4–7% |

- **Nothing detected.** No arm confirmed and passed a target on any sample: detected is 0 in all 48 runs. Authorizations are 0 in all 48 runs. Skipped (expired-before-decode) samples were 0, and no sample was invalid input.
- **Detection versus expiry.** The #23 and #31/#32 arms mostly expired: 61% to 68% of their decisions were older than 400 ms, so their misses are largely timing, not detection. The fine-tuned real detectors mostly held on false liquid, with about a quarter of decisions expired. The fictional-only and zero-shot detectors mostly missed, and their confirmed targets were blocked by the hazard and floor vetoes. The diagnostic "would have hit if not expired" count is at most 1 for any arm (#15), and it is never granted.
- **Stage profile.** In every arm the YOLOX-S hazard model takes 223–230 ms median, more than half the 400 ms limit, before any debris detector runs. The other stages:
  - floor and geometry checks: 13–14 ms;
  - decode: about 1.2 ms;
  - debris stage: #23 and #31/#32 proposal and scoring 66–68 ms, fine-tuned YOLOX-Nano 75 ms at 640 and 33 ms at 416.
  - Startup is under 100 ms per window, and peak memory is about 0.97 GB.
- **Prior record.** 32 earlier offline passes had already missed 3/3 returns. These 48 runs add 0 hits.

## Candid failures

1. **Return checks.** No arm, old or new, found the 3 recorded return checks.
2. **Liquid.** The liquid class collapsed. Its threshold of about 0.01 makes liquid fire almost everywhere, so the real-data detectors hold most frames on HD10K (91–94%), on TACO (no liquid at all), and on your recording.
3. **Timing.** The hazard stage alone uses about 224 ms of the 400 ms limit. The #23 and #31/#32 arms expire on most decisions as a result.
4. **Reproducibility.** Training on the Apple GPU is not reproducible beyond the 416 pass, and real-only models from two machines differ by an order of magnitude in clean false alerts.
5. **Fictional data.** Fictional-only training does not transfer to real frames.
6. **Labels.** The public data has no crumb or dried-mark class, so nothing here measures crumbs or marks on real images.
7. **Prior arms on TACO.** The #23 and #31/#32 arms cannot score TACO photos.

## Not verified

- No result is on an unseen recording. The single recording is development data.
- No real crumbs or dried marks, and no physical cleaning, were tested.
- The HD10K return proxy is not the same event as a recorded return check.
- The liquid threshold has not been recalibrated. Any recalibration chosen now would be informed by these test results and would need a fresh held-out set.
