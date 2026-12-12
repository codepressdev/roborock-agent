# Offline replay results

**The photo helped on the development approach. It did not beat the saved alert or recover the return.** Both approaches came from one recording. No motion was authorized. No real stop, cleanup or docking outcome was established.

## Observed on the source machine

We froze a development prefix of 500 half-second ticks, discarded the next 100 ticks and restarted for the remaining 379. The split was set from supplied notes and sparse annotations. Only development images and the reference informed detector choices. The former classifier used the same recording, including background examples in the later window. Its saved table is a descriptive comparison. All 979 receipt selections matched after skipping exact training and background IDs on five ticks. The audit used index metadata across the buffer. Neither detector ran on buffer images.

The first unscored photo pause came at 23.10 s, well before the first **localized** pause at 181.59 s. The first return pause at 301.10 s was also unscored. An application reacting to the first pause could therefore interrupt the approach long before the useful alert. The replay kept scoring the recorded sequence regardless of flags.

| Window and method | Pauses / unscored | Localized pauses | Stable misses / positive ticks | Misses on check subset | False starts / negative ticks | Stable on negatives | Visual lead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development, saved | 1 / 0 | 1 | 5 / 8 | 3 / 4 | 0 / 8 | 0 | ~3.00 s |
| Development, photo | 30 / 29 | 1 | 5 / 8 | 3 / 4 | 0 / 8 | 2 | ~2.41 s |
| Development, photo removed | 40 / 38 | 1 | 7 / 8 | 3 / 4 | 1 / 8 | 3 | ~1.41 s |
| Frozen return, saved | 0 / 0 | 0 | 3 / 3 | 3 / 3 | 0 / 2 | 0 | No alert matched |
| Frozen return, photo | 22 / 22 | 0 | 3 / 3 | 3 / 3 | 0 / 2 | 0 | No alert matched |
| Frozen return, photo removed | 4 / 4 | 0 | 3 / 3 | 3 / 3 | 0 / 2 | 0 | No alert matched |

- We used the supplied approximate boxes. Each label contributes its nearest tick, including proxies for four development training views. A stable detection requires two consistent samples and the current center or saved peak inside the box. A pause starts on the second hit. For event timing only, use the nearest annotation within 350 ms. The first localized photo pause matched a training-view proxy. Adjacent images are correlated and proxy boxes can drift.
- Background indicates target absence only. Negative exposure is just four seconds in development and one second on return. That gives 0, 0 and 15 false starts per labeled minute respectively in development and 0 for each method on return. There were 484 and 374 unlabeled ticks. Unscored pauses could include many false alarms.
- Supplied notes put first passage out of view near 184 s. The saved decision at 181 s lacks processing measurements. The photo decision included 89 ms processing and used evidence 213 ms old. Removing only the signature weight delayed the localized pause to 182.59 s including 88 ms processing. The return has no confirmed last-visible time. No late localized alerts occurred. Receipt time does not measure capture or braking.

### Obstacle review

| Window | Model conflict | Floor or shape conflict | Either | Hazard without stable match | Stable match vetoed | Holds / ticks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 216 / 500 | 500 / 500 | 500 / 500 | 361 | 139 | 500 / 500 |
| Return | 302 / 378 | 378 / 378 | 378 / 378 | 315 | 63 | 379 / 379 |

One return boundary tick had only a pre-window frame and was withheld. Geometry vetoed **every** evaluated tick. At the useful photo pause it reported low floor support, a solid region and a suspect surface. This extreme conservatism gives no evidence that the rule can distinguish safe patches in real footage. There were zero outlines and zero authorizations on 879 ticks.

Across 878 model evaluations, predicted classes included person on 488 ticks, chair on 275, handbag on 14, backpack on one and suitcase on 42. Chair detections cannot establish stool identity. Shoe, cable and stool have no dedicated labels here. The supplied files have no independent object boxes, surface labels or corridor judgments. Historical mentions cannot supply them. Real per-class misses, false holds, unsafe-outline rates and liquid coverage are **unknown** with zero labeled opportunities.

### CPU measurements

Python 3.12.13, NumPy 2.2.6, headless OpenCV 4.12.0.88 on arm64. OpenCV reported 16 threads after a request for four. Actual concurrent usage was not measured. The monotonic clock covers read, decode, both target variants and shared model inference. Wall time also includes model and photo setup, index traversal and JSONL writes, excluding interpreter startup and later scoring.

| Window | Setup | First inference | Warm count | Median | p95 | Wall | Ticks/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 135 ms | 158 ms | 499 | 94.8 ms | 124.3 ms | 49.98 s | 10.00 |
| Return | 105 ms | 141 ms | 377 | 96.0 ms | 115.2 ms | 37.58 s | 10.08 |

These warm statistics drop the first actual inference in each window. The raw scorer drops the first tick, which was a hold on return. Its return median and p95 over 378 ticks were 96.0 and 115.3 ms.

## Simulated separately

Each simple drawing appeared at three lateral positions after a fresh dry match. We counted any positive box overlap for localization and any veto in the review region for conflict. The detector used the verified public weights. Geometry has no category prediction.

| Proxy | Cases | Model identity misses | Model box / conflict misses | Geometry box / conflict misses | Combined box / conflict misses | Unsafe outlines |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bag | 3 | 3 | 3 / 3 | 0 / 0 | 0 / 0 | 0 |
| Stool | 3 | 3 | 0 / 0 | 0 / 0 | 0 / 0 | 0 |
| Shoe | 3 | 3 | 3 / 3 | 0 / 0 | 0 / 0 | 0 |
| Person | 3 | 3 | 3 / 3 | 0 / 0 | 0 / 0 | 0 |
| Cable | 3 | 3 | 0 / 0 | 0 / 0 | 0 / 0 | 0 |

Bag identity allowed handbag, backpack or suitcase. Unsupported identities count as misses. Wrong-class boxes happened to intersect stool and cable drawings. All 15 conflicts preserved a pause while withholding the outline. One clear control yielded a pixel rectangle. All 16 granted zero motion. Simple high-contrast drawings exercise logic and cannot predict real object recall. Additional generated regressions cover wet appearance, occlusion, scattered flecks, ambiguity, blank floor, loss and failed handoffs. The successful state sequence is entirely synthetic.

## Still unverified

Independent recordings, labeled hazards, metric calibration, measured stopping delay, verified job containment and fresh on-site authorization are prerequisites for any future supervised trial. The interrupted recording leaves every later state unknown. All nine allowed source files retained their initial digests. Only aggregate findings leave the source machine.
