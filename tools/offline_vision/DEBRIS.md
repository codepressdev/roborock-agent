# Offline loose debris and dried marks

This experiment uses only procedural drawings and two independent CPU classifiers. It makes no claim about real floors, material dryness, identity, clearance or motion. See [the synthetic results](DEBRIS_RESULTS.md) for the pilot, frozen thresholds, failures and comparison with the fixed-window matcher.

## Reproduce locally

Work from this directory at the same commit, with the two pinned packages in `requirements.txt` already available to Python 3.12. Use a trusted local disk outside git, worktrees and scratch. Each command that writes a run requires a fresh directory name. Keep failed runs and the first results. A marker named `INCOMPLETE` invalidates a run. There are no downloads or private inputs.

```sh
umask 077
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
vault="$HOME/.local/share/roborock-offline-training"
mkdir -p "$vault"
python -m unittest -v
python train_debris.py "$vault/pilot" --pilot
python train_debris.py "$vault/frozen" --extra-motion over beside blocked_mark faint
```

Copy the **full** training command's printed manifest SHA-256 into `pin`. Keep this value separately from the run. The value includes timings and will differ across runs. Only load runs you trained and pinned yourself. A hash supplied alongside an untrusted file cannot establish its origin.

```sh
python train_debris.py "$vault/frozen" --verify "$pin"
```

The fresh process verifies the weight bytes before OpenCV reads them in memory. It checks the schema, package versions, scorer source, split and frame digests, then compares every box and both vote fractions on 13 generated training fixtures. The durable run includes the generator, trainer, scorer, settings, split, sample counts, versions and timings. For independent reproduction, rerun the full fit in a fresh directory from the locked code, verify its own pin and compare `fixture_digest` and thresholds in the two local `run.json` files. Do this on the source host for later comparisons. Keep all checkpoints local. Do not transfer media, private inputs or any derived files.

**Only for the first sealed evaluation of an unseen family set**, after freezing all choices, run

```sh
python evaluate_debris.py "$vault/frozen" "$pin"
```

This command verifies the training source and split and writes `aggregate.json` in an exclusive sibling directory keyed by test families. It retains the evaluation source and complete score curves. A second fit in the same vault cannot reopen those families. The published test families are now exposed. For future changes use new unseen procedural families and a new frozen manifest. Use fixture agreement alone for source reproduction.

## Scorer interface for #18

```python
from debris_model import load, suggest

model = load(run, pin)
rows = model.score(bgr)
loose_threshold, mark_threshold = model.thresholds
peaks = [max((row[i] for row in rows), default=-1) for i in (1, 2)]
mode, reason = suggest(peaks, model.thresholds, surface=surface, veto=veto)
```

- Pass an in-memory uint8 BGR frame of at least 48 pixels per side and at most 2,073,600 pixels. Each returned row has `box`, `loose` and `mark`. Each score is the fraction of 64 trees voting positive, without probability calibration. Rank each class separately. An empty result has no positive evidence.
- Optional `model.score(bgr, boxes)` scores up to 64 supplied centers in order. Each integer box is left, top, right, bottom with exclusive right and bottom. The window sizes around the integer center are fixed by the feature schema. Use a separate reference check for identity. Score each fresh observation separately.
- Suggestions are offline comparisons only. Supply independently verified mop-compatible supported hard floor as `"hard"`. Missing compatibility defaults to unknown. Supply a nonempty veto reason for any hazard, occlusion, glare, possible liquid, ambiguous material, missing support or other independent veto. Any veto or other surface holds. The generated benchmark supplies this evidence separately. The forests never receive it.
- On supported floor, two positive classes hold. Require at least 56 votes and the tuned threshold for a single candidate and fewer than three votes for the other class. Both below three votes gives no action. Intermediate scores or missing proposals hold. Outputs are `vacuum`, `mop`, `none` and `hold`. These cannot replace identity, freshness, independent clearance or footprint checks. No controller consumes the output.

## Split and fitting

The manifest assigns each parent a seed, floor texture, object geometry and pose family before rendering. Each of 25 strata occurs 240 times in training and 40 times each in tuning and testing. The pilot takes the first 1,000 training parents and two consecutive disjoint blocks of 250 tuning parents. Running `--pilot` today uses the final proposal code on that allocation. The historical pilot used the earlier proposals described in the results.

A parent has independent random streams for background, placement, appearance and camera. The renderer projects masks with nearest-neighbor sampling, removes obstruction and ambiguity, then removes overlying crumbs from the mark. Fewer than five remaining loose pixels or 22 mark pixels are uncertain. The colored regions describe visible instances, not filled rectangles. Positive evidence survives a separate hazard mask. The two scene labels can differ in certainty.

Training streams one rendering at a time. Clean pairs and motion transforms inherit the parent. SHA-256 checks reject identical frames across splits. Up to 38 proposals combine compact specks, broad contrast, texture, gradients and local color changes. Truth-centered windows augment training only. The binary task at each center is membership in the visible class mask. Uncertain centers and windows without verified evidence for the class are excluded. Each fit samples up to 14,000 positives with seeded random negatives and mines additional high-scoring negatives from unused training negatives only.

OpenCV uses one thread and no OpenCL. Each forest uses depth at most 15 and at least four samples per split. Tuning sweeps vote cutoffs 1 through 64 independently, preferring precision at least 94% and recall at least 82%, then highest F1, precision and cutoff in order. If no cutoff meets both, the same ranking applies across the full sweep. No test statistic enters this choice.
