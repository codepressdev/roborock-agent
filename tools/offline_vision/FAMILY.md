# Family-held-out forest training

These commands use reviewed fictional scenes on a trusted local disk. They have no device or network input, and perform no sealed scoring. The classes describe visible loose clusters and dried-looking marks. Boxes are coarse labels. Neither appearance nor the prompt establishes material, moisture, floor compatibility or a safe action.

## Private input

Before generation, allocate disjoint sheets, floor families, subject families and prompt families to train, tune and test. Reserve previews for development. Include supported clean floors, loose and mark examples, mixtures, seams, cables, rugs, clutter, lookalikes and hazards in each allocation. Vary crumb size, stain contrast and overlap. Retain native sheets and exact prompts privately. Use one gutter-free RGB PNG per distinct view. Inspect grid alignment and reject cells with gutters, mismatched boundaries or ambiguous cropping. Inspect at full size and at 256 by 160 using OpenCV area resize. Audit at least 30 training originals including clean and mixed cases when available. Record shortfalls. Never label from requested content or predictions.

Keep `pack.json` beside the original PNGs. Here is one fictional row illustrating the format.

```json
{
  "version": 1,
  "originals": [
    {
      "id": "example",
      "sheet": "sheet-a",
      "split": "train",
      "floor": "oak-a",
      "subject": "cluster-a",
      "prompt_family": "kitchen-a",
      "prompt": "Low view of a fictional kitchen floor.",
      "sha256": "replace with lowercase SHA-256 of example.png",
      "kind": "mixed",
      "reviewed_full": true,
      "reviewed_model": true,
      "loose": [[75, 80, 94, 96]],
      "mark": [[120, 60, 204, 108]],
      "ignore_mark": [[140, 60, 145, 71]],
      "surface": "unknown",
      "hazard": false
    }
  ]
}
```

- Use unique ASCII letters, digits, underscores or hyphens for each id, up to 100 characters. Each file is `<id>.png`, 8-bit RGB, at least 96 pixels per side and at most 64 MiB. Use consistent dimensions within a sheet. The reader checks dimensions. Review flags attest to visual inspection, including alignment.
- Use `train`, `tune` or `test`. Set `preview` to true for previews. For edits supply `parents` listing every original source id, including donors. Do not chain edits. Edits can supply transformations and never enter untouched streams. All relatives must stay in one split. The reader rejects exact model-size duplicates and screens cross-split 32 by 20 thumbnails for RGB RMS differences of three levels or less. This heuristic can miss crops or substantially changed duplicates.
- Use `clean`, `loose`, `mark`, `mixed`, `hazard`, `unknown` or `reject`. Retain rejected files with a nonempty `reason`. Only rejects can omit the two review flags. Use lists of full-resolution integer boxes with exclusive right and bottom coordinates for `loose`, `mark`, `ignore_loose` and `ignore_mark`. Omitted lists are empty. Exclude doubtful edges and uncertain dryness with the appropriate ignore boxes. Unknown views without ignore boxes exclude both classes everywhere. A hazard can have independently reviewed positive boxes.
- Use `supported`, `unsupported` or the default `unknown` for surface evidence. Hazard defaults to false. Only supported, unambiguous clean controls without hazards receive `none`. All other views hold. Each populated split needs a supported clean control and usable nonhazardous donors for both classes. A mixed view can supply both. Tuning needs known positive and negative originals for each class.
- Targets are 175, 25 and 50 independent views respectively. Count sheets separately. A missing test allocation produces no diagnostics for that split. Retain limited batches, add new reviewed originals to a fresh pack and rebuild in fresh directories. Never regenerate a missing original from text and reuse its identity.

## Reproduction

Use the same reviewed commit, Python 3.12 and existing packages pinned in requirements.txt independently on each host. Work from tools/offline_vision with absolute physical paths outside Git. Use a private directory with mode 0700 for the vault and pack. Keep each printed digest separately. Trust only locally created runs. Keep interrupted runs incomplete and retry under fresh names.

```sh
umask 077
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest test_family
pack_pin=$(shasum -a 256 "$vault/pack/pack.json" | cut -d' ' -f1)
python generate_family.py "$vault/pack" "$vault/plan" --sha256 "$pack_pin"
# Set plan_pin from the printed plan SHA-256.
python train_family.py "$vault/plan" "$vault/fit" --sha256 "$plan_pin"
# Set run_pin from the printed run SHA-256.
python train_family.py --verify "$vault/fit" --sha256 "$run_pin"
```

The plan records source and package versions, original metadata, per-frame recipes, mask and pixel checksums, aggregate counts and two local training samples. Keep the pack at its original path. Inspect paired boundaries locally before fitting. The generator rejects invisible donors and extreme boundary discontinuities and retries with another donor. Discard implausible composites by rejecting the source in a fresh pack. Neither the checks nor rectangular masks guarantee visual realism.

The first 500 augmentations contain 10 complete tracks and 410 individual transforms. The 2,000 include 40 tracks and 1,640 individual transforms. Each track has five target views and four matched controls. The completely obscured frame is shared. Both fits include the same native training views. Each populated tune and test allocation has five separate diagnostic tracks. Tiny visible regions have fewer than 64 model pixels. Fewer than five loose or 22 mark pixels become uncertain. Outside support and occluders are excluded.

Both fits reuse Windows, truth centers, 64-tree forests and seeded hard-negative mining. The positive limit is 14,000 times augmentation count divided by 6,000, rounded to the nearest integer. The generator caches up to 64 resized inputs. The trainer keeps compact feature rows and scores unused negatives in batches of 1,024. Only native tune views set thresholds. Use tuning errors to prioritize future generation.

Compare both entries in private run.json across independent local reruns. Check retained native and augmented positive and negative counts, selection digests, thresholds, fixture digests, wall seconds and peak MiB. Sheet counts credit both sources for cross-sheet pairs. The verification command compares every proposal and both vote fractions on 13 fixed procedural fixtures. Share only aggregate findings. Keep packs, manifests, predictions, images and checkpoints private on each host.

## Reader interface

`train_family.load(run, run_pin, count)` accepts 500 or 2000 and returns a verified `debris_model.Model`. Check that the run's plan digest matches the intended plan before comparison.

`generate_family.stream(plan, plan_pin, split, group)` yields recipe and view pairs. Use `native` for untouched originals, `edit` for supplied derivatives, `augmented` for training and `diagnostic` for tune or test sequences. Keep diagnostics separate from single-image results. Track identity is the split and track number. Filter out twins for the five ordered phases. Views expose BGR pixels, loose and mark masks in `visible`, separate exclusions in `unknown`, and `labels()` with 1 visible, 0 absent and −1 uncertain.

No existing reader or frozen run changes. Remove these sibling tools to roll back.
