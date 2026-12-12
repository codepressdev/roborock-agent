# Public real-image datasets

`realdata.py` is the only way public real images enter this tool. It fetches pinned registry archives, extracts them safely, applies honest labels, splits by scene and sequence, screens cross-split duplicates and writes a retained manifest. The registry lives in `realdata_sources.py`. Nothing here trains, scores or replays, and no output can authorize motion.

No image, archive, label, weight, embedding or per-example output is committed to this repository. HD10K is not mirrored or redistributed in any form.

## Source verdicts

Every requested source was tried anonymously on 2026-12-12, with no sign-in, agreement, payment or author contact.

| Source | URL | Access result on 2026-12-12 | License or terms | Labels | Viewpoint | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| HD10K (Gaussian Robotics) | [gaussianopensource/dl_active_cleaning](https://github.com/gaussianopensource/dl_active_cleaning), [download](https://drive.google.com/file/d/1HBkpmn9f-fprTxk8R75j7WS4eDw1mnlp/view?usp=sharing) | Anonymous Google Drive file `HD10K_IROS2022.zip`, 805,048,975 B. Drive shows only its virus-scan notice. | **No license** in the repository or on the project page. | Solid waste (flyers, tickets) as normalized YOLO boxes. Coffee and tea stains as RGB PNG masks. Train key-frames are labelled. Test sequences are labelled frame by frame. | Front RGB camera of a commercial mall cleaning robot | **Allowed by the person** for local private non-commercial research only, with no redistribution. It is refused unless `--allow-unlicensed hd10k` is passed. |
| FLOBOT dirt subset (Lincoln / TU Wien) | <https://lcas.github.io/FLOBOT/> | The TU Wien share for the dirt subset returns 404. Only the lidar and depth people-detection data is live. | CC BY-NC-SA 4.0, no registration | One binary dirt mask that mixes milk, juice and cola spills with cookie crumbs. The authors call it validation-only. | Floor-facing Xtion at 0.72 m | **Unavailable**, and unsuitable |
| Vision-based dirt distribution mapping (Sci Rep 2023) | [s41598-023-38538-3](https://www.nature.com/articles/s41598-023-38538-3) | "available from the corresponding author on reasonable request". No code or weights. | The article is CC BY 4.0. The data is not licensed. | Solid, liquid and stain classes for YOLOv5 (Ultralytics, AGPL upstream) | Mixed: Canedo synthetic, ACIN and the authors' own photos | **Author request only**, not contacted |
| Selective floor cleaning (Sci Rep 2022) | [s41598-022-19249-7](https://www.nature.com/articles/s41598-022-19249-7) | Author request only. No public data, code or weights. | The article is CC BY 4.0. Some images are Bing-sourced. | SSD-MobileNetV2 detections | Ceiling CCTV at about 7 ft and 45° (wrong viewpoint) | **Author request only** |
| TACO | [Zenodo 3587843](https://zenodo.org/records/3587843) | Anonymous `TACO.zip`, 2,719,810,615 B, md5 `e9149407d883e21a8d224feef8210920` | The record is CC BY 4.0. Per-image license fields: 715 none, 466 ODbL (OpenLitterMap), 319 "CC". | 1,500 photos with COCO boxes and polygon masks of litter | Handheld, mostly outdoor | **Usable** as a domain-shifted litter supplement. Explicitly licensed images only by default. |
| ACIN, IPA AutoPnP, Canedo re-annotation | Original links not recorded: they are dead | The original links return 404 or don't respond. The re-annotation returns 403 anonymously. | None stated | Floor dirt | Floor-robot views | **Unavailable** |
| Roboflow Universe, Kaggle | <https://universe.roboflow.com/>, <https://www.kaggle.com/> | Downloads need an account or API key | Varies per project | n/a | n/a | **Excluded**: no sign-in |

### Unresolved permissions

- **HD10K has no stated license.** The person decided to use it locally for private non-commercial research only (recorded decision U-hd10k-private-use). Never commit, mirror or share its images, labels or weights trained on it. Linking to the official repository and download page with the citation is the only form it takes here. The fetch and build steps still require `--allow-unlicensed hd10k` each time.
- **715 TACO images carry no per-image license.** They are excluded unless the operator passes `--taco-all`. The manifest records kept and dropped counts by license name either way.
- **FLOBOT** is licensed but unavailable. The two Scientific Reports datasets would need an author request, which was not made. The Canedo re-annotation is refused anonymously and states no license. Roboflow and Kaggle need sign-in. None of these is used.

### Citations

HD10K: Yike Yun, Linjie Hou, Zijian Feng, Wei Jin, Yang Liu, Heng Wang, Ruonan He, Weitao Guo, Bo Han, Baoxing Qin and Jiaxin Li. *A Deep-Learning-based System for Indoor Active Cleaning.* IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2022. [Project page](https://gaussianopensource.github.io/projects/active_cleaning/), [repository](https://github.com/gaussianopensource/dl_active_cleaning).

TACO: Pedro F. Proença and Pedro Simões. *TACO: Trash Annotations in Context for Litter Detection.* arXiv:2003.06975, 2020. [Zenodo 3587843](https://zenodo.org/records/3587843), CC BY 4.0.

## Label honesty rules

- **`litter`** covers HD10K solid waste and every TACO item. The original label is kept in `source_class`.
- **`liquid_stain`** covers HD10K liquid masks only. Each 8-connected [255,0,0] component becomes one box with `mask_derived: true`. Downstream it is **always a hold**. It is never a dried mark and never clean.
- **No real-data `crumb` or `mark` class exists.** `loose` and `mark` appear only in rows mapped from the fictional pack.
- **`present`** records, for each class, whether at least one object is labelled (`true`), the class is known to be absent (`false`) or it was not annotated (`"unknown"`). Only `false` is a negative for that class.
  - HD10K train solid and liquid key-frames are separate image sets. A solid key-frame was never annotated for liquid, and a liquid key-frame was never annotated for solid waste.
  - A train key-frame with no labels is `"unknown"` for both classes. It is never a clean negative.
  - HD10K test sequences are labelled frame by frame. An empty box file and an all-black mask mean both classes are absent, so the frame is clean. A missing label file also counts as absent, and the count is recorded in `notes`.
  - TACO's `liquid_stain` is always `"unknown"`. An image with annotations has `litter: true`. An image without annotations has `litter: "unknown"`, because a litter photo is not an exhaustive floor survey.
- **`clean`** is `true` only when every class is `false`, `false` when any class is `true`, and otherwise `"unknown"`.
- **Bad labels stop the build** rather than being guessed. This covers malformed or out-of-range YOLO lines, mask colours other than [0,0,0] and [255,0,0], masks whose size differs from the image, label names that match no image, and filenames outside the `<recording>_<chunk>-<ns>_keyframe` pattern. A box that overshoots the image slightly is clipped. A box that is empty after clipping is refused.

## Splits and the duplicate screen

- **HD10K.**
  - The group is the recording, which is the timestamp before `_<chunk>` in the filename. The upstream train recordings are split into train and tune by whole recording **date**, so adjacent chunks and same-day sessions never straddle the split.
  - The default is a seeded 20% of dates (`--seed 0`, `--tune-fraction 0.2`). The chosen dates are recorded under `splits`.
  - The upstream test recordings stay test. A recording that appears in both upstream train and test fails the build.
  - Test sequences are `recording_chunk` bags ordered by the 19-digit capture time in the filename. `time_s` is measured from the first frame of the bag, at about 2 Hz.
  - The test recordings (2022-1-17 and 2022-2-17) are one day from a train liquid date (2022-1-18), so the same venue is possible. The thumbnail screen is the guard.
- **TACO.** The group is the batch folder. Seeded whole batches go to test (`--test-fraction 0.2`) and tune (`--tune-fraction 0.2`), and the rest go to train.
- **Pack.** Rows keep their reviewed train, tune and test split. The group is the sheet.
- **Screen.** Every cross-split pair of 32×20 RGB `INTER_AREA` thumbnails is compared with the `family_pack` rule: an RMS difference of 3 levels or less is a hit.
  - Any hit fails the build. The run is left INCOMPLETE with `screen.json` naming up to 100 pairs.
  - Like the pack rule, this can miss crops and substantially changed duplicates.
  - The thumbnail is resized directly from the native image, not from the pack's 256×160 intermediate.
- No group or sequence id appears in two splits. Both the build and `realdata.load` check this.

## Commands

Use Python 3.11+ with the pinned `requirements.txt`, as in [README](README.md). Run from this directory, with absolute output paths under a private parent outside any git tree. Each output is a fresh 0700 directory with an INCOMPLETE marker that becomes COMPLETE only on success. Existing paths are never reused. Keep failed runs, and retry under new names.

```sh
umask 077
python realdata.py sources
python realdata.py fetch --source taco --out "$vault/taco-fetch"
python realdata.py fetch --source hd10k --allow-unlicensed hd10k --out "$vault/hd10k-fetch"
# Retain each printed SHA-256 separately.
python realdata.py build --source taco --archive "$vault/taco-fetch/TACO.zip" \
  --sha256 "$taco_pin" --out "$vault/taco-real1"
python realdata.py build --source hd10k --allow-unlicensed hd10k \
  --archive "$vault/hd10k-fetch/HD10K_IROS2022.zip" \
  --sha256 6895532d7893006f7abf8698a0d3c41a803a761cf4e4cb46210849399a1384aa \
  --out "$vault/hd10k-real1"
python realdata.py pack --pack "$vault/pack" --sha256 "$pack_pin" --out "$vault/pack-real1"
# Retain each printed manifest SHA-256 separately.
python -m unittest test_realdata
```

- **`fetch`** contacts only the registry URL, and follows redirects only to hosts listed for that source.
  - For HD10K it follows Google Drive's virus-scan confirmation form for a large public file. That form is not a sign-in and not an agreement. Only the form's `id`, `export`, `confirm`, `uuid` and `at` fields are sent, and the `id` must equal the registry's Drive id.
  - It streams to `<filename>` with mode 0600 and refuses anything beyond the registry byte size. It then checks the exact size, the published md5 (TACO) and the registry SHA-256 (HD10K, recorded on 2026-12-12), prints the SHA-256 and writes `fetch.json`.
- **`build`** verifies the archive against `--sha256` and, for HD10K, also against the registry pin. Only then does it open the zip.
  - Every member is checked before anything is written. Absolute paths, drive letters, backslashes, `..` components, symlinks, special files, encrypted members and case- or Unicode-folded duplicates are refused.
  - It refuses more than 200,000 members, a member over 256 MiB, or more than 16 GiB in total.
  - It extracts only `.jpg`, `.jpeg`, `.png`, `.txt` and `.json` files, with `O_EXCL | O_NOFOLLOW`, into `data/`. Each member's byte count is checked against its header.
  - macOS `._*` and `__MACOSX` entries, hidden files and other extensions are skipped and counted under `archive.skipped`. Nothing in an archive is executed or imported.
  - The HD10K parser accepts the layout at the archive root or under one top folder. An unexpected folder is reported by name.
- **`pack`** reads the fictional pack through `family_pack.inspect_pack`, so its review checks and duplicate screen apply. It writes a manifest that points at the pack's files without copying them. Edits are skipped and counted.

## Manifest schema (`real-1`)

`manifest.json` is sorted-key JSON beside `data/`, or alone for a pack.

| Key | Meaning |
| --- | --- |
| `version` | `"real-1"` |
| `source` | `"hd10k"`, `"taco"` or `"pack"` |
| `license`, `terms`, `citation`, `homepage` | Copied from the registry |
| `root` | Image root: `"data"` relative to the manifest, or the pack's absolute path |
| `classes` | `["litter", "liquid_stain"]`, or `["loose", "mark"]` for a pack |
| `archive` | `sha256`, `bytes`, `extracted` count and `skipped` counts by reason or extension. Packs have `pack.sha256` instead. |
| `options` | `seed`, `tune_fraction`, `test_fraction`, `taco_all`, `allow_unlicensed` |
| `splits` | The recorded assignment: dates for HD10K, batches for TACO |
| `screen` | Rule, `pairs_checked`, `hit_count` (always 0 in a complete manifest) |
| `notes` | Counts such as `orphan_labels`, `test_frames_missing_a_label_file`, `size_mismatch` and TACO `licenses.kept` / `licenses.dropped` by license name |
| `counts` | For each split: images, groups, sequences, `clean` and `present` tallies, and object counts with 640-scale bins per class |
| `environment` | OpenCV, NumPy and Python versions, and SHA-256 of each source file |
| `rows` | One entry per image, below |

Each row has exactly these keys.

| Key | Meaning |
| --- | --- |
| `id` | `"<source>:<path>"`, unique |
| `source` | As above |
| `group` | Scene or batch id (`hd10k:<recording>`, `taco:<batch>`, `pack:<sheet>`). It never spans two splits. |
| `sequence` | `hd10k:<recording>_<chunk>` on fully labelled HD10K test frames, otherwise `null`. It never spans two splits. |
| `frame` | 0-based order by capture time within the sequence, otherwise `null` |
| `time_s` | Seconds since the sequence's first frame, from the filename's nanosecond capture time, otherwise `null` |
| `split` | `"train"`, `"tune"` or `"test"` |
| `path` | POSIX path relative to `root` |
| `sha256`, `bytes` | Of the image file |
| `width`, `height` | Native pixels after `orientation` |
| `orientation` | `"stored"` ignores EXIF (HD10K, pack). `"exif"` applies it, matching TACO's annotations. |
| `license` | `"none stated"` (HD10K), the TACO per-image license name, or `"private fictional pack"` |
| `objects` | List of `{class, box, area, bin, mask_derived, source_class}` |
| `ignore` | List of `{class, box}`. Uncertain pack regions only; empty for real data. |
| `present` | `{class: true, false or "unknown"}` for every class in `classes` |
| `clean` | `true`, `false` or `"unknown"`, derived from `present` |

The object fields:

- `box` is `[left, top, right, bottom]` in native float pixels, with right and bottom exclusive.
- `area` is `{"native", "416", "640"}`, the box area in px² at native size and after letterboxing to each model input. The scale factor is `S / max(width, height)`.
- `bin` is `{"416", "640"}`, each one of `"<64"`, `"64-255"` or `">=256"`.
- `mask_derived` is true for HD10K liquid components and for TACO boxes taken from polygons.

## Reader interface

- `realdata.load(manifest_dir, pin)` requires a COMPLETE run outside git and a manifest whose SHA-256 equals `pin`. It then validates every row against the schema and the split rules, and returns an iterator of row dicts. Each dict adds `file`, the absolute image path.
- `realdata.image(row)` reads that file, checks its SHA-256 and byte size, decodes it with the row's orientation, checks the decoded size and returns BGR `uint8` pixels.

## Privacy rules

- Code is generic and tests are synthetic only. `test_realdata.py` builds HD10K-shaped and COCO-shaped zips in a temporary directory and never downloads anything.
- Never download a public dataset into the repository or a worktree, and never commit images, archives, labels, weights, embeddings or per-example outputs. Only the Orchestrator runs this code on real data, on each machine separately.
- No network is used at runtime except the explicit `fetch` step, which goes to registry URLs only.
- Nothing here changes the robot, camera, app, helper, viewer or installed CLI, and nothing authorizes motion.

Roll back by removing `realdata.py`, `realdata_sources.py`, `test_realdata.py` and this file. Nothing existing imports them.
