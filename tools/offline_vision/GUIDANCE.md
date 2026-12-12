# Offline review of the first pause and return

**Diagnostic only.** The prespecified matcher failed the development check. See the [scorecard](GUIDANCE_RESULTS.md) before interpreting flags. This opt-in replay has no installed entry point, live input, network access or commands. Every decision withholds motion authorization. The separate synthetic exercise in `simulate.py` remains the only evidence about hypothetical cleanup, verification and return.

## Run with generated inputs

Use the pinned [headless environment and public detector](README.md) and a local [full procedural fit](DEBRIS.md). Set `py` to the interpreter, `model` to the verified public detector, `run` to the training directory and `pin` to its independently retained manifest digest. Use canonical absolute paths without links. On a second machine provision only public assets and build the procedural fit there. Never transfer source-machine data or weights.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
work="$(mktemp -d "$TMPDIR/guidance.XXXXXXXX")"
work="$(cd "$work" && pwd -P)"
"$py" -B -m unittest -v
"$py" -B floor_benchmark.py --model "$model" --out "$work/conflict"
"$py" -B -c 'import sys,pathlib,test_target_compare as t,review_packet as a; p=pathlib.Path(sys.argv[1]); a.audit(t.generated(p,short=True),p/"audit")' "$work"
"$py" -B guidance_replay.py --inputs "$work/inputs.json" --audit "$work/audit" \
  --model "$run" --pin "$pin" --detector "$model" --out "$work/result"
```

The smoke test uses a full artificial index with deliberately frozen stretches and broken images in the skipped interval and boundary. Omit `,short=True` in a new directory to exercise both components on all 878 images. The generated history, sparse labels and images exercise accounting. Use `"$py" -B -m unittest -v test_guidance` for fast, controlled scores and timing failures. No sealed training evaluation runs here.

## Source operator only

Check retained manifests locally before and after. Preserve all originals, scores, instructions and the source snapshot read-only. Use fresh private output outside git, never an existing path. Keep code, settings, inputs, reference, windows, judgments and metrics fixed before return. Preserve each first result. A change starts a separate development version.

```sh
"$py" -B guidance_replay.py --inputs "$bindings" --audit-inputs "$original_bindings" \
  --audit "$audit" --model "$run" --pin "$pin" --detector "$model" --out "$fresh"
```

Use the [twelve roles](REVIEW.md) plus the approved `photo` entry from [the target comparison](TARGET.md). Supply the original twelve-role binding to verify an earlier sealed plan. Omit `--audit-inputs` when the extended binding also created the plan. Append `--prefix-labels "$prefix"` and/or `--return-labels "$return"` only for completed independent #22 review directories. Missing labels mean unknown. Never recreate a digest from unverified data.

The command checks both saved reports, all 979 selections, five substitutions, exclusions, versions, crop, clocks and bindings. Each window starts with a new decoder, detector, matcher, clock and empty streak. The prefix consumes 500 ticks. The 100 buffer ticks are skipped without decoding. Return consumes 379 ticks including a pre-window hold, leaving 378 evaluated. No saved predictions or judgments enter fresh inference. Only the original exclusions affect sampling. Both classifiers reload and reproduce the 13 training fixtures. A failed checkpoint, incompatible cutoffs, bad detector pin or changed evidence invalidates the run.

Use only a completed directory with an empty regular `COMPLETE` marker, no `INCOMPLETE` and intact checksums. Never resume an incomplete run. Only the media-free fields in `aggregate.json` may leave after local checks. All settings, paths, labels, scores for individual samples, model files, checksums, logs and diagnostics remain private. No screenshot or stream is needed.

## Reading the scorecard

- `windows.prefix` and `windows.return` contain `history`, `photo`, `ablated` (no photo) and the fixed `trained_both`. Only the last runs fresh. The saved methods share the original ledger and retain their original timing limitations. No earlier target comparison file is accepted as input.
- `proxy` uses the original nearest sparse tick for stable checks and the original 350 ms proximity rule for alerts. `exact` joins only the identical review version, window, number, tick, frame, receipt and dimensions. Only exact negatives count toward verified exposure. A null rate has no denominator.
- `pause` records whether there was any onset. The first two distinct consecutive matches on one track suggest one interruption even if floor evidence vetoes the outline. `localized` reports spatial agreement independently. A wrong location or verified negative is wrong. A localized decision with positive lead is right, otherwise late if lead is known. Missing evidence leaves timing unknown. History can only give tick lead. The private first-pause record ends at hold. The separate uninterrupted diagnostic trace counts later onsets and stable hits, with no claim about what would follow a stop.
- `startup_ms` covers loading the reference, checkpoint and both detector instances. `peak_mib` is process peak resident memory. Combined service time includes read, decode, hashing, trained matching, detector, floor checks and raw pair decision. Age includes the previous completion backlog. Throughput includes invalid samples and traversal, excluding setup, logging and scoring. Warm statistics skip the first inference. Repeats, frozen pixels, receipt gaps over 500 ms, decoding errors, pre-window images and age above 400 ms break persistence.
- `modes.raw` and `confusion` count independent threshold crossings including mixtures. Every private region retains both labels and scores. `candidates` counts conditional class decisions on supported pairs. The #23 confidence rule tests the matched box and image-wide peaks, including evidence elsewhere. This test grants no surface compatibility. Conflict, uncertainty, class change or loss clears the pair. Loss also requires a new track. The only raw rectangle is the complete current target inside the supported padded area.
- `clearance` reports supported samples and regions, overlapping vetoes, reviewed coverage, missed blocked regions before and after the small-object veto on identical bounds, and adjacent pairs. Unsupported floor alone gets no detection credit. Raw proposals on blocked, unsupported or wrongly identified evidence count before removal. Pair categories can overlap. The saved photo result held every sample, so its false holds equal all eligible independently clear, stable dry pairs.
- `filtered` applies the #24 policy after scoring both observations. Unknown compatibility or provenance, mixed or uncertain material, rugs, possible liquid, glare, occlusion and missing clearance hold. An outline needs explicit dry evidence, independent full floor coverage and negative conflict judgments for both padded area and corridor twice. Clean requires two supported negative observations without a target and has no outline. `reviewed` also requires agreement with independent material regions. Review can only withhold an existing candidate. No result survives a terminal marker.
- `gates` reports met, failed or unverified. A measured failure takes precedence. Target improvement requires two timely correct first pauses, at least two of three return checks, no prefix regression and no higher false-onset rate against either saved comparator on identical verified exposure in either window. At least 60 seconds total and some in each window are necessary. Clearance requires nonzero eligible clear pairs and blocked regions, at least one recovered pair, fewer false holds, no new misses, no wrong or unsupported proposals and zero authorizations.

Both approaches are development data. Future validation requires separately authorized unseen recordings held out in full, including approaches, negatives and distractors. Freeze everything before one pass and report by recording and approach. Never split adjacent frames. Nothing here establishes readiness for physical work.
