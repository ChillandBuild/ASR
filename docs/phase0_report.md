# Phase 0 report: pilot recovery and first cascade baseline

Date: 30 December 2026. Branch `research/tanglish-phase0`, started from `28778cf`. Plan: [research PRD](Tanglish_ASR_Research_PRD.md).

**Every score here uses machine-drafted references that no person has checked. This is development evidence only.**

## Findings

1. **The pilot reproduces exactly.** Word, substitution, deletion and insertion counts for v1b and Flex match the handover, including v1b's 977 insertions with the word cap and 1,022 without it.
2. **A two-stage system beats Flex.** Kili followed by our rule converter scores 41.1% WER against Flex's 53.9%. Our direct model still leads it by 11.0 points on these drafts.
3. **The two-stage route does not by itself formalise speech.** The suffix rule flags 124 spoken-to-written changes for Flex, 0 for Turbo v1b and 0 for Kili plus converter. The paper cannot present this error as a consequence of having two stages.
4. **Untuned Turbo cannot do the task.** It scores 100.5% in Roman and 94.9% against IndicVoices' Tamil transcripts.

## Scores on the 833 clips (19,125 reference words, 315 speakers)

| System | Route | WER | Tolerant WER (0.8) | CER | Sub / Del / Ins |
|---|---|---:|---:|---:|---:|
| Turbo v4 | direct Roman | 30.1% | 24.1% | 11.2% | 4,301 / 516 / 942 |
| Turbo v1b | direct Roman | 30.8% | 24.7% | 11.7% | 4,390 / 528 / 977 |
| **Kili + `rules-v1`** (new) | mixed script, converted | 41.1% | 33.2% | 14.8% | 6,175 / 749 / 930 |
| Bodhan Flex | direct Roman | 53.9% | 39.7% | 16.3% | 8,355 / 1,393 / 558 |
| IndicConformer + `rules-v1` | Tamil script, converted | 73.5% | | 26.2% | 12,043 / 1,578 / 430 |
| Untuned Turbo + `rules-v1` (new) | mostly Tamil script, converted | 93.1% | 90.6% | 55.9% | 11,143 / 6,268 / 391 |
| Untuned Turbo (new) | as written | 100.5% | 100.4% | 92.3% | 12,596 / 6,248 / 371 |

| Difference in WER | Points | 95% interval, speakers resampled |
|---|---:|---|
| v1b minus Flex | -23.1 | -24.3 to -21.8 |
| v4 minus v1b | -0.7 | -1.6 to +0.04 |
| v4 minus Kili + converter | -11.0 | -11.9 to -10.0 |
| Kili + converter minus Flex | -12.8 | -14.0 to -11.7 |
| v1b minus untuned | -69.7 | -71.2 to -68.1 |

The intervals cover which speakers were sampled. They do not cover reference mistakes or variation between training runs.

### How to read the Kili gap

- Many of its counted errors look like spelling conventions of our unreviewed converter: `ok` for `okay` (165), `naa` for `naan` (137), `ippa` for `ippo` (98), `kku` for `ukku` (66). Which of them match the audio is for listeners to say.
- Some are real converter failures: English words Kili wrote in Tamil letters, such as `kaal` for `call` (51).
- Our models trained on drafts in a similar style to the references; Kili did not. That favours our models.
- Kili trained on IndicVoices, the source of these clips. It may have heard some of them. Its score on the 105 clips from IndicVoices' validation split (40.7%) is close to its overall score, but that does not rule exposure out.

So the 11-point gap mixes recognition, conversion and spelling, and **is not evidence that direct generation is better**. The matched arms in PRD section 4 are still needed.

## Provenance

- v1b was scored on `merged_training/test.jsonl` (SHA-256 `65a0c3bc...`) and Flex on `finetune_data_v2/test.jsonl` (`eb1a9f89...`). Both originals are in the dataset archive under `Records/`. The archive's `Manifests/` copies have rewritten audio paths and different hashes.
- All versions hold the same 833 clip IDs in the same order, with identical text, durations and speakers. Only audio paths differ.
- Selected adapters: v1b `checkpoint-2716`, v4 `checkpoint-5824`. Merged models are stored locally and hashed. v1b's run folder is **not** on the currently active Modal workspace, so only the merged model could be confirmed.
- Text overlap: of 832 test clips long enough to check, one shares over 50% of its 4-word sequences with a training clip and none reach 80%. Validation and podcast test have none over 50%. Near-duplicate audio is still unchecked.

## Prepared for listeners

| Pack | Content | Status |
|---|---|---|
| Main audit | 300 clips, 30 practice clips, two listeners | Built 29-30 December, not sent |
| Suffix audit | All 124 flagged pairs and 124 controls, 198 clips, 70 of them also in the main audit | Built and checked for leaked names and IDs, not sent |

The suffix sheet shows two draft words either side of each target to help find it, so it is not free of draft text.

## Planning the final listener test

Simulated chance that the 95% lower limit clears 0.50, with 4 clips per speaker group and 2 judges. Ranges cover tie rates of 30-50% and within-group correlation of 0.05-0.15.

| True preference when not tied | 50 groups | 100 groups | 200 groups | 300 groups |
|---|---:|---:|---:|---:|
| 55 to 45 | 18-25% | 29-44% | 52-72% | 69-88% |
| 60 to 40 | 52-72% | 82-95% | 98-100% | 100% |
| 65 to 35 | 87-97% | 99-100% | 100% | 100% |

These inputs are assumptions, including 70% judge consistency. Replace them with pilot values. The simulation leaves out the practical-gain and meaning-error conditions, so real power is lower.

## Compute

| Job | Hardware | Time |
|---|---|---|
| Untuned Turbo, 833 clips in 4 shards | 4 x T4 | about 3 minutes each, 0.2 GPU-hours including start-up |
| Kili, 833 clips | T4, 5.1 GB peak | 129 s of transcription, real-time factor 0.018 at batch 16 |

Actual charges were not retrieved. No model was trained.

## Phase 0 exit check

| PRD requirement | Status |
|---|---|
| Versioned evidence inventory | Done: 27 files hashed |
| Discrepancy report | Done: no unexplained score difference |
| Signed-off data permissions for pilot use | **Open:** needs the project owner |
| Dated pilot protocol | **Open:** needs the owner and a language lead to approve it |
| Refreshed literature matrix | **Open** |

**Phase 0 is not closed** until the open rows are.

## Reproduce

Private outputs are in `private_outputs/faithful_asr/phase0/`; new predictions are `private_outputs/eval/turbo_untuned_test.json` and `kili_test.json`. The Modal commands currently need `MODAL_IMAGE_BUILDER_VERSION=2025.06`, because the pinned client does not support the workspace's newer default.

- `experiments/phase0_reconcile.py`: counts, split comparison, checksums
- `experiments/modal_kili.py`: Kili `9601f5f6`, NeMo 3.1.0, torch 2.11.0, greedy, no language model
- `experiments/modal_finetune.py::evaluate`: untuned Turbo `41f01f3f`, batch 4
- `experiments/phase0_paired.py`: paired intervals
- `experiments/make_suffix_audit.py`, `experiments/simulate_listener_power.py`
