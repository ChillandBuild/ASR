# Turbo v4 results: Whisper large-v3-turbo trained on 37.5 hours

Report date: 2026-12-30. Run name: `turbo_soup_v4`. Earlier models are in
[whisper_finetune_results.md](whisper_finetune_results.md).

## 1. Summary

- `turbo_soup_v4` scores **30.1% WER and 11.2% CER** on the 833 test clips. It has the lowest test WER of our fine-tuned models.
- The previous model, `turbo_soup_v1b`, scores 30.8% under the same scoring. The training data grew from 16.4 to 37.5
  hours, but the 0.7-point gain **is not clearly established**: its 95% interval includes zero.
- On 404 clips from held-out podcast episodes it scores 26.3% WER. The older model was not scored on these clips.
- On 600 of its own training clips it scores 4.7% WER, so it fits its training audio far better than unseen audio.
- **All references are machine drafts that no person has checked.** These scores measure agreement with those drafts,
  not confirmed accuracy against the audio.

## 2. Data

| Training part | Clips | Hours |
|---|---:|---:|
| IndicVoices | 5,078 | 12.56 |
| Season 2 podcast | 1,140 | 3.86 |
| New podcast collection (added for v4) | 5,423 | 21.11 |
| **Total** | **11,641** | **37.53** |

| Held-out set | Clips | Hours | Shares a speaker label with training |
|---|---:|---:|---|
| Validation | 853 | 2.16 | No |
| Test | 833 | 1.98 | No |
| Podcast test (3 held-out episodes) | 404 | 1.55 | **Yes, all clips** |

- Validation and test are the same clips used for the earlier models. The test set has no podcast clips.
- No held-out clip shares a clip ID, audio hash, recording ID or exact text (5 or more words) with training.
  Near-duplicate audio was not checked.
- The podcast test uses new episodes but a speaker label that is also in training, so it is **not** an unseen-speaker test.
- 62 unclear clips were left out of the podcast test, which may make it easier than the full episodes.

## 3. Training setup

| Setting | Value |
|---|---|
| Base model | `openai/whisper-large-v3-turbo`, started fresh rather than from v1b |
| Method | LoRA through Soup (r 32, alpha 64, dropout 0.05, on q/k/v/out projections and fc1/fc2) + SpecAugment |
| Batch size x accumulation | 4 x 4 (16 effective) |
| Learning rate, schedule | 3e-4, cosine, 10% warmup |
| Epochs, steps | 8, 5,824 |
| Seed | 42 (one run only) |
| Time | About 3.5 hours including setup, estimated from file timestamps |

These settings match v1b. The main planned change is the training data.

## 4. Validation by epoch

| Epoch | Checkpoint | Logged train loss (mean) | Val WER | Val CER |
|---:|---:|---:|---:|---:|
| 1 | 727 | 3.833 | 37.9% | 15.7% |
| 2 | 1454 | 2.312 | 34.4% | 13.5% |
| 3 | 2181 | 1.824 | 30.5% | 11.8% |
| 4 | 2908 | 1.452 | 30.1% | 11.5% |
| 5 | 3635 | 1.109 | 27.3% | 10.5% |
| 6 | 4362 | 0.811 | 27.1% | 10.3% |
| 7 | 5089 | 0.589 | 26.9% | 10.2% |
| 8 | 5816 | 0.480 | 26.8% | 10.1% |
| **Final (selected)** | **5824** | - | **26.8%** | **10.1%** |

- The final checkpoint was selected because it had the lowest validation WER. The last three checkpoints are within
  0.03 points of each other, so validation WER had levelled off.
- v1b's best validation WER was 27.0%, so v4 improves on it by only 0.2 points.
- Soup's logged loss was about 4 times the true per-token loss in the v1b check. Use this column for its trend only.
  Validation loss was not measured for v4.

## 5. Test results

### 5.1 Comparison on the 833 test clips (19,125 reference words)

| Model | Training hours | WER | CER | Substitutions | Deletions | Insertions |
|---|---:|---:|---:|---:|---:|---:|
| **Turbo v4** | 37.5 | **30.1%** | **11.2%** | 4,301 | 516 | 942 |
| Turbo v1b | 16.4 | 30.8% | 11.7% | 4,390 | 528 | 977 |
| Bodhan Flex (Romanised) | not ours | 53.9% | 16.3% | 8,355 | 1,393 | 558 |

All three were scored the same way: lower case, punctuation removed, and the same limit on words per clip. The earlier
report gives v1b as 31.1% because it was scored without that word limit, which cuts one looping output.

| Difference in WER | Points | 95% interval (315 speakers resampled) |
|---|---:|---|
| v4 minus v1b | -0.7 | -1.5 to +0.04 |
| v1b minus Flex | -23.1 | -24.3 to -21.8 |

The intervals cover which speakers were sampled. They do not cover reference mistakes or differences between training runs.

### 5.2 v4 on every scored set

| Clips | WER | CER |
|---|---:|---:|
| 600 training clips (seen) | 4.7% | 2.0% |
| Validation (853) | 26.8% | 10.1% |
| Test (833) | 30.1% | 11.2% |
| Podcast test (404) | 26.3% | 10.1% |

Every test and podcast-test output was fully in Roman script, and none hit the output length limit.

Without the clean-up step (raw case and punctuation), WER is 51.8% on test and 38.0% on the podcast test.

## 6. What the results suggest

- **More data of this kind gave little gain on this test set.** The added hours are all podcast speech and the test set
  has none, so a benefit on podcasts would not show here. v1b would need scoring on the podcast test to find out.
- **Spelling explains part of the error.** The test references and the training text spell some words differently.
  For example, the test drafts write `soldren` where most of the training text writes `solren`. Strict WER counts each as an error.
- **The gap between seen (4.7%) and unseen (30.1%) clips is large.** It mixes memorised training audio with the spelling
  mismatch, and these scores cannot separate the two.

## 7. Limits

- No person has checked the references against the audio.
- There is one training run with one seed, so variation between runs is unknown.
- Validation chose the checkpoint, so validation WER is slightly optimistic. Test scores were not used for that choice.
- The untuned Turbo model has not been scored on the test set.
- These results do not show which model is more faithful to what was said.

## 8. Next steps

1. Have two listeners transcribe the prepared 300-clip sample, after getting permission to share the recordings.
2. Report a spelling-aware score beside strict WER.
3. Score v1b on the podcast test to measure what the added podcast data gained.

## 9. Files and reproduction

The model, predictions and transcripts are private and are not in git.

| Item | Location |
|---|---|
| Model on Modal | volume `tanglish-asr`, `runs/turbo_soup_v4/best_model` |
| Local model | `private_outputs/runs/turbo_soup_v4/best_model` |
| Test and podcast predictions | `private_outputs/faithful_asr/pilot_v1/runs/turbo_soup_v4_*.json` |
| Validation scores | volume `tanglish-asr`, `eval/turbo_soup_v4_select.json` |

```powershell
$env:PYTHONUTF8 = "1"; $env:PYTHONIOENCODING = "utf-8"; $env:PYTHONPATH = "src"
# Download the model
.venv\Scripts\python.exe -m modal volume get tanglish-asr runs/turbo_soup_v4/best_model private_outputs/runs/turbo_soup_v4/
# Score it on the test split (runs on a Modal GPU)
.venv\Scripts\python.exe -m modal run experiments/modal_finetune.py::evaluate --model private_outputs/runs/turbo_soup_v4/best_model --name turbo_soup_v4_test_rerun --split private_outputs/finetune_data_v4/test.jsonl --batch-size 4
```

Fingerprints (SHA-256): test split `cd0473d76abb...`, podcast test split `89dd1fa4cbab...`, training split `9d31a02518f3...`.
