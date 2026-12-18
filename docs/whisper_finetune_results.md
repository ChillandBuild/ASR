# Whisper fine-tuning results (Tanglish ASR)

Results of fine-tuning Whisper tiny, base and small on the IndicVoices Tanglish data (Modal T4 GPU), and of
Whisper large-v3-turbo with Soup (LoRA) on a larger training set that adds Tanglish podcast clips (Modal A100 GPU).
Last updated 2026-12-18. All numbers come from the run configs, per-epoch metrics and test files saved on the
Modal volume `tanglish-asr` (`runs/<run>/` and `eval/<name>.json`).

## 1. Data (tiny, base and small; turbo adds training data, see 1.1)

| Split | Clips | Hours | Speakers | Notes |
|---|---|---|---|---|
| Train | 4,343 | 10.90 | 1,183 | Folders `pilot_audio`, `train`, `train_batch_01_audio` |
| Validation | 853 | 2.16 | 277 | Used to choose the best epoch |
| Test | 833 | n/a | none shared with train | Test batches 001-007, never trained on |

- Transcripts are **machine drafts**, not human-checked, so absolute scores are approximate. The ranking of models is more reliable than any single number.
- **Leakage check (2026-12-10):** no clip ID, audio path, speaker, recording session, transcript text or byte-identical audio file in the test set appears in train or validation. The volume copies of the splits are byte-identical to the local ones, and every run recorded the same training-file fingerprint (`fb1e53d5...`). The scored file's `split_sha256` matches `test.jsonl`.
- Limit of that check: text is compared for exact match only, so near-duplicate sentences in the source data are not ruled out.

### 1.1 Turbo training data

Turbo trained on a larger set, `private_outputs/merged_training/train.jsonl`. Validation and test are the same 853 and
833 clips as above: same clip ids, order, reference text, durations and speakers. Only the audio paths differ, so the
test file's `split_sha256` is not the same as in the earlier runs.

| Part of the training set | Clips | Hours |
|---|---|---|
| The original Indic Voices training clips | 4,343 | 10.90 |
| Indic Voices clips cut mid-sentence (`cut_start`, `cut_end`), dropped before | 735 | 1.66 |
| Season 2 podcast clips (16 episodes, one shared speaker id `podcast_season2`, Gemini drafts) | 1,140 | 3.86 |
| **Total** (1,240 speakers) | **6,218** | **16.42** |

- 302 clips were kept out; each one and its reason is listed in `merged_training/error/issues.md`: 166 marked `unclear`
  (160 Indic Voices, 6 Season 2), 90 Indic Voices clips whose wav is not on disk, 22 cut clips whose transcript has a
  `[bracket]` marker, and 24 Season 2 clips with two conflicting drafts.
- **Leakage check (2026-12-18, turbo training set):** no clip ID, speaker, recording, exact transcript text or
  byte-identical audio file (SHA-256) of the validation or test set appears in train. Same limit as before: text is
  compared for exact match only.
- The test set has no podcast clips, so it measures Indic Voices speech only.

## 2. Training setup

| | Tiny | Base | Small (run 1) | Small (run 2) |
|---|---|---|---|---|
| Run name | `tiny_v2_e20` | `base_v2_e20` | `small_v2_e4` | `small_v2_specaug` |
| Base model | whisper-tiny (~39M params) | whisper-base (~74M) | whisper-small (~244M) | whisper-small |
| Method | Full fine-tune | Full fine-tune | Full fine-tune | Full fine-tune + SpecAugment |
| Batch size x accumulation | 16 x 1 | 16 x 1 | 4 x 4 (16 effective) | 4 x 4 (16 effective) |
| Learning rate | 3.75e-5 | 2.5e-5 | 1e-5 | 1e-5 |
| Epochs planned / run | 20 / 13 | 20 / 12 | 4 / 4 | 8 / 8 |
| Early-stop patience | 4 | 4 | 3 | 3 |
| Weight decay, warmup | 0.01, 10% | 0.01, 10% | 0.01, 10% | 0.01, 10% |
| Dropout | n/a | n/a | n/a | 0.0 |
| GPU | T4 | T4 | T4 | T4 |
| Train time | 0.73 h | 1.24 h | 1.02 h | 2.17 h |
| Seed | 42 | 42 | 42 | 42 |

Tiny and base stopped early because validation WER stopped improving.
Dropout 0.1 was found to hurt Whisper (it was pretrained without it), so run 2 uses SpecAugment only.

### Turbo + Soup

| | Turbo + Soup |
|---|---|
| Run name | `turbo_soup_v1b` |
| Base model | `openai/whisper-large-v3-turbo` (809M params) |
| Method | LoRA through Soup 0.78.1 (r 32, alpha 64, dropout 0.05, on q/k/v/out projections and fc1/fc2) + SpecAugment |
| Batch size x accumulation | 4 x 4 (16 effective) |
| Learning rate, schedule | 3e-4, cosine, 10% warmup |
| Epochs planned / run | 8 / 8 (no early stop; one adapter saved per epoch) |
| GPU | A100-40GB (peak memory 16.5 GB) |
| Train time | 1.60 h (5,776 s) |
| Seed | 42 |

The best epoch is chosen afterwards by scoring every adapter on the validation clips (`select`), not during training.
The first attempt, `turbo_soup_v1`, stopped after epoch 1 (its last checkpoint is step 388; the cause was not confirmed
because its log could not be recovered). It was restarted from scratch as `turbo_soup_v1b`, started with `launch` on a
deployed app so the run does not depend on the local process. Only `v1b` is reported.

## 3. Training results (validation set)

| | Tiny | Base | Small (run 1) | Small (run 2) |
|---|---|---|---|---|
| Best epoch (by val WER) | 9 | 8 | 4 | 6 |
| Best validation WER | 0.496 | 0.427 | 0.366 | **0.339** |
| Best validation CER | 0.254 | 0.198 | 0.159 | **0.141** |
| Final train loss | 0.008 | 0.007 | 0.236 | 0.174 |
| Val loss: lowest, then final | 0.831, then 1.107 | 0.726, then 0.983 | 0.622, then 0.630 | 0.572, then 0.579 |
| Overfitting | Heavy | Heavy | Mild | Mild |

Tiny and base memorised the training set (train loss near zero while validation loss rose).
Small overfit much less, and SpecAugment slowed it further.

### Per-epoch validation WER

| Epoch | Tiny | Base | Small (run 1) | Small (run 2) |
|---|---|---|---|---|
| 1 | 0.894 | 0.671 | 0.421 | 0.439 |
| 2 | 0.716 | 0.508 | 0.377 | 0.365 |
| 3 | 0.532 | 0.493 | 0.372 | 0.347 |
| 4 | 0.565 | 0.444 | 0.366 | 0.353 |
| 5 | 0.533 | 0.453 | | 0.341 |
| 6 | 0.523 | 0.448 | | 0.339 |
| 7 | 0.514 | 0.461 | | 0.345 |
| 8 | 0.504 | 0.427 | | 0.342 |
| 9 | 0.496 | 0.444 | | |
| 10 | 0.519 | 0.473 | | |
| 11 | 0.510 | 0.450 | | |
| 12 | 0.496 | 0.459 | | |
| 13 | 0.510 | | | |

### Turbo + Soup: per-epoch validation

| Epoch | Train loss as logged by Soup | About the true train loss (logged / 4) | Measured train loss | Measured val loss | Val WER | Val CER |
|---|---|---|---|---|---|---|
| 1 | 4.731 | 1.18 | 0.538 | 0.667 | 0.3690 | 0.1515 |
| 2 | 2.361 | 0.59 | 0.372 | 0.561 | 0.3310 | 0.1302 |
| 3 | 1.762 | 0.44 | 0.279 | 0.526 | 0.3124 | 0.1244 |
| 4 | 1.347 | 0.34 | 0.205 | 0.507 | 0.2978 | 0.1169 |
| 5 | 1.002 | 0.25 | 0.141 | 0.493 | 0.2815 | 0.1074 |
| 6 | 0.713 | 0.18 | 0.095 | **0.487** | 0.2777 | 0.1069 |
| **7 (best)** | 0.512 | 0.13 | 0.072 | 0.491 | **0.2704** | **0.1031** |
| 8 | 0.417 | 0.10 | 0.067 | 0.497 | 0.2707 | 0.1025 |

"Measured" losses were computed after training (2026-12-18) from each epoch's saved adapter, in eval mode (no SpecAugment
or dropout), on 200 evenly spaced train clips and 200 evenly spaced validation clips, with this project's label pipeline.
The untuned turbo model scores 3.69 on the same train clips and 3.70 on the validation clips.

**Soup's logged loss is about 4 times the true per-token loss**, the same as the gradient accumulation factor (4); the
logged value of 15.0 at the start of training is not a sign of a problem. Checked on 2026-12-18 with a short Modal run
that computed the loss with this project's own label pipeline on 16 evenly spaced train clips: the untuned turbo model
gives 3.76 (3.93 with SpecAugment on, as in training), and 4 x 3.76 = 15.1 against Soup's first logged 15.04; the tuned
`best_model` gives 0.09, and 4 x 0.09 = 0.36 against the logged final 0.39. The "logged / 4" column is that inferred
conversion, checked at those two points only. It is a logging scale; the gradient clipping and Adam are insensitive to it,
and the validation and test WER do not depend on it.

**Mild overfitting.** Train loss keeps falling (0.538 to 0.067), but validation loss stops improving after epoch 6
(lowest 0.487) and creeps up to 0.497 by epoch 8. The validation loss is about 1.2 times the train loss after epoch 1 and
about 7.4 times after epoch 8. That gap is the model memorising the training clips (8 passes, many clips from the same
speakers) while the unseen clips stay near a floor of about 0.49; part of that floor is the machine-draft references, which
spell the same Tanglish word several ways. The rise is small (about 2%) and validation WER still improved up to epoch 7,
so the loss and the WER bottom out at different epochs (6 and 7), as in the earlier whisper runs. Whisper-small ended at a
smaller gap (final train loss 0.174, lowest val loss 0.572, about 3 times), which suggests turbo fits its training set
harder; the two are not measured the same way (small's train loss is its average during training with SpecAugment on,
turbo's is measured afterwards in eval mode on a clip sample), so treat that comparison as rough.

The final adapter (step 3,112) scores 0.2710 / 0.1026. Epochs 7, 8 and the final adapter are within 0.0006 WER of each
other, so the WER curve has flattened rather than turned upward. These validation scores come from `select` with the
project scorer; the earlier models' figures come from their own training runs, so compare them only roughly. The measured
losses use 200-clip samples, so differences in the third decimal are noise. The test table below is the like-for-like comparison.

## 4. Test results (833 held-out clips)

Cleaned scores with length-capped decoding. Lower is better. Counts are word errors out of 19,125 reference words.

| Model | WER | CER | Substitutions | Deletions | Insertions | Capped outputs |
|---|---|---|---|---|---|---|
| Small untuned (no fine-tuning) | 1.007 | 0.938 | 12,588 | 6,461 | 212 | 576 |
| Tiny fine-tuned | 0.525 | 0.251 | 7,557 | 743 | 1,732 | 6 |
| Base fine-tuned | 0.450 | 0.199 | 6,572 | 842 | 1,184 | 2 |
| Small run 1 | 0.388 | 0.160 | 5,576 | 612 | 1,236 | 2 |
| Small run 2 (SpecAugment) | 0.364 | 0.145 | 5,258 | 551 | 1,150 | 1 |
| **Turbo + Soup (large-v3-turbo, LoRA)** | **0.311** | **0.119** | **4,390** | **528** | **1,022** | **2** |

Turbo was scored with the same `evaluate` command and fixed decoding as the other `_cap` results, on the same 833 clips
(see 1.1). Its 4,390 + 528 + 1,022 word errors out of 19,125 give 0.3106.

Scores before the decoding fixes (no length cap, no repeat blocking):

| Model | WER | CER |
|---|---|---|
| Small untuned | 1.219 | 1.222 |
| Tiny | 0.544 | 0.274 |
| Base | 0.455 | 0.205 |
| Small run 1 | 0.409 | 0.173 |

Small run 2 was scored only with the fixed decoding. Before the fix, small run 1 had 17 runaway or looping outputs
that caused 588 of its 1,644 insertions.

### Raw (uncleaned) scores, fixed decoding

| Model | Raw WER | Raw CER |
|---|---|---|
| Tiny | 0.677 | 0.280 |
| Base | 0.621 | 0.233 |
| Small run 1 | 0.590 | 0.195 |
| Small run 2 | 0.562 | 0.179 |
| Turbo + Soup | 0.533 | 0.156 |

Raw scores are worse because the draft references are fully capitalised and punctuated. Report the cleaned scores.

## 5. Per-clip quality for small and turbo (rough scoring)

Clip error rate = wrong words / reference words for that clip, lowercase and without punctuation, so it will not
match the official WER exactly. A clip at exactly 0.20 counts as good. The listen-and-compare page
`private_outputs/test_review_turbo.html` (turbo against small run 2) uses the same per-clip score, sorted best to worst.

| Bucket (clip error rate) | Turbo + Soup | Small run 2 | Small run 1 |
|---|---|---|---|
| Perfect (0) | 12 (1.4%) | 10 (1.2%) | 9 (1.1%) |
| Good (0.2 or less, includes perfect) | 198 (23.8%) | 131 (15.7%) | 104 (12.5%) |
| Better (0.2 to 0.6) | 591 (71.0%) | 606 (72.8%) | 627 (75.3%) |
| Worst (over 0.6) | 44 (5.3%) | 96 (11.5%) | 102 (12.2%) |

Run 2's gain came mostly from moving clips out of the weak 0.4-0.6 range (285 clips down to 241).
Turbo's gain is at both ends: the worst clips fell from 96 to 44 and the good clips rose from 131 to 198. On a clip by
clip comparison with small run 2, turbo has the lower error on 502 clips, a higher one on 148, and ties on 183.
Tiny and base were not bucketed.

## 6. What the error types mean

Each model output is compared word by word with the reference. WER = (substitutions + deletions + insertions) / reference words.
For small run 2: (5,258 + 551 + 1,150) / 19,125 = 0.364.

| Mistake | Example (reference: "I am going to the market") | Meaning |
|---|---|---|
| Insertion | "I am going to the **big** market" | An extra word that was never spoken |
| Deletion | "I going to the market" | A spoken word that was skipped |
| Substitution | "I am going to the **mother**" | A word heard wrongly and replaced |

- Substitutions are the main problem: about 27 of every 100 words in small run 2 were heard as the wrong word.
- Insertions come second (about 6 per 100 words), often from the model repeating itself. Length capping and repeat blocking cut small run 1's insertions from 1,644 to about 1,236.
- Deletions are rare for fine-tuned models (about 3 per 100 words).
- The untuned small model had 6,461 deletions and few insertions because it wrote Tamil script, so every Roman word counted as missing.

## 7. Takeaways

- Bigger is better: WER falls from tiny (0.525) to base (0.450) to small (0.388), and SpecAugment takes small to 0.364.
- Fine-tuning is essential: the untuned small model scores about 1.0 because it does not write Roman Tanglish.
- Going from tiny to small removes about 29% of the errors. SpecAugment adds roughly another 6%.
- Turbo + Soup is the best model: 0.311 test WER and 0.119 CER. That is about 15% fewer word errors than small run 2
  (0.364) and about 41% fewer than tiny (0.525).
- Substitutions are still the main error for turbo: about 23 of every 100 words (4,390 of 19,125), against about 5
  insertions and 3 deletions per 100 words.
- Turbo's validation WER stopped improving after epoch 7 (0.270), so more epochs on this data are unlikely to help.
- **Many of turbo's substitutions are spelling differences, not mishearings.** Of its 4,390 test substitutions, 1,657
  (38%) are near-miss spellings (character similarity 0.8 or more, for example `ippo` / `ippa`, `apdinaa` / `appadinaa`,
  `pandrom` / `panrom`), 1,332 (30%) are partly similar, and 1,401 (32%) are clearly a different word. Roman Tanglish has
  no standard spelling and the references are machine drafts, so the model's consistent spelling is counted as wrong. If
  the near-miss spellings were not errors, test WER would be about 0.22 instead of 0.31 (a rough bound: the 0.8 similarity
  cut-off also catches a few genuinely different words, such as `laam` / `ellaam`). Measured 2026-12-18 on the test predictions.
- One test clip makes turbo loop: it writes "vice" 101 times (the reference ends "Vice Principal-kitta sign vaangikko").
  That single clip is 96 of turbo's 1,022 insertions and about 0.5 points of WER; without it WER would be about 0.306. The
  length cap stopped the loop at 101 words. Small run 2's output for this clip has no such loop.

## 8. Caveats

- Tiny and base used a different setup (batch 16, higher learning rates, up to 20 epochs), so the gap between models mixes model size with training recipe.
- The test references are machine drafts, not human-reviewed.
- The best-epoch figures assume each `best_model` folder holds the best-validation-WER epoch; this was not checked folder by folder.
- Modal costs were not itemised. At the T4 hours above they are small (small run 1 was about $1). Turbo ran 1.6 h on an
  A100-40GB, which costs more per hour than a T4.
- Turbo differs from the other models in size (809M against 244M parameters), method (LoRA against full fine-tuning)
  and training data (6,218 clips against 4,343, including podcast speech and clips cut mid-sentence). No ablation was
  run, so its gain cannot be credited to model size alone.
- The untuned turbo model was not scored on the test set, so how much of its gain comes from fine-tuning is not measured.
- Turbo's best epoch (7) was chosen on the validation clips, so its validation WER (0.270) is slightly optimistic; the
  test WER (0.311) was never used to choose anything.
- The test set has no podcast clips, so the effect of the Season 2 data on podcast-style speech is not measured here.
  The Season 2 drafts were written by Gemini and not checked by a person.

## 9. Reproducing the test scoring

On Windows the Modal CLI needs UTF-8 forced, or it crashes on its progress tick mark. The CLI is
`.venv\Scripts\modal.exe` (not on PATH).

```powershell
$env:PYTHONUTF8 = "1"; $env:PYTHONIOENCODING = "utf-8"
.\.venv\Scripts\modal.exe run experiments/modal_finetune.py::evaluate --model private_outputs/runs/small_v2_specaug/best_model --name small_v2_specaug_test_cap
```

Scores are written to `eval/<name>.json` on the volume.

### Turbo + Soup

The `tanglish_asr` package is not installed in `.venv`, so put `src` on the path first (`$env:PYTHONPATH = "src"` in
PowerShell, `set PYTHONPATH=src` in `cmd`).

```powershell
# 1. Upload train.jsonl, the val/test lists and the clips (needs the project owner's approval)
.venv\Scripts\python.exe -m modal run experiments/modal_finetune.py::upload --data-dir private_outputs/merged_training

# 2. Deploy once (again after any code change), then launch: the run continues on Modal if the laptop sleeps
.venv\Scripts\python.exe -m modal deploy experiments/modal_soup_finetune.py
.venv\Scripts\python.exe -m modal run experiments/modal_soup_finetune.py::launch --run-name turbo_soup_v1b --data-dir private_outputs/merged_training --spec-augment
.venv\Scripts\python.exe -m modal app logs tanglish-whisper-soup

# 3. Pick the best epoch on validation, then score it on the test split (both run inside the command: keep the terminal open)
.venv\Scripts\python.exe -m modal run experiments/modal_soup_finetune.py::select --run-name turbo_soup_v1b --split private_outputs/merged_training/val.jsonl
.venv\Scripts\python.exe -m modal run experiments/modal_finetune.py::evaluate --model private_outputs/runs/turbo_soup_v1b/best_model --name turbo_soup_v1b_test --split private_outputs/merged_training/test.jsonl --batch-size 4
```

Listen-and-compare page for the test clips (put the result JSONs in `private_outputs/eval/` first, for example with
`modal volume get tanglish-asr eval/turbo_soup_v1b_test.json private_outputs/eval/turbo_soup_v1b_test.json`):

```powershell
python experiments/make_test_review.py --split private_outputs/finetune_data_v2/test.jsonl --new private_outputs/eval/turbo_soup_v1b_test.json --old private_outputs/eval/small_v2_specaug_test_cap.json --out private_outputs/test_review_turbo.html
```
