# Whisper fine-tuning results (Tanglish ASR)

Results of fine-tuning Whisper tiny, base and small on the IndicVoices Tanglish data, trained on Modal (T4 GPU).
Last updated 2026-12-10. All numbers come from the run configs, per-epoch metrics and test files saved on the
Modal volume `tanglish-asr` (`runs/<run>/` and `eval/<name>.json`).

## 1. Data (same for every model)

| Split | Clips | Hours | Speakers | Notes |
|---|---|---|---|---|
| Train | 4,343 | 10.90 | 1,183 | Folders `pilot_audio`, `train`, `train_batch_01_audio` |
| Validation | 853 | 2.16 | 277 | Used to choose the best epoch |
| Test | 833 | n/a | none shared with train | Test batches 001-007, never trained on |

- Transcripts are **machine drafts**, not human-checked, so absolute scores are approximate. The ranking of models is more reliable than any single number.
- **Leakage check (2026-12-10):** no clip ID, audio path, speaker, recording session, transcript text or byte-identical audio file in the test set appears in train or validation. The volume copies of the splits are byte-identical to the local ones, and every run recorded the same training-file fingerprint (`fb1e53d5...`). The scored file's `split_sha256` matches `test.jsonl`.
- Limit of that check: text is compared for exact match only, so near-duplicate sentences in the source data are not ruled out.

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

## 4. Test results (833 held-out clips)

Cleaned scores with length-capped decoding. Lower is better. Counts are word errors out of 19,125 reference words.

| Model | WER | CER | Substitutions | Deletions | Insertions | Capped outputs |
|---|---|---|---|---|---|---|
| Small untuned (no fine-tuning) | 1.007 | 0.938 | 12,588 | 6,461 | 212 | 576 |
| Tiny fine-tuned | 0.525 | 0.251 | 7,557 | 743 | 1,732 | 6 |
| Base fine-tuned | 0.450 | 0.199 | 6,572 | 842 | 1,184 | 2 |
| Small run 1 | 0.388 | 0.160 | 5,576 | 612 | 1,236 | 2 |
| **Small run 2 (SpecAugment)** | **0.364** | **0.145** | **5,258** | **551** | **1,150** | **1** |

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

Raw scores are worse because the draft references are fully capitalised and punctuated. Report the cleaned scores.

## 5. Per-clip quality for small (rough scoring)

Clip error rate = wrong words / reference words for that clip, lowercase and without punctuation, so it will not
match the official WER exactly.

| Bucket (clip error rate) | Small run 2 | Small run 1 |
|---|---|---|
| Perfect (0) | 10 (1.2%) | 9 (1.1%) |
| Good (under 0.2, includes perfect) | 131 (15.7%) | 104 (12.5%) |
| Better (0.2 to 0.6) | 606 (72.8%) | 627 (75.3%) |
| Worst (over 0.6) | 96 (11.5%) | 102 (12.2%) |

Run 2's gain came mostly from moving clips out of the weak 0.4-0.6 range (285 clips down to 241).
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

## 8. Caveats

- Tiny and base used a different setup (batch 16, higher learning rates, up to 20 epochs), so the gap between models mixes model size with training recipe.
- The test references are machine drafts, not human-reviewed.
- The best-epoch figures assume each `best_model` folder holds the best-validation-WER epoch; this was not checked folder by folder.
- Modal costs were not itemised. At the T4 hours above they are small (small run 1 was about $1).

## 9. Reproducing the test scoring

On Windows the Modal CLI needs UTF-8 forced, or it crashes on its progress tick mark. The CLI is
`.venv\Scripts\modal.exe` (not on PATH).

```powershell
$env:PYTHONUTF8 = "1"; $env:PYTHONIOENCODING = "utf-8"
.\.venv\Scripts\modal.exe run experiments/modal_finetune.py::evaluate --model private_outputs/runs/small_v2_specaug/best_model --name small_v2_specaug_test_cap
```

Scores are written to `eval/<name>.json` on the volume.
