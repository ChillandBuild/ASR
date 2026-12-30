# Subsystem Notes & Traps

Only what the code does not make obvious. See also [[decisions/log]] and [[projects/active-backlog]].

## Scoring
- Two different caps cut looping output: 13 tokens/s + 10 inside `whisper_eval.py`, and 6 words/s + 10 in `tolerant.py` for
  comparing different models. The same model gets two WERs (v1b: 31.1% and 30.8%). Always name the cap.
- Main number is the "cleaned" WER. Test drafts have capitals and punctuation, training text does not, so raw WER looks far worse.
- `experiments/evaluate_whisper_checkpoint.py` decodes differently (128 tokens, repetition penalty, repeat blocking).
  Never put its scores next to `whisper_eval.py` scores.
- IndicConformer writes Tamil script. Its WER uses different references, so it cannot sit in the Roman table.

## whisper-small trainer
- Modal always resumes. Same run name = continue that run. `epochs` is part of a run's identity, so training longer needs a new name.
- Keep dropout at 0. On 8 clips, 0.1 raised whisper-tiny's loss from 4.6 to 10.7. SpecAugment alone is fine.
- conv1 and conv2 are frozen on purpose (`whisper_data.prepare_model`).

## Turbo + Soup
- Soup keeps only 3 checkpoints. `keep_every_checkpoint` edits the installed package so `select` can score every epoch.
  It raises after a Soup version bump: re-check the config keys, do not just silence it.
- Soup has no SpecAugment, so we train from a copy of the base model whose config turns it on.
- Soup refuses paths outside its working folder and the Modal volume is a symlink. That is why paths drop `private_outputs/`.
- The loss Soup prints is about 4 times too high. Judge by WER.
- `main` dies if the laptop sleeps. `launch` survives, but runs the last **deployed** code: run `modal deploy` after every change.

## Data
- Podcast clips whose drafts conflict are dropped. Clips cut at an edge are kept only with `--include_cut`.
- Upload skips audio files of the same size already on the volume, so an edit that keeps the size would not be sent. Split files always go.

## Older pilot pipeline
- A run is tied to a hash of all package code and installed versions. Any edit in `src/tanglish_asr/` can block resuming or
  evaluating an old pilot run. (Read from the code, not tested.)
- The default config path in `__main__.py` does not exist in the repo. Always pass `--config`.
- `train_whisper_small_aligned.py` silently falls back to downloading whisper-small if its model path is wrong.

## Tests
- `requirements-lock.txt` has no transformers, and without it `test_study.py`, `test_score_baselines.py` and
  `test_baseline_eval.py` error (tested 2026-12-30). Install `requirements-training.txt` too, or the pre-push hook blocks you.
- 275 tests passed on 2026-12-30 (macOS). About 20 s in one run; `test_finetune.py` is most of it. The pre-push hook runs two halves in 11 s.
