# Stack, Hard Rules & File Map

## Tech Stack
- Python 3.11 only (`pyproject.toml`), `uv` for installs, `unittest` for tests, ffmpeg for audio.
- Models: `openai/whisper-small` (our own trainer, full fine-tune) and `openai/whisper-large-v3-turbo` (LoRA through Soup 0.78.1).
- Training and GPU scoring run on Modal, volume `tanglish-asr`. No database, no web app, no deployed service.
- Requirements files: `-lock` (pipeline), `-training` (adds transformers, peft), `-modal` (cloud image), `-figures`, `-comparison`.

## Hard Rules

**Not enforced by code. You are the only safeguard:**
1. `modal_finetune.py::upload` sends people's recordings to Modal with no confirmation step. Get the project owner's explicit yes first.
2. Every `modal run` or `modal deploy` job can cost money, and nothing asks for approval. State the cost and a cap, then wait for a yes.
3. All fine-tuning scores use machine-drafted references. The human-review gate covers only the older pilot pipeline
   (`evaluate.py`, `transcribe.py`). `data_contract.check_final_references` exists but no command calls it.
4. The podcast clips all share one speaker ID, so the split checks cannot show that a podcast speaker is unseen.
5. Some scripts overwrite existing output: `score_baselines.py`, `experiments/make_test_review.py`,
   `experiments/make_baseline_review.py`,
   `experiments/evaluate_whisper_checkpoint.py`, and the test split in `indicvoices.py --add_test`.

**Enforced by code. Do not weaken:**
- Run output must be inside `private_outputs/`. Existing runs and eval files are refused, not overwritten.
- Train, validation and test may not share a speaker or recording ID (`indicvoices.py`).
- Original references never change; corrections go in `adjudicated_reference` (`review.py`, `evaluate.py`).
- Approval needs a reviewer name and a timestamp with timezone (`evaluate.check_review`).
- Resuming a run with different data, model revision or settings is refused (`finetune._identity`).
- Model revisions are pinned for whisper-small, Bodhan Flex and IndicConformer. **Turbo's base is not pinned.**

## File Map

| Need | File |
|---|---|
| Older pilot pipeline: audit, prepare, transcribe, review-import, evaluate | `src/tanglish_asr/__main__.py` and same-named modules |
| Build train / validation / test splits | `src/tanglish_asr/indicvoices.py`; podcast merge in `src/tanglish_asr/extra_data.py` |
| Split and consent checks | `src/tanglish_asr/data_contract.py` |
| whisper-small trainer | `src/tanglish_asr/finetune.py`, run by `experiments/modal_finetune.py` |
| Turbo LoRA trainer | `src/tanglish_asr/soup_finetune.py`, run by `experiments/modal_soup_finetune.py` |
| Score a Whisper model | `src/tanglish_asr/whisper_eval.py` |
| Score outside models | `src/tanglish_asr/baseline_eval.py`, run by `experiments/modal_baselines.py` |
| Comparison table, spelling-tolerant WER | `src/tanglish_asr/score_baselines.py`, `src/tanglish_asr/tolerant.py` |
| Paper analysis on stored predictions | `src/tanglish_asr/study.py`, `stats.py`, `listening.py`, `variants.py`, `faithful_metrics.py` |
| Transcribe with Kili (outside model, mixed script) | `experiments/modal_kili.py` |
| Phase 0 checks: rebuild pilot counts, paired intervals | `experiments/phase0_reconcile.py`, `experiments/phase0_paired.py` |
| Listener packs: 300-clip audit, suffix audit, sample size | `experiments/make_listener_pack.py`, `experiments/make_suffix_audit.py`, `experiments/simulate_listener_power.py` |
| Analyse returned Phase 1 listener files | `experiments/phase1_audit.py`, `src/tanglish_asr/listener_audit.py`; protocol and guide are `docs/phase1_*.md` |
| Build the v4 split; add Season 1 podcast clips | `experiments/build_combined_split.py`, `experiments/merge_season1.py` |
| Tamil script to Roman | `src/tanglish_asr/translit.py` |
| Loss formula for the paper; no trainer uses it | `src/tanglish_asr/training_objective.py` |
| Old local scripts, avoid | `experiments/train_whisper_small_aligned.py`, `experiments/evaluate_whisper_checkpoint.py` |
