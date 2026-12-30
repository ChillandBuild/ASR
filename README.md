# Roman-script Tanglish ASR

Speech recognition for Tamil–English code-mixed speech (Tanglish), written in **Roman script**.
Base model: OpenAI Whisper small (pinned Hub revision), full fine-tuning with the conv front-end (conv1/conv2) frozen; no LoRA.

The current IndicVoices run is in `private_outputs/Indic Voices/` on the project machine. Its batch index covers 8,050 active clips across training, development, and test. Collaborators transcribing training batches can use the [Gemini handoff prompt](docs/gemini_train_only_handoff.txt).

## Repo layout

```
src/tanglish_asr/      core pipeline: audit → prepare → transcribe → review → evaluate
experiments/           training + checkpoint evaluation scripts
tests/                 unit tests (python -m unittest discover -s tests)
configs/example.json   template: copy it and list your recordings
docs/                  research plan, results and annotation policy
references/            background papers (PDFs not committed)
Data/                  audio + transcripts      (NOT in git, shared privately)
private_outputs/       every run's output        (NOT in git)
```

## Setup (macOS / Linux, Python 3.11, ffmpeg installed)

```sh
git clone <repo-url> && cd ASR
uv venv --python 3.11 .venv
uv pip sync --python .venv/bin/python requirements-lock.txt
uv pip install --python .venv/bin/python --no-deps -e .
.venv/bin/python -m unittest discover -s tests -v
```

For training, also install `requirements-training.txt` (transformers, peft, accelerate):

```sh
uv pip install --python .venv/bin/python -r requirements-training.txt
```

No `uv`? Use `python3.11 -m venv .venv && .venv/bin/pip install -r requirements-lock.txt` instead.

## Pipeline commands

```sh
cp configs/example.json configs/run_01.json     # then edit the recordings list
.venv/bin/python -m tanglish_asr audit      --config configs/run_01.json --decode
.venv/bin/python -m tanglish_asr prepare    --config configs/run_01.json
.venv/bin/python -m tanglish_asr transcribe --config configs/run_01.json --smoke --limit 3
```

Commands: `audit`, `prepare`, `transcribe`, `review-import`, `evaluate`.
Rules the code enforces: output must go inside `private_outputs/`, a run never overwrites an earlier run,
and accuracy is scored only after a human has reviewed the reference transcripts
(`private_outputs/<run>/reference_review.csv`).

## Fine-tuning Whisper small

The trainer fine-tunes `openai/whisper-small` only, on a Modal T4 GPU, writing runs to the `tanglish-asr`
volume. Defaults: batch 4 with 4 accumulation steps (an effective batch of 16), learning rate 1e-5,
early stopping on validation WER (patience 3).

Commands below are for Windows PowerShell, run from the repo root. Building splits runs locally (no GPU
needed); training and scoring run on Modal. Each command is one line; do not use `\` line continuations.

```powershell
$env:PYTHONUTF8 = "1"

# 1. Build speaker-separated splits: train from the train folder, validate on the dev folder
.venv\Scripts\python.exe -m tanglish_asr.indicvoices --dataset_dir "<IndicVoices dataset folder>" --output_dir private_outputs/finetune_data_v2 --val_source dev

# 2. Add the held-out test split from the drafted test batches (rerun as more test batches are drafted)
.venv\Scripts\python.exe -m tanglish_asr.indicvoices --dataset_dir "<IndicVoices dataset folder>" --output_dir private_outputs/finetune_data_v2 --add_test

# 3. Upload the splits and the audio they reference (files already on the volume are skipped).
#    Needs the project owner's explicit approval first (see CONTRIBUTING.md); this uploads the user's audio.
.venv\Scripts\python.exe -m modal run experiments/modal_finetune.py::upload --data-dir private_outputs/finetune_data_v2

# 4. GPU smoke test (2 epochs, 64 train and 16 validation clips), then the full run
.venv\Scripts\python.exe -m modal run experiments/modal_finetune.py::main --run-name small_gpu_smoke --smoke
.venv\Scripts\python.exe -m modal run --detach experiments/modal_finetune.py::main --run-name small_v2 --epochs 10

# 5. Score the best checkpoint on the held-out test split, plus the untuned model as a baseline.
#    Results go to eval/<name>.json on the volume. Report the "cleaned" scores: test drafts are fully
#    capitalised and punctuated, unlike the training text.
.venv\Scripts\python.exe -m modal run experiments/modal_finetune.py::evaluate --model private_outputs/runs/small_v2/best_model --name small_v2_test
.venv\Scripts\python.exe -m modal run experiments/modal_finetune.py::evaluate --model openai/whisper-small --name small_untuned_test

# 6. Download results (training_state.pt is large; skip it)
.venv\Scripts\python.exe -m modal volume get tanglish-asr runs/small_v2/metrics.jsonl private_outputs/downloaded/small_v2/metrics.jsonl
.venv\Scripts\python.exe -m modal volume get tanglish-asr eval/small_v2_test.json private_outputs/eval/small_v2_test.json
```

Notes on runs:

- Keep the terminal that started a run open until it finishes, even with `--detach`: on Windows, killing
  the `modal run` process has cancelled runs.
- Rerunning a run name resumes that run from its last finished epoch.
- Epochs is part of a run's identity. A longer training needs a NEW run name. Rerunning a finished run returns
  immediately without training.
- Each finished epoch prints one JSON progress line, visible in `modal run` output and in `modal app logs`.

Modal is already in the project environment, so do not `pip install` it separately. Log in once with
`.venv\Scripts\python.exe -m modal token new`. The pins for the cloud image are in `requirements-modal.txt`.

## Fine-tuning Whisper large-v3-turbo with Soup

`experiments/modal_soup_finetune.py` trains `openai/whisper-large-v3-turbo` (809M parameters) with the
[Soup CLI](https://github.com/MakazhanAlpamys/Soup) (`task: asr`) as a **LoRA adapter** on one Modal A100-40GB.
Pass `--base openai/whisper-large-v3` to train the full large model instead (1.55B parameters).
It reuses the splits and the `tanglish-asr` volume from the whisper-small flow above (steps 1 to 3 of that list).
What each piece does: `src/tanglish_asr/soup_finetune.py` turns `train.jsonl` into Soup's `{"audio", "text"}` rows
and writes `soup.yaml`; Soup trains and saves one adapter per epoch; `select` scores every epoch on `val.jsonl`
with our own scorer, keeps the lowest cleaned WER, and merges it into a plain Whisper model at
`runs/<run>/best_model`, which the existing `evaluate` command can score on the test split.

```powershell
# The package is not pip-installed in .venv, so put src on the path first (modal_finetune.py needs this too)
$env:PYTHONPATH = "src"

# Pre-flight only: Soup checks the config and the data, nothing trains
.venv\Scripts\python.exe -m modal run experiments/modal_soup_finetune.py::main --run-name large_soup_check --dry-run

# GPU smoke test (2 epochs, 64 clips), then the full run
.venv\Scripts\python.exe -m modal run experiments/modal_soup_finetune.py::main --run-name large_soup_smoke --smoke
.venv\Scripts\python.exe -m modal run --detach experiments/modal_soup_finetune.py::main --run-name large_soup_v1 --spec-augment

# Full run that does not depend on this computer: `main` stops if the laptop sleeps or the terminal is
# killed, because the run lives inside that command. Deploy once (again after any code change), then launch:
# the call is made on the deployed app, this command returns at once, and the run keeps going on Modal.
.venv\Scripts\python.exe -m modal deploy experiments/modal_soup_finetune.py
.venv\Scripts\python.exe -m modal run experiments/modal_soup_finetune.py::launch --run-name large_soup_v1 --spec-augment
.venv\Scripts\python.exe -m modal app logs tanglish-whisper-soup

# Pick the best epoch on val.jsonl and write runs/large_soup_v1/best_model
.venv\Scripts\python.exe -m modal run experiments/modal_soup_finetune.py::select --run-name large_soup_v1

# Score it on the held-out test split (smaller batch than small: turbo is bigger)
.venv\Scripts\python.exe -m modal run experiments/modal_finetune.py::evaluate --model private_outputs/runs/large_soup_v1/best_model --name large_soup_v1_test --batch-size 4
```

Defaults: LoRA rank 32 on all attention and feed-forward projections, learning rate 3e-4, 8 epochs, batch 4 with
4 accumulation steps (effective 16). Options on `main`: `--epochs`, `--learning-rate`, `--lora-r`, `--lora-alpha`,
`--batch-size`, `--grad-accum`, `--spec-augment`, `--gradient-checkpointing`, `--base`.

Things to know before spending GPU money:

- **Smoke-tested only (2026-12-17).** Training with and without `--spec-augment`, and `select`, ran on Modal with 64 clips
  for 2 epochs (peak 16.2 GB of GPU memory at batch 4). Run `--dry-run`, then `--smoke`, before a full run if you change
  the settings.
- **Soup keeps only the last 3 checkpoints**, with no option to change it, so `train_remote` edits that line in the
  container (`keep_every_checkpoint`). Without this, `select` could not pick an early epoch.
- **The loss Soup prints is about 4 times too high** (it is summed over the 4 accumulation steps). Judge runs by WER.
- **Soup lacks three things our whisper-small trainer has.** `--spec-augment` adds SpecAugment (Soup has no option, so the
  script trains from a copy of the base model whose config turns it on). `select` replaces best-epoch-by-WER. Length-capped
  decoding is already in our scorer, which runs at `select` and `evaluate` time.
- **Gradient checkpointing is off by default.** With LoRA on a frozen base, PyTorch's reentrant checkpointing can leave the
  encoder adapters with no gradients, and Soup's ASR trainer has no guard for it that we could find. Batch 4 without it
  fits easily in 40 GB; if a bigger model runs out of memory, lower `--batch-size` and raise `--grad-accum` first.
- Soup's `data.val_split` is carved from the training rows, so the config sets it to 0 and keeps `val.jsonl` clean.
- The Soup version is pinned in `src/tanglish_asr/soup_finetune.py` (`SOUP_VERSION`). Soup changes fast; re-check the config
  keys when you bump it.
- A run name is used once: a rerun with the same name refuses to overwrite `runs/<run>/soup`.

## Scoring baselines

Compares our models with outside ones on the same 833 clips. These runs use a paid GPU: check with the project owner first.
Run each model on 20 clips (`--max-clips 20`, name ending `_smoke`), read the outputs, then run all 833 under a name
ending `_test`. Set `$env:PYTHONPATH = "src"` first, as above.

```powershell
# Untuned Turbo writes Tamil script, so the WER this prints is near 1.0. The fair score comes from score_baselines.
.venv\Scripts\python.exe -m modal run experiments/modal_finetune.py::evaluate --model openai/whisper-large-v3-turbo --revision 41f01f3fe87f28c78e2fbf8b568835947dd65ed9 --name turbo_untuned_smoke --max-clips 20 --batch-size 4
.venv\Scripts\python.exe -m modal run experiments/modal_finetune.py::evaluate --model openai/whisper-large-v3-turbo --revision 41f01f3fe87f28c78e2fbf8b568835947dd65ed9 --name turbo_untuned_test --batch-size 4

# Bodhan Flex (Roman) and IndicConformer (Tamil script). Both need the Modal secret `huggingface` and their terms accepted.
.venv\Scripts\python.exe -m modal run experiments/modal_baselines.py::bodhan --name bodhan_flex_test
.venv\Scripts\python.exe -m modal run experiments/modal_baselines.py::conformer --name indic_conformer_test

# Download the results from the Modal volume `tanglish-asr`
foreach ($n in "turbo_soup_v1b_test","small_v2_specaug_test_cap","turbo_untuned_test","bodhan_flex_test","indic_conformer_test") {
  .venv\Scripts\python.exe -m modal volume get tanglish-asr "eval/$n.json" "private_outputs/eval/$n.json"
}

# One table for all of them (runs locally, no GPU). Add --allow_partial to score smoke runs.
.venv\Scripts\python.exe -m tanglish_asr.score_baselines --split private_outputs/finetune_data_v2/test.jsonl --candidates "private_outputs/Indic Voices/test_candidates.csv" --roman turbo_lora=private_outputs/eval/turbo_soup_v1b_test.json --roman small_run2=private_outputs/eval/small_v2_specaug_test_cap.json --roman bodhan_flex=private_outputs/eval/bodhan_flex_test.json --tamil turbo_untuned=private_outputs/eval/turbo_untuned_test.json --tamil indic_conformer=private_outputs/eval/indic_conformer_test.json --out private_outputs/eval/baseline_comparison
```

- Roman rows are scored against the Gemini Roman drafts, Tamil rows against IndicVoices' own Tamil transcripts. Compare
  WER within a view, not across views.
- Check before trusting the tolerant numbers: `turbo_lora` under `difflib@0.8` should forgive about 1,657 substitutions.

## Training

`experiments/train_whisper_small_aligned.py` reads JSONL splits, one clip per line:

```json
{"audio_path": "private_outputs/run_01/clips/speaker01_take01_00012_00041.wav", "text": "naan office ku late aa vandhen"}
```

Its default paths point at the old archived run, so **always pass the new ones**:

```sh
.venv/bin/python experiments/train_whisper_small_aligned.py \
  --base_model <whisper-small HF folder> --processor <processor folder> \
  --train_split private_outputs/run_01/train.jsonl --val_split private_outputs/run_01/val.jsonl \
  --test_split private_outputs/run_01/test.jsonl --output_dir private_outputs/train_01
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to get the data and how to work together.
