# Roman-script Tanglish ASR

Speech recognition for Tamil–English code-mixed speech (Tanglish), written in **Roman script**.
Base model: OpenAI Whisper small (pinned Hub revision), full fine-tuning with the conv front-end (conv1/conv2) frozen; no LoRA.

> Fresh start (24 Nov 2026): new dataset, new training. The earlier pilot (Oct 2026) is archived outside this repo.

## Repo layout

```
src/tanglish_asr/      core pipeline: audit → prepare → transcribe → review → evaluate
experiments/           training + checkpoint evaluation scripts
tests/                 unit tests (python -m unittest discover -s tests)
configs/example.json   template: copy it and list your recordings
docs/                  annotation policy, recording guide, CPU run guide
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
