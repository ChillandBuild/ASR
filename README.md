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
