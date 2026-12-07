# Roman-script Tanglish ASR

Speech recognition for Tamil–English code-mixed speech (Tanglish), written in **Roman script**.
Base models: OpenAI Whisper tiny, base and small, full fine-tuning with the conv front-end (conv1/conv2) frozen; no LoRA.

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

## Fine-tuning Whisper tiny, base and small

Commands below are for Windows PowerShell, run from the repo root. Outputs go under `private_outputs/`.
Each command is one line; do not use `\` line continuations.

```powershell
$env:PYTHONUTF8 = "1"

# 1. Build speaker-separated splits (writes private_outputs/finetune_data_v1/)
.venv\Scripts\python.exe -m tanglish_asr.indicvoices --dataset_dir "<IndicVoices dataset folder>" --output_dir private_outputs/finetune_data_v1

# 2. Local smoke test on CPU (one epoch, 64 train and 16 validation clips)
.venv\Scripts\python.exe -m tanglish_asr.finetune --model tiny --data_dir private_outputs/finetune_data_v1 --output_dir private_outputs/runs/local_smoke --epochs 1 --max_train_samples 64 --max_val_samples 16

# 2b. Whisper small on a local 8 GB GPU: batch 4 x 4 accumulation steps keeps the effective batch at 16.
#     On Windows, set NVIDIA Control Panel > Manage 3D Settings > CUDA - Sysmem Fallback Policy to
#     "Prefer No Sysmem Fallback" for this python.exe, so running out of GPU memory fails instead of crawling.
#     If it stops, rerun the same command with --resume.
.venv\Scripts\python.exe -m tanglish_asr.finetune --model small --data_dir private_outputs/finetune_data_v2 --output_dir private_outputs/runs/small_local_smoke --epochs 1 --batch_size 4 --grad_accum 4 --max_train_samples 64 --max_val_samples 16 --num_workers 2
.venv\Scripts\python.exe -m tanglish_asr.finetune --model small --data_dir private_outputs/finetune_data_v2 --output_dir private_outputs/runs/small_v2_local --epochs 10 --batch_size 4 --grad_accum 4 --learning_rate 1e-5 --patience 3 --num_workers 2

# 3. Baseline score of the untuned model on the validation split
.venv\Scripts\python.exe -m tanglish_asr.whisper_eval --model openai/whisper-tiny --split private_outputs/finetune_data_v1/val.jsonl --review_csv private_outputs/finetune_data_v1/val_review.csv --output_json private_outputs/baseline/tiny_val.json

# 4. Upload the splits and the audio they reference to the Modal volume.
#    Needs the project owner's explicit approval first (see CONTRIBUTING.md); this uploads the user's audio.
.venv\Scripts\python.exe -m modal run experiments/modal_finetune.py::upload --data-dir private_outputs/finetune_data_v1

# 5. GPU smoke test on Modal (T4): 2 epochs, 64 train and 16 validation clips
.venv\Scripts\python.exe -m modal run experiments/modal_finetune.py::main --model tiny --run-name tiny_gpu_smoke --smoke

# 6. Full runs on Modal, detached so they keep going after the terminal closes
.venv\Scripts\python.exe -m modal run --detach experiments/modal_finetune.py::main --model tiny --run-name tiny_v1
.venv\Scripts\python.exe -m modal run --detach experiments/modal_finetune.py::main --model base --run-name base_v1

# 7. Download only what scoring needs from a finished run (training_state.pt is large; skip it)
.venv\Scripts\python.exe -m modal volume get tanglish-asr runs/tiny_v1/best_model private_outputs/downloaded/tiny_v1/best_model
.venv\Scripts\python.exe -m modal volume get tanglish-asr runs/tiny_v1/metrics.jsonl private_outputs/downloaded/tiny_v1/metrics.jsonl
.venv\Scripts\python.exe -m modal volume get tanglish-asr runs/tiny_v1/run_config.json private_outputs/downloaded/tiny_v1/run_config.json

# 8. Final scoring of the downloaded best checkpoint
.venv\Scripts\python.exe -m tanglish_asr.whisper_eval --model private_outputs/downloaded/tiny_v1/best_model --split private_outputs/finetune_data_v1/val.jsonl --review_csv private_outputs/finetune_data_v1/val_review.csv --output_json private_outputs/final/tiny_v1_val.json
```

Notes on runs:

- `--detach` keeps a Modal run going after your terminal closes. Without `--detach`, closing the terminal stops the run.
- Rerunning a run name resumes that run; this is the Modal behaviour. Locally, pass `--resume` to continue an
  existing output folder (without it, an existing folder is refused).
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
