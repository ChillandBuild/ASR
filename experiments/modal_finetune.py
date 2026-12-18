"""Run Whisper small fine-tuning on a Modal T4 GPU, writing runs to the `tanglish-asr` volume.

Usage (run from the repo root; uploading audio needs the project owner's approval):
    modal run experiments/modal_finetune.py::upload --data-dir private_outputs/finetune_data_v2
    modal run experiments/modal_finetune.py::main --run-name small-smoke --smoke
    modal run experiments/modal_finetune.py::main --run-name small-v1
    modal run experiments/modal_finetune.py::evaluate --model private_outputs/runs/small-v1/best_model --name small-v1-test
"""
import json
import re
from pathlib import Path

import modal

from tanglish_asr.cloud import chunked, files_to_upload, pending_uploads, remote_data_dir

REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = Path('/root/asr')
RUN_NAME_PATTERN = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]*')
# Untuned Hub models scored as baselines: OpenAI's own, and vasista22's Tamil fine-tunes.
HUB_PREFIXES = ('openai/whisper-', 'vasista22/whisper-')
UPLOAD_CHUNK_FILES = 250

app = modal.App('tanglish-whisper-finetune')
volume = modal.Volume.from_name('tanglish-asr', create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version='3.11')
    .pip_install_from_requirements(str(REPO_ROOT / 'requirements-modal.txt'))
    .add_local_python_source('tanglish_asr')
)


@app.function(image=image, gpu='T4', cpu=4, timeout=6 * 3600, retries=modal.Retries(max_retries=3),
              volumes={str(REMOTE_ROOT / 'private_outputs'): volume})
def train_remote(run_name: str, data_dir: str, epochs: int, smoke: bool,
                 learning_rate: float, patience: int, spec_augment: bool, dropout: float,
                 smoke_train_clips: int, smoke_val_clips: int) -> dict:
    from tanglish_asr.finetune import TrainConfig, train

    if smoke:
        epochs, max_train, max_val = 2, smoke_train_clips, smoke_val_clips
    else:
        max_train, max_val = None, None
    config = TrainConfig(
        root=REMOTE_ROOT,
        data_dir=REMOTE_ROOT / data_dir,
        output_dir=Path('private_outputs/runs') / run_name,
        epochs=epochs,
        learning_rate=learning_rate,
        patience=patience,
        spec_augment=spec_augment,
        dropout=dropout,
        num_workers=4,
        max_train_samples=max_train,
        max_val_samples=max_val,
        resume=True,
    )
    try:
        summary = train(config, on_checkpoint=volume.commit)
    except (ValueError, FileNotFoundError) as error:
        return {'error': f'{type(error).__name__}: {error}'}
    except RuntimeError as error:
        if 'non-finite' not in str(error):
            raise
        return {'error': f'{type(error).__name__}: {error}'}
    volume.commit()
    return summary


@app.function(image=image, gpu='T4', cpu=4, timeout=2 * 3600,
              volumes={str(REMOTE_ROOT / 'private_outputs'): volume})
def evaluate_remote(model: str, split: str, output_json: str, batch_size: int, revision: str = '',
                    generation_config_from: str = '', max_clips: int = 0) -> dict:
    from tanglish_asr import whisper_eval

    model_arg = model if model.startswith(HUB_PREFIXES) else str(REMOTE_ROOT / model)
    extra = ['--revision', revision] if revision else []
    extra += ['--generation_config_from', generation_config_from] if generation_config_from else []
    extra += ['--max_clips', str(max_clips)] if max_clips else []
    try:
        whisper_eval.main(['--model', model_arg, '--split', str(REMOTE_ROOT / split),
                           '--output_json', str(REMOTE_ROOT / output_json),
                           '--root', str(REMOTE_ROOT), '--batch_size', str(batch_size), *extra])
    except (ValueError, OSError) as error:  # OSError covers a missing model folder; FileNotFoundError is one
        return {'error': f'{type(error).__name__}: {error}'}
    volume.commit()
    return json.loads((REMOTE_ROOT / output_json).read_text(encoding='utf-8'))['scores']


def _checked_data_dir(data_dir: str) -> str:
    try:
        return remote_data_dir(data_dir)
    except ValueError as error:
        raise SystemExit(str(error)) from error


@app.local_entrypoint()
def upload(data_dir: str = 'private_outputs/finetune_data_v2') -> None:
    wanted = files_to_upload(REPO_ROOT, Path(_checked_data_dir(data_dir)))
    remote_sizes = {entry.path.lstrip('/'): entry.size
                    for entry in volume.listdir('/', recursive=True)
                    if entry.type == modal.volume.FileEntryType.FILE}
    pairs = pending_uploads(wanted, remote_sizes)
    print(f'{len(wanted) - len(pairs)} of {len(wanted)} files already on the volume, skipped', flush=True)
    grand_total = sum(local_path.stat().st_size for local_path, _ in pairs)
    print(f'uploading {len(pairs)} files, {grand_total / 1e6:.1f} MB', flush=True)
    done_files, done_bytes = 0, 0
    # One batch per chunk: a batch only sends when it closes, so this is what makes progress visible.
    for chunk in chunked(pairs, UPLOAD_CHUNK_FILES):
        with volume.batch_upload(force=True) as batch:
            for local_path, remote_path in chunk:
                batch.put_file(local_path, remote_path)
        done_files += len(chunk)
        done_bytes += sum(local_path.stat().st_size for local_path, _ in chunk)
        print(f'  {done_files}/{len(pairs)} files, {done_bytes / 1e6:.1f}/{grand_total / 1e6:.1f} MB',
              flush=True)
    print(f'uploaded {done_files} files, {done_bytes / 1e6:.1f} MB', flush=True)


@app.local_entrypoint()
def main(run_name: str, data_dir: str = 'private_outputs/finetune_data_v2',
         epochs: int = 8, smoke: bool = False, learning_rate: float = 1e-5, patience: int = 3,
         spec_augment: bool = False, dropout: float = 0.0,
         smoke_train_clips: int = 64, smoke_val_clips: int = 16) -> None:
    if not RUN_NAME_PATTERN.fullmatch(run_name):
        raise SystemExit(f'run_name must match [A-Za-z0-9][A-Za-z0-9_-]*, got {run_name!r}')
    if epochs < 1:
        raise SystemExit(f'epochs must be at least 1, got {epochs}')
    if not 0 < learning_rate < 1:
        raise SystemExit(f'learning_rate must be between 0 and 1, got {learning_rate}')
    if patience < 1:
        raise SystemExit(f'patience must be at least 1, got {patience}')
    if not 0 <= dropout < 1:
        raise SystemExit(f'dropout must be in [0, 1), got {dropout}')
    if smoke_train_clips < 1 or smoke_val_clips < 1:
        raise SystemExit(f'smoke clip counts must be at least 1, got {smoke_train_clips} '
                         f'and {smoke_val_clips}')
    summary = train_remote.remote(run_name, _checked_data_dir(data_dir), epochs, smoke,
                                  learning_rate, patience, spec_augment, dropout,
                                  smoke_train_clips, smoke_val_clips)
    if 'error' in summary:
        print(summary['error'])
        raise SystemExit(1)
    print(json.dumps(summary, allow_nan=False))


@app.local_entrypoint()
def evaluate(model: str, name: str, split: str = 'private_outputs/finetune_data_v2/test.jsonl',
             batch_size: int = 16, revision: str = '', generation_config_from: str = '',
             max_clips: int = 0) -> None:
    """Score a model on a split; results go to private_outputs/eval/<name>.json on the volume.

    model: a folder on the volume (private_outputs/runs/<run>/best_model) or an untuned
    openai/whisper-* or vasista22/whisper-* Hub ID for a baseline.
    revision: pin a Hub model to one commit.
    generation_config_from: Hub ID to borrow Whisper's language/task token table from, for an old
    checkpoint that lacks it (vasista22/whisper-tamil-large-v2 needs openai/whisper-large-v2).
    max_clips: score only the first N clips, for a smoke test (0 = all).
    """
    if not RUN_NAME_PATTERN.fullmatch(name):
        raise SystemExit(f'name must match [A-Za-z0-9][A-Za-z0-9_-]*, got {name!r}')
    if batch_size < 1:
        raise SystemExit(f'batch_size must be at least 1, got {batch_size}')
    if max_clips < 0:
        raise SystemExit(f'max_clips must be 0 (all) or more, got {max_clips}')
    if not model.startswith(HUB_PREFIXES):
        model = _checked_data_dir(model)
    scores = evaluate_remote.remote(model, _checked_data_dir(split), f'private_outputs/eval/{name}.json',
                                    batch_size, revision, generation_config_from, max_clips)
    if 'error' in scores:
        print(scores['error'])
        raise SystemExit(1)
    print(json.dumps(scores, indent=2, allow_nan=False))
