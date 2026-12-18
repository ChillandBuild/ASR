"""Fine-tune Whisper large-v3-turbo with the Soup CLI (github.com/MakazhanAlpamys/Soup) on a Modal GPU.

Soup trains a LoRA adapter on the base model (`task: asr`, `asr_lora: true`). We then score every
epoch's adapter on val.jsonl with our own scorer, keep the best one, and write it out as a plain
merged Whisper model, so the existing `modal_finetune.py::evaluate` can score it on the test split.

Usage (run from the repo root; uploading audio needs the project owner's approval):
    modal run experiments/modal_finetune.py::upload --data-dir private_outputs/finetune_data_v2
    modal run experiments/modal_soup_finetune.py::main --run-name large_soup_check --dry-run
    modal run experiments/modal_soup_finetune.py::main --run-name large_soup_smoke --smoke
    modal run --detach experiments/modal_soup_finetune.py::main --run-name large_soup_v1
Or, so the run survives the laptop sleeping or the terminal closing (deploy once, then launch):
    modal deploy experiments/modal_soup_finetune.py
    modal run experiments/modal_soup_finetune.py::launch --run-name large_soup_v1
    modal run experiments/modal_soup_finetune.py::select --run-name large_soup_v1
    modal run experiments/modal_finetune.py::evaluate --model private_outputs/runs/large_soup_v1/best_model --name large_soup_v1_test --batch-size 4
"""
import importlib.util
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import modal

from tanglish_asr.cloud import remote_data_dir
from tanglish_asr.soup_finetune import (DEFAULT_BASE, SOUP_VERSION, SoupSettings, adapter_dirs,
                                        keep_every_checkpoint, merge_adapter, pick_best, steps_per_epoch, write_config,
                                        write_soup_split)

REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = Path('/root/asr')
HF_HOME = '/root/hf'
RUN_NAME_PATTERN = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]*')

APP_NAME = 'tanglish-whisper-soup'
app = modal.App(APP_NAME)
volume = modal.Volume.from_name('tanglish-asr', create_if_missing=True)
hf_cache = modal.Volume.from_name('hf-cache', create_if_missing=True)  # keeps the model download
image = (
    modal.Image.debian_slim(python_version='3.11')
    .apt_install('libsndfile1', 'ffmpeg')
    .pip_install(f'soup-cli[train,audio]=={SOUP_VERSION}')
    .env({'HF_HOME': HF_HOME})
    .add_local_python_source('tanglish_asr')
)
VOLUMES = {str(REMOTE_ROOT / 'private_outputs'): volume, HF_HOME: hf_cache}


def _spec_augment_base(base: str, destination: Path) -> str:
    """Save a copy of `base` whose config turns SpecAugment on, so Soup trains with it.

    Soup has no SpecAugment option, but it accepts a local folder as `base`. SpecAugment lowered
    whisper-small's test WER from 0.388 to 0.364 in our runs; the masks apply in training mode only.
    """
    import torch
    from transformers import WhisperConfig, WhisperForConditionalGeneration, WhisperProcessor

    from tanglish_asr.whisper_data import SPEC_AUGMENT

    if (destination / 'config.json').is_file():
        return str(destination)
    config = WhisperConfig.from_pretrained(base)
    config.apply_spec_augment = True
    for key, value in SPEC_AUGMENT.items():
        setattr(config, key, value)
    partial = destination.with_name(destination.name + '.partial')
    shutil.rmtree(partial, ignore_errors=True)
    model = WhisperForConditionalGeneration.from_pretrained(base, config=config, dtype=torch.float16)
    model.save_pretrained(partial)
    WhisperProcessor.from_pretrained(base).save_pretrained(partial)
    partial.rename(destination)  # config.json only appears once the whole folder is written
    return str(destination)


@app.function(image=image, gpu='A100-40GB', cpu=8, timeout=12 * 3600, volumes=VOLUMES)
def train_remote(run_name: str, data_dir: str, base: str, epochs: int, smoke: bool, learning_rate: float,
                 lora_r: int, lora_alpha: int, batch_size: int, grad_accum: int, spec_augment: bool,
                 gradient_checkpointing: bool, dry_run: bool, smoke_train_clips: int) -> dict:
    run_dir = REMOTE_ROOT / 'private_outputs' / 'runs' / run_name
    soup_dir = run_dir / 'soup'
    if soup_dir.exists() and any(soup_dir.iterdir()):
        return {'error': f'{soup_dir} already holds a run; use a new run name'}
    if smoke:
        epochs, limit = 2, smoke_train_clips
    else:
        limit = None
    try:
        rows = write_soup_split(REMOTE_ROOT / data_dir / 'train.jsonl',
                                run_dir / 'soup_data' / 'train.jsonl', limit, strip_prefix='private_outputs/')
    except (ValueError, FileNotFoundError) as error:
        return {'error': f'{type(error).__name__}: {error}'}
    # Soup resolves real paths and refuses any outside its working folder. The volume mounted at
    # private_outputs is a symlink to /__modal/volumes/..., so Soup runs inside the volume's real
    # folder, and every path in soup.yaml and soup_data is relative to it.
    private = REMOTE_ROOT / 'private_outputs'
    soup_cwd = Path(os.path.realpath(private))
    relative = run_dir.relative_to(private).as_posix()
    base_ref = base
    if spec_augment and not dry_run:
        _spec_augment_base(base, run_dir / 'base_specaug')
        base_ref = f'{relative}/base_specaug'
    settings = SoupSettings(base=base_ref, data_path=f'{relative}/soup_data/train.jsonl',
                            output_dir=f'{relative}/soup', epochs=epochs, learning_rate=learning_rate,
                            batch_size=batch_size, grad_accum=grad_accum, lora_r=lora_r,
                            lora_alpha=lora_alpha, gradient_checkpointing=gradient_checkpointing,
                            save_steps=steps_per_epoch(rows, batch_size, grad_accum))
    try:
        config = write_config(settings, run_dir / 'soup.yaml')
        keep_every_checkpoint(Path(importlib.util.find_spec('soup_cli.trainer.asr').origin))
    except ValueError as error:
        return {'error': f'ValueError: {error}'}
    command = ['soup', 'train', '--config', str(run_dir / 'soup.yaml'), '--yes']
    if dry_run:
        command.append('--dry-run')  # Soup's own pre-flight: config check and a VRAM estimate
    print('running:', ' '.join(command), flush=True)
    result = subprocess.run(command, cwd=soup_cwd, check=False)
    volume.commit()
    hf_cache.commit()
    if result.returncode != 0:
        return {'error': f'soup train exited with status {result.returncode}'}
    if dry_run:
        return {'run': run_name, 'dry_run': True, 'train_rows': rows, 'config': config}
    return {'run': run_name, 'train_rows': rows, 'config': config,
            'adapters': [folder.name for folder in adapter_dirs(soup_dir)]}


@app.function(image=image, gpu='L4', cpu=4, timeout=4 * 3600, volumes=VOLUMES)
def select_remote(run_name: str, base: str, split: str, batch_size: int, max_clips: int) -> dict:
    import torch

    from tanglish_asr import whisper_eval
    from tanglish_asr.whisper_data import load_processor, prepare_model, read_split

    run_dir = REMOTE_ROOT / 'private_outputs' / 'runs' / run_name
    best_dir = run_dir / 'best_model'
    report = REMOTE_ROOT / 'private_outputs' / 'eval' / f'{run_name}_select.json'
    try:
        whisper_eval.check_output_path(REMOTE_ROOT, report)
        if best_dir.exists():
            raise ValueError(f'{best_dir} already exists; use a new run name')
        records = read_split(REMOTE_ROOT / split)
        if max_clips:
            records = records[:max_clips]
        whisper_eval.check_references(records, None)
        adapters = {folder.name: folder for folder in adapter_dirs(run_dir / 'soup')}
    except (ValueError, FileNotFoundError) as error:
        return {'error': f'{type(error).__name__}: {error}'}

    processor = load_processor(base)
    results = {}
    for name, folder in adapters.items():
        model = prepare_model(merge_adapter(base, folder))
        with torch.no_grad():
            hypotheses, capped = whisper_eval._transcribe(model, processor, records, REMOTE_ROOT, batch_size)
        scores = whisper_eval.score_split(records, hypotheses, None, capped)
        results[name] = scores
        print(json.dumps({'checkpoint': name,
                          'cleaned_wer': scores['machine_draft_all']['cleaned']['wer'],
                          'capped_outputs': scores['capped_outputs']}), flush=True)
        del model
        torch.cuda.empty_cache()

    try:
        best = pick_best({name: scores['machine_draft_all']['cleaned']['wer'] for name, scores in results.items()})
    except ValueError as error:
        return {'error': f'ValueError: {error}'}
    model = merge_adapter(base, adapters[best])
    model.save_pretrained(best_dir)
    processor.save_pretrained(best_dir)
    (best_dir / 'selected_checkpoint.json').write_text(
        json.dumps({'checkpoint': best, 'base': base, 'split': split, 'clips': len(records)}, indent=2) + '\n',
        encoding='utf-8')
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps({'run': run_name, 'base': base, 'split': split, 'best': best,
                                 'scores': results}, indent=2, allow_nan=False) + '\n')
    volume.commit()
    return {'best': best, 'cleaned_wer': {name: scores['machine_draft_all']['cleaned']['wer']
                                          for name, scores in results.items()}}


def _checked_run_name(name: str) -> str:
    if not RUN_NAME_PATTERN.fullmatch(name):
        raise SystemExit(f'run_name must match [A-Za-z0-9][A-Za-z0-9_-]*, got {name!r}')
    return name


def _checked_path(path: str) -> str:
    try:
        return remote_data_dir(path)
    except ValueError as error:
        raise SystemExit(str(error)) from error


def _checked_train_args(run_name: str, data_dir: str, smoke_train_clips: int) -> str:
    """Validate the inputs `main` and `launch` share; return the data folder as a volume path."""
    _checked_run_name(run_name)
    if smoke_train_clips < 1:
        raise SystemExit(f'smoke_train_clips must be at least 1, got {smoke_train_clips}')
    return _checked_path(data_dir)


@app.local_entrypoint()
def main(run_name: str, data_dir: str = 'private_outputs/finetune_data_v2', base: str = DEFAULT_BASE,
         epochs: int = 8, smoke: bool = False, learning_rate: float = 3e-4, lora_r: int = 32,
         lora_alpha: int = 64, batch_size: int = 4, grad_accum: int = 4, spec_augment: bool = False,
         gradient_checkpointing: bool = False, dry_run: bool = False, smoke_train_clips: int = 64) -> None:
    """Train a LoRA adapter with Soup. Checkpoints land in runs/<run_name>/soup on the volume.

    dry_run: only Soup's pre-flight (config check, VRAM estimate); nothing trains.
    spec_augment: train with SpecAugment on (Soup has no option of its own; see _spec_augment_base).
    gradient_checkpointing: leave off unless memory runs out. With a LoRA adapter on a frozen base,
        PyTorch's reentrant checkpointing can leave the encoder adapters without gradients.
    """
    data_path = _checked_train_args(run_name, data_dir, smoke_train_clips)
    summary = train_remote.remote(run_name, data_path, base, epochs, smoke, learning_rate,
                                  lora_r, lora_alpha, batch_size, grad_accum, spec_augment,
                                  gradient_checkpointing, dry_run, smoke_train_clips)
    if 'error' in summary:
        print(summary['error'])
        raise SystemExit(1)
    print(json.dumps(summary, allow_nan=False))


@app.local_entrypoint()
def launch(run_name: str, data_dir: str = 'private_outputs/finetune_data_v2', base: str = DEFAULT_BASE,
           epochs: int = 8, smoke: bool = False, learning_rate: float = 3e-4, lora_r: int = 32,
           lora_alpha: int = 64, batch_size: int = 4, grad_accum: int = 4, spec_augment: bool = False,
           gradient_checkpointing: bool = False, dry_run: bool = False, smoke_train_clips: int = 64) -> None:
    """Start the same training as `main` on the DEPLOYED app, then return at once.

    `main` runs inside this command, so the run stops if this computer sleeps, loses its connection or
    the terminal is killed. A call made on a deployed app keeps running on Modal whatever the laptop does.
    Deploy first, and again after any change to this file or to src/tanglish_asr (the deployed copy is a
    snapshot):
        modal deploy experiments/modal_soup_finetune.py
    Follow the run with `modal app logs tanglish-whisper-soup` or on the Modal dashboard.
    """
    data_path = _checked_train_args(run_name, data_dir, smoke_train_clips)
    try:
        call = modal.Function.from_name(APP_NAME, 'train_remote').spawn(
            run_name, data_path, base, epochs, smoke, learning_rate, lora_r, lora_alpha, batch_size,
            grad_accum, spec_augment, gradient_checkpointing, dry_run, smoke_train_clips)
    except modal.exception.NotFoundError as error:
        raise SystemExit(f'{APP_NAME} is not deployed. Run: modal deploy experiments/modal_soup_finetune.py') from error
    print(f'started {run_name} on Modal (call {call.object_id}); this command is done and can be closed')
    print(f'logs:  modal app logs {APP_NAME}')
    print(f'check: modal volume ls tanglish-asr runs/{run_name}/soup')


@app.local_entrypoint()
def select(run_name: str, base: str = DEFAULT_BASE,
           split: str = 'private_outputs/finetune_data_v2/val.jsonl', batch_size: int = 8,
           max_clips: int = 0) -> None:
    """Score each epoch's adapter on a split, merge the best into runs/<run_name>/best_model."""
    _checked_run_name(run_name)
    if batch_size < 1 or max_clips < 0:
        raise SystemExit('batch_size must be at least 1 and max_clips at least 0 (0 = every clip)')
    result = select_remote.remote(run_name, base, _checked_path(split), batch_size, max_clips)
    if 'error' in result:
        print(result['error'])
        raise SystemExit(1)
    print(json.dumps(result, indent=2, allow_nan=False))
