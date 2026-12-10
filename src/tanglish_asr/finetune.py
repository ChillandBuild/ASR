"""Resumable full fine-tuning of Whisper small on Tanglish splits.

Runs on a Modal T4 (see experiments/modal_finetune.py). The defaults, batch 4 x 4 accumulation steps
(an effective batch of 16), fit whisper-small in the T4's 16 GB.

Each completed epoch commits in this order: best checkpoint (when WER improves), metrics line,
then `last/training_state.pt` written through a temporary file. The state file is the commit
point: a crash before it replays the epoch on resume, and metrics lines past it are dropped.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import transformers
from torch.utils.data import DataLoader
from transformers import WhisperForConditionalGeneration, get_linear_schedule_with_warmup

from .common import sha256
from .evaluate import score_pairs
from .normalize import cleanup
from .whisper_data import SpeechDataset, collate, load_processor, prepare_model, read_split, regularize
from .whisper_eval import generate_texts

MODEL_ID = 'openai/whisper-small'
# Exact Hub snapshot of the base model (commit of 2024-02-29), so every run starts from the same weights
# and tokenizer even if the Hub repo changes. Part of the resume identity.
MODEL_REVISION = '973afd24965f72e36ca33b3055d56a652f456b4d'
MAX_GRAD_NORM = 1.0


def accumulation_divisor(step: int, total: int, grad_accum: int) -> int:
    """How many batches share the optimizer update that batch `step` (1-based) belongs to.

    Every update averages over its own group: the last group of an epoch can be shorter than
    grad_accum, and dividing it by grad_accum would make that update too weak.
    """
    full_groups_end = total - total % grad_accum
    return grad_accum if step <= full_groups_end else total - full_groups_end


@dataclass
class TrainConfig:
    root: Path
    data_dir: Path
    output_dir: Path
    epochs: int = 8
    batch_size: int = 4
    grad_accum: int = 4
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    warmup_fraction: float = 0.1
    patience: int = 3
    spec_augment: bool = False
    dropout: float = 0.0
    seed: int = 42
    num_workers: int = 0
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    resume: bool = False


@dataclass
class Components:
    model: Any
    feature_extractor: Any
    encode: Callable[[str], list[int]]
    # (model, input_features, clip durations in seconds) -> (texts, reached-length-cap flags)
    transcribe: Callable[[Any, torch.Tensor, list[float]], tuple[list[str], list[bool]]]
    save: Callable[[Path], None]


def load_components(model_id: str) -> Components:
    model = WhisperForConditionalGeneration.from_pretrained(model_id, revision=MODEL_REVISION)
    processor = load_processor(model_id, revision=MODEL_REVISION)

    def save(path: Path) -> None:
        model.save_pretrained(path)
        processor.save_pretrained(path)

    return Components(
        model=model,
        feature_extractor=processor.feature_extractor,
        encode=lambda text: processor.tokenizer(text).input_ids,
        transcribe=lambda network, features, durations: generate_texts(network, processor, features,
                                                                       durations),
        save=save,
    )


def _autocast(device: torch.device):
    if device.type == 'cuda':
        return torch.autocast('cuda', dtype=torch.float16)
    return contextlib.nullcontext()


def _output_dir(config: TrainConfig, root: Path) -> Path:
    private = (root / 'private_outputs').resolve()
    target = (root / config.output_dir).resolve()
    if target == private or not target.is_relative_to(private):
        raise ValueError(f'output_dir must be inside {private}, got {target}')
    return target


def _write_json_file(path: Path, value: dict) -> None:
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                   encoding='utf-8')
    os.replace(tmp, path)


def _identity(config: TrainConfig, train_sha: str, val_sha: str) -> dict:
    return {'model_id': MODEL_ID, 'model_revision': MODEL_REVISION,
            'train_sha256': train_sha, 'val_sha256': val_sha,
            'batch_size': config.batch_size, 'grad_accum': config.grad_accum,
            'learning_rate': config.learning_rate, 'seed': config.seed,
            'epochs': config.epochs, 'warmup_fraction': config.warmup_fraction,
            'weight_decay': config.weight_decay,
            'spec_augment': config.spec_augment, 'dropout': config.dropout,
            'max_train_samples': config.max_train_samples,
            'max_val_samples': config.max_val_samples}


def _recover_best(out: Path) -> None:
    # A crash between the two renames in _save_best leaves the previous best under best_model.old.
    previous, best = out / 'best_model.old', out / 'best_model'
    if previous.exists() and not best.exists():
        os.replace(previous, best)


def _save_best(out: Path, save: Callable[[Path], None]) -> None:
    # Stage the checkpoint, then swap it in so a preempted save never corrupts the previous best.
    best, staging, previous = out / 'best_model', out / 'best_model.tmp', out / 'best_model.old'
    _recover_best(out)
    if staging.exists():
        shutil.rmtree(staging)
    save(staging)
    if previous.exists():
        shutil.rmtree(previous)
    if best.exists():
        os.replace(best, previous)
    os.replace(staging, best)
    if previous.exists():
        shutil.rmtree(previous)


def _config_record(config: TrainConfig) -> dict:
    return {key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(config).items()}


def _trim_metrics(path: Path, keep_through_epoch: int) -> None:
    if not path.is_file():
        return
    lines = [line for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    kept = []
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise
            break  # a torn last line from an interrupted append; the epoch it recorded replays
        if row['epoch'] <= keep_through_epoch:
            kept.append(line)
    if len(kept) == len(lines):
        return
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(''.join(line + '\n' for line in kept), encoding='utf-8')
    os.replace(tmp, path)


def _has_progress(out: Path) -> bool:
    if (out / 'run_config.json').is_file() or (out / 'last' / 'training_state.pt').is_file():
        return True
    metrics = out / 'metrics.jsonl'
    return metrics.is_file() and any(
        line.strip() for line in metrics.read_text(encoding='utf-8').splitlines())


def _check_identity(out: Path, identity: dict) -> None:
    run_config_path = out / 'run_config.json'
    if not run_config_path.is_file():
        raise ValueError(f'cannot resume {out}: run_config.json is missing')
    saved = json.loads(run_config_path.read_text(encoding='utf-8'))
    for key, value in identity.items():
        saved_value = saved[key] if key in saved else saved['config'].get(key)
        if saved_value != value:
            raise ValueError(f'cannot resume {out}: {key} changed from {saved_value!r} to {value!r}')


def _restore(out: Path, model, optimizer, scheduler, scaler) -> dict | None:
    _recover_best(out)
    state_path = out / 'last' / 'training_state.pt'
    state = None
    if state_path.is_file():
        state = torch.load(state_path, map_location='cpu', weights_only=False)
    _trim_metrics(out / 'metrics.jsonl', state['epoch'] if state else 0)
    if state is None:
        return None
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    if scaler is not None and state['scaler'] is not None:
        scaler.load_state_dict(state['scaler'])
    return state


def _train_epoch(model, loader, optimizer, scheduler, scaler, device, grad_accum, epoch) -> float:
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    total = len(loader)
    losses: list[float] = []
    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(loader, 1):
        with _autocast(device):
            loss = model(input_features=batch['input_features'].to(device),
                         labels=batch['labels'].to(device)).loss
        value = float(loss.detach())
        if not math.isfinite(value):
            raise RuntimeError(f'non-finite training loss {value} at epoch {epoch}, batch {step}')
        losses.append(value)
        scaled = loss / accumulation_divisor(step, total, grad_accum)
        if scaler is not None:
            scaler.scale(scaled).backward()
        else:
            scaled.backward()
        if step % grad_accum == 0 or step == total:
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, MAX_GRAD_NORM)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
    return sum(losses) / len(losses)


def _validate(model, loader, transcribe, records, device, epoch) -> tuple[float, float, float, int]:
    model.eval()
    losses: list[float] = []
    pairs: list[tuple[str, str]] = []
    capped = 0
    offset = 0
    with torch.no_grad():
        for batch in loader:
            features = batch['input_features']
            with _autocast(device):
                loss = model(input_features=features.to(device),
                             labels=batch['labels'].to(device)).loss
            value = float(loss)
            if not math.isfinite(value):
                raise RuntimeError(f'non-finite validation loss {value} at epoch {epoch}')
            losses.append(value)
            batch_records = records[offset:offset + features.shape[0]]
            hypotheses, flags = transcribe(model, features, [r['duration_s'] for r in batch_records])
            if len(hypotheses) != len(batch_records):
                raise RuntimeError(f'expected {len(batch_records)} transcripts, got {len(hypotheses)}')
            for record, hypothesis in zip(batch_records, hypotheses):
                pairs.append((cleanup(record['text']), cleanup(hypothesis)))
            capped += sum(flags)
            offset += len(hypotheses)
    scores = score_pairs(pairs)
    return sum(losses) / len(losses), scores['wer'], scores['cer'], capped


def _load_records(path: Path, limit: int | None) -> list[dict]:
    records = read_split(path)
    return records[:limit] if limit is not None else records


def train(config: TrainConfig, components: Components | None = None,
          on_checkpoint: Callable[[], None] = lambda: None) -> dict:
    if config.epochs < 1:
        raise ValueError('epochs must be at least 1')
    if not 0 <= config.dropout < 1:
        raise ValueError(f'dropout must be in [0, 1), got {config.dropout}')
    root = Path(config.root).resolve()
    out = _output_dir(config, root)
    if out.exists() and not config.resume:
        raise ValueError(f'output_dir already exists: {out}; pass resume=True to continue it')

    data_dir = root / config.data_dir
    train_path = data_dir / 'train.jsonl'
    val_path = data_dir / 'val.jsonl'
    identity = _identity(config, sha256(train_path), sha256(val_path))
    fresh = not out.exists() or not _has_progress(out)
    if not fresh:
        _check_identity(out, identity)

    if components is None:
        components = load_components(MODEL_ID)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = regularize(prepare_model(components.model), config.spec_augment, config.dropout).to(device)

    train_records = _load_records(train_path, config.max_train_samples)
    val_records = _load_records(val_path, config.max_val_samples)
    if not train_records or not val_records:
        raise ValueError('train and val splits must each contain at least one record')
    for split_name, records in (('train', train_records), ('val', val_records)):
        for record in records:
            if not cleanup(record['text']):
                raise ValueError(f"{split_name} clip {record.get('clip_id')!r} has no text "
                                 'after cleanup')
    train_set = SpeechDataset(train_records, root, components.feature_extractor, components.encode)
    val_set = SpeechDataset(val_records, root, components.feature_extractor, components.encode)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=config.learning_rate, weight_decay=config.weight_decay)
    steps_per_epoch = math.ceil(math.ceil(len(train_records) / config.batch_size) / config.grad_accum)
    total_steps = config.epochs * steps_per_epoch
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(config.warmup_fraction * total_steps),
        num_training_steps=total_steps)
    scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None

    state = None
    if fresh:
        out.mkdir(parents=True, exist_ok=True)
        (out / 'last').mkdir(exist_ok=True)
        _write_json_file(out / 'run_config.json', {
            'config': _config_record(config),
            'model_id': MODEL_ID,
            'model_revision': MODEL_REVISION,
            'model_commit': getattr(model.config, '_commit_hash', None),
            'train_sha256': identity['train_sha256'],
            'val_sha256': identity['val_sha256'],
            'torch_version': torch.__version__,
            'transformers_version': transformers.__version__,
        })
    else:
        state = _restore(out, model, optimizer, scheduler, scaler)

    done = state['epoch'] if state else 0
    best_wer = state['best_wer'] if state else math.inf
    best_epoch = state['best_epoch'] if state else None
    stale = state['stale'] if state else 0
    if state is not None and state['finished']:
        return {'epochs_run': done, 'best_val_wer': best_wer, 'best_epoch': best_epoch}

    val_loader = DataLoader(val_set, batch_size=config.batch_size, shuffle=False,
                            collate_fn=collate, num_workers=config.num_workers)
    for epoch in range(done + 1, config.epochs + 1):
        started = time.monotonic()
        torch.manual_seed(config.seed + epoch)
        # SpecAugment draws its masks from numpy's global generator, so seed it too.
        np.random.seed(config.seed + epoch)
        random.seed(config.seed + epoch)
        generator = torch.Generator().manual_seed(config.seed + epoch)
        train_loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=True,
                                  generator=generator, collate_fn=collate,
                                  num_workers=config.num_workers, drop_last=False)

        train_loss = _train_epoch(model, train_loader, optimizer, scheduler, scaler, device,
                                  config.grad_accum, epoch)
        learning_rate = scheduler.get_last_lr()[0]
        val_loss, val_wer, val_cer, capped = _validate(model, val_loader, components.transcribe,
                                               val_records, device, epoch)
        if val_wer < best_wer:
            best_wer, best_epoch, stale = val_wer, epoch, 0
            _save_best(out, components.save)
        else:
            stale += 1
        finished = epoch >= config.epochs or stale >= config.patience

        row = {'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss,
               'val_wer': val_wer, 'val_cer': val_cer, 'capped_outputs': capped,
               'learning_rate': learning_rate,
               'seconds': round(time.monotonic() - started, 3)}
        line = json.dumps(row, ensure_ascii=False, allow_nan=False)
        with (out / 'metrics.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(line + '\n')
        print(line, flush=True)

        state = {
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'scaler': scaler.state_dict() if scaler is not None else None,
            'epoch': epoch,
            'best_wer': best_wer,
            'best_epoch': best_epoch,
            'stale': stale,
            'finished': finished,
        }
        tmp = out / 'last' / 'training_state.pt.tmp'
        torch.save(state, tmp)
        os.replace(tmp, out / 'last' / 'training_state.pt')
        done = epoch
        on_checkpoint()
        if finished:
            break

    return {'epochs_run': done, 'best_val_wer': best_wer, 'best_epoch': best_epoch}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Resumable Whisper small fine-tuning.')
    parser.add_argument('--data_dir', required=True, type=Path)
    parser.add_argument('--output_dir', required=True, type=Path,
                        help='Must be inside private_outputs/ under the current directory')
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--grad_accum', type=int, default=4)
    parser.add_argument('--learning_rate', type=float, default=1e-5)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--warmup_fraction', type=float, default=0.1)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--spec_augment', action='store_true',
                        help='randomly mask short time spans and mel bands of the training audio')
    parser.add_argument('--dropout', type=float, default=0.0,
                        help='dropout rate for every layer during training, in [0, 1). Whisper was '
                             'pretrained without dropout and 0.1 badly hurt it; keep 0 unless '
                             'testing a small value')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--max_train_samples', type=int, default=None)
    parser.add_argument('--max_val_samples', type=int, default=None)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)

    config = TrainConfig(
        root=Path.cwd(), data_dir=args.data_dir, output_dir=args.output_dir,
        epochs=args.epochs, batch_size=args.batch_size, grad_accum=args.grad_accum,
        learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        warmup_fraction=args.warmup_fraction, patience=args.patience,
        spec_augment=args.spec_augment, dropout=args.dropout, seed=args.seed,
        num_workers=args.num_workers, max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples, resume=args.resume)
    print(json.dumps(train(config), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
