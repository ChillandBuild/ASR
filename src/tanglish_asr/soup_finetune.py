"""Fine-tune Whisper large-v3-turbo through the Soup CLI (https://github.com/MakazhanAlpamys/Soup).

Soup is a command-line wrapper: one YAML file drives a Hugging Face `Seq2SeqTrainer`. For Whisper it
has a `task: asr` mode that trains the model on `{"audio": <path>, "text": <transcript>}` rows,
as a full fine-tune or, with `asr_lora: true`, as a LoRA adapter. Turbo (809M parameters) is far
smaller than large-v3 (1.55B) but still much bigger than whisper-small, so this module uses LoRA.
Any other Whisper checkpoint, large-v3 included, works through the `base` setting.

This module holds the parts that do not need a GPU or Soup itself:
  * converting our split JSONL (`audio_path`, `text`) into Soup's ASR rows,
  * building and writing the `soup.yaml`,
  * listing the adapter checkpoints a Soup run leaves behind,
  * merging one adapter into the base model, so our own scorer can evaluate it.
`torch`, `transformers` and `peft` are imported only inside `merge_adapter`.

Soup never sees a validation file: its only validation option is `data.val_split`, a slice carved
from the training rows. We set that to 0 and pick the best epoch ourselves, by word error rate on
`val.jsonl` (see `experiments/modal_soup_finetune.py::select`).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

SOUP_VERSION = '0.78.1'  # the release whose trainer/asr.py and config schema this module was checked against
# Soup's `main` branch has `training.save_strategy`, but no release does yet (0.78.1 refuses the key,
# found by a `soup train --dry-run` on Modal). Checkpoints per epoch come from `save_steps` instead.
DEFAULT_BASE = 'openai/whisper-large-v3-turbo'  # large-v3's encoder with a 4-layer decoder, 809M parameters
LANGUAGE = 'ta'
# Soup's default for ASR is q_proj + v_proj only. Tamil script to Roman Tanglish changes what the
# model writes, a large behaviour change, so adapt all attention and feed-forward projections.
LORA_TARGETS = ('q_proj', 'k_proj', 'v_proj', 'out_proj', 'fc1', 'fc2')
CHECKPOINT_PATTERN = re.compile(r'checkpoint-(\d+)')


def soup_row(record: dict, strip_prefix: str = '') -> dict:
    """Turn one split row into a Soup ASR row. Audio stays relative to the repo root.

    `strip_prefix` (for example 'private_outputs/') is removed from the front of the audio path, so
    it is relative to that folder instead. Soup resolves real paths, and on Modal the volume mounted
    at private_outputs is a symlink, so Soup must run inside the volume's own folder.
    """
    clip = record.get('clip_id', '<no clip_id>')
    audio = record.get('audio_path')
    if not isinstance(audio, str) or not audio.strip():
        raise ValueError(f'{clip}: missing audio_path')
    text = audio.replace(chr(92), '/')
    if text.startswith('/') or text[1:2] == ':':
        raise ValueError(f'{clip}: audio_path must be relative to the repo root, got {audio!r}')
    parts = PurePosixPath(text).parts
    if '..' in parts:
        raise ValueError(f'{clip}: audio_path must not contain ".." segments, got {audio!r}')
    transcript = record.get('text')
    if not isinstance(transcript, str) or not transcript.strip():
        raise ValueError(f'{clip}: missing text')
    relative = '/'.join(parts)
    if strip_prefix:
        if not relative.startswith(strip_prefix):
            raise ValueError(f'{clip}: audio_path must start with {strip_prefix!r}, got {audio!r}')
        relative = relative[len(strip_prefix):]
    return {'audio': relative, 'text': transcript}


def write_soup_split(source: Path, destination: Path, limit: int | None = None,
                     strip_prefix: str = '') -> int:
    """Write `source` (our JSONL) to `destination` as Soup ASR rows; return the row count."""
    rows = []
    with Path(source).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                rows.append(soup_row(json.loads(line), strip_prefix))
            if limit is not None and len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f'{source} has no rows')
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('w', encoding='utf-8', newline='\n') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    return len(rows)


@dataclass
class SoupSettings:
    """What goes into soup.yaml. Paths are relative: Soup refuses paths outside its working folder."""
    base: str
    data_path: str
    output_dir: str
    audio_dir: str = '.'
    epochs: int = 8
    learning_rate: float = 3e-4
    batch_size: int = 4
    grad_accum: int = 4          # 4 x 4 = an effective batch of 16, as in the whisper-small runs
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    targets: tuple[str, ...] = LORA_TARGETS
    gradient_checkpointing: bool = False
    warmup_ratio: float = 0.1
    seed: int = 42
    save_steps: int = 100        # use steps_per_epoch() to get one checkpoint per epoch

    def validate(self) -> None:
        if self.save_steps < 1:
            raise ValueError(f'save_steps must be at least 1, got {self.save_steps}')
        if self.epochs < 1:
            raise ValueError(f'epochs must be at least 1, got {self.epochs}')
        if not 0 < self.learning_rate < 1:
            raise ValueError(f'learning_rate must be between 0 and 1, got {self.learning_rate}')
        if self.batch_size < 1 or self.grad_accum < 1:
            raise ValueError('batch_size and grad_accum must be at least 1')
        if self.lora_r < 1:
            raise ValueError(f'lora_r must be at least 1 (0 would mean a full fine-tune), got {self.lora_r}')
        if not 0 <= self.lora_dropout < 1:
            raise ValueError(f'lora_dropout must be in [0, 1), got {self.lora_dropout}')
        if not 0 <= self.warmup_ratio < 1:
            raise ValueError(f'warmup_ratio must be in [0, 1), got {self.warmup_ratio}')
        if not self.targets:
            raise ValueError('targets must name at least one module')


def steps_per_epoch(rows: int, batch_size: int, grad_accum: int) -> int:
    """Optimizer steps in one epoch (rounded down, as the Hugging Face trainer counts them)."""
    if rows < 1 or batch_size < 1 or grad_accum < 1:
        raise ValueError('rows, batch_size and grad_accum must be at least 1')
    return max(1, -(-rows // batch_size) // grad_accum)


def build_config(settings: SoupSettings) -> dict:
    """The soup.yaml contents as a dict. Key names follow Soup's `SoupConfig` schema."""
    settings.validate()
    return {
        'base': settings.base,
        'task': 'asr',
        'backend': 'transformers',
        'data': {
            'train': settings.data_path,
            'format': 'asr',
            'audio_dir': settings.audio_dir,
            'val_split': 0,  # our own val.jsonl is scored after training, not carved from train
        },
        'training': {
            'epochs': settings.epochs,
            'lr': settings.learning_rate,
            'batch_size': settings.batch_size,
            'gradient_accumulation_steps': settings.grad_accum,
            'warmup_ratio': settings.warmup_ratio,
            'scheduler': 'cosine',
            'quantization': 'none',   # task asr refuses 4bit and 8bit
            'gradient_checkpointing': settings.gradient_checkpointing,
            'save_steps': settings.save_steps,  # about one checkpoint-N folder per epoch, to pick the best
            'seed': settings.seed,
            'asr_language': LANGUAGE,
            'asr_task': 'transcribe',
            'asr_lora': True,
            'lora': {
                'r': settings.lora_r,
                'alpha': settings.lora_alpha,
                'dropout': settings.lora_dropout,
                'target_modules': list(settings.targets),
            },
        },
        'output': settings.output_dir,
    }


def render_yaml(value, indent: int = 0) -> str:
    """Write nested dicts, lists and scalars as YAML (JSON scalars are valid YAML scalars)."""
    pad = '  ' * indent
    lines = []
    for key, item in value.items():
        if isinstance(item, dict):
            lines.append(f'{pad}{key}:')
            lines.append(render_yaml(item, indent + 1))
        elif isinstance(item, (list, tuple)):
            lines.append(f'{pad}{key}: {json.dumps(list(item))}')
        else:
            lines.append(f'{pad}{key}: {json.dumps(item, ensure_ascii=False)}')
    return '\n'.join(lines)


def write_config(settings: SoupSettings, path: Path) -> dict:
    config = build_config(settings)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(render_yaml(config) + '\n', encoding='utf-8', newline='\n')
    return config


def keep_every_checkpoint(trainer_source: Path) -> None:
    """Edit the installed soup_cli/trainer/asr.py so Soup keeps every epoch's checkpoint.

    Soup 0.78.1 hard-codes `save_total_limit=3` with no config key for it, so an 8-epoch run would
    delete epochs 1 to 5 before `select` could score them. Raises if the line is not there exactly
    once, which is what a Soup version bump would look like.
    """
    trainer_source = Path(trainer_source)
    text = trainer_source.read_text(encoding='utf-8')
    limited, unlimited = 'save_total_limit=3,', 'save_total_limit=None,'
    if text.count(unlimited) == 1 and limited not in text:
        return  # already edited: Modal can reuse a container
    if text.count(limited) != 1:
        raise ValueError(f'{trainer_source}: expected exactly one {limited!r}; did the Soup version change?')
    trainer_source.write_text(text.replace(limited, unlimited), encoding='utf-8')


def adapter_dirs(output_dir: Path) -> list[Path]:
    """Adapter folders a Soup run left, oldest epoch first.

    Soup writes `checkpoint-<step>/` every `save_steps` steps (about once per epoch, plus once at the
    last step) and saves the final adapter in the output folder itself. The final adapter equals the
    last checkpoint, so it is listed only when no checkpoint folder holds an adapter.
    """
    output_dir = Path(output_dir)
    found = []
    for folder in output_dir.iterdir() if output_dir.is_dir() else ():
        match = CHECKPOINT_PATTERN.fullmatch(folder.name)
        if match and (folder / 'adapter_config.json').is_file():
            found.append((int(match.group(1)), folder))
    if found:
        return [folder for _, folder in sorted(found)]
    if (output_dir / 'adapter_config.json').is_file():
        return [output_dir]
    raise FileNotFoundError(f'no LoRA adapter found under {output_dir}; did `soup train` finish?')


def pick_best(results: dict[str, float]) -> str:
    """Name with the lowest word error rate; the earliest wins a tie. Rejects non-finite scores."""
    if not results:
        raise ValueError('no checkpoint scores to choose from')
    for name, wer in results.items():
        if wer != wer or wer in (float('inf'), float('-inf')):
            raise ValueError(f'{name}: word error rate is not finite ({wer})')
    return min(results, key=lambda name: results[name])


def merge_adapter(base: str, adapter: Path, device: str = 'cuda'):
    """Load `base` in fp16, apply the LoRA adapter and fold it into the weights.

    Returns the plain `WhisperForConditionalGeneration`, so the existing scorer and
    `save_pretrained` treat it like any other fine-tuned Whisper.
    """
    import torch
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration

    model = WhisperForConditionalGeneration.from_pretrained(base, dtype=torch.float16)
    merged = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    return merged.to(device).eval()
