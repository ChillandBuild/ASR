"""Whisper training data and model setup for Tanglish fine-tuning.

Turns Task 1 JSONL rows into Whisper training items: log-Mel features from 16 kHz mono
WAV audio and label ids that follow the fixed `ta` / `transcribe` / no-timestamps prompt.
"""
from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import WhisperProcessor
from transformers.models.whisper.modeling_whisper import (WhisperAttention, WhisperDecoder,
                                                          WhisperDecoderLayer, WhisperEncoder,
                                                          WhisperEncoderLayer)

LANGUAGE = 'ta'
TASK = 'transcribe'
START_TOKEN = 50258
MAX_LABEL_TOKENS = 448
SAMPLE_RATE = 16000
IGNORE_INDEX = -100


def read_split(path: Path) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), 'rb') as stream:
        if stream.getframerate() != SAMPLE_RATE:
            raise ValueError(f'{path}: expected {SAMPLE_RATE} Hz, got {stream.getframerate()}')
        if stream.getnchannels() != 1:
            raise ValueError(f'{path}: expected mono, got {stream.getnchannels()} channels')
        if stream.getsampwidth() != 2:
            raise ValueError(f'{path}: expected 16-bit PCM, got {8 * stream.getsampwidth()}-bit')
        frames = stream.readframes(stream.getnframes())
    pcm = np.frombuffer(frames, dtype='<i2')
    return pcm.astype(np.float32) / np.float32(32768.0)


class SpeechDataset(Dataset):
    def __init__(self, records: list[dict], root: Path, feature_extractor,
                 encode: Callable[[str], list[int]]):
        self.records = records
        self.root = Path(root)
        self.feature_extractor = feature_extractor
        self.encode = encode

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        clip_id = record['clip_id']
        audio = load_wav(self.root / record['audio_path'])
        features = self.feature_extractor(audio, sampling_rate=SAMPLE_RATE,
                                          return_tensors='pt').input_features[0]
        ids = self.encode(record['text'])
        if not ids or ids[0] != START_TOKEN:
            raise ValueError(f'{clip_id}: encoder output does not start with the start token')
        labels = list(ids[1:])
        if len(labels) > MAX_LABEL_TOKENS:
            raise ValueError(f'{clip_id}: {len(labels)} label tokens exceed {MAX_LABEL_TOKENS}')
        return {'input_features': features, 'labels': labels, 'clip_id': clip_id}


def collate(items: list[dict]) -> dict:
    features = torch.stack([item['input_features'] for item in items])
    width = max(len(item['labels']) for item in items)
    labels = torch.full((len(items), width), IGNORE_INDEX, dtype=torch.long)
    for row, item in enumerate(items):
        labels[row, :len(item['labels'])] = torch.tensor(item['labels'], dtype=torch.long)
    return {'input_features': features, 'labels': labels}


def load_processor(model_id: str, revision: str | None = None) -> WhisperProcessor:
    processor = WhisperProcessor.from_pretrained(model_id, revision=revision)
    processor.tokenizer.set_prefix_tokens(language=LANGUAGE, task=TASK, predict_timestamps=False)
    return processor


def prepare_model(model):
    for module in (model.model.encoder.conv1, model.model.encoder.conv2):
        for parameter in module.parameters():
            parameter.requires_grad = False
    generation = model.generation_config
    generation.language = LANGUAGE
    generation.task = TASK
    generation.forced_decoder_ids = None
    generation.suppress_tokens = []
    return model


# SpecAugment: during training only, blank out short stretches of time (10 frames, about 0.1 s)
# and narrow bands of the 80 mel channels. Whisper reads these from its config at run time.
SPEC_AUGMENT = {'mask_time_prob': 0.05, 'mask_time_length': 10,
                'mask_feature_prob': 0.05, 'mask_feature_length': 10}


def regularize(model, spec_augment: bool, dropout: float):
    """Turn SpecAugment on or off and set one dropout rate everywhere in a Whisper model.

    Both act only in training mode; transcription (eval mode) is unaffected. Whisper copies dropout
    rates into each layer when the model is built, so the layers are updated directly as well as
    the config, which is what gets saved with the checkpoint.

    Caution: Whisper was pretrained without dropout. Measured on 8 real training clips
    (2026-12-09), dropout 0.1 raised whisper-tiny's training loss from 4.6 to 10.7, close to
    random guessing, and a whisper-small smoke run went from 3.4 to 8.6. SpecAugment alone raised
    it only to 5.2. Prefer SpecAugment with dropout 0.
    """
    if not 0 <= dropout < 1:
        raise ValueError(f'dropout must be in [0, 1), got {dropout}')
    config = model.config
    config.apply_spec_augment = bool(spec_augment)
    if spec_augment:
        for key, value in SPEC_AUGMENT.items():
            setattr(config, key, value)
    config.dropout = config.attention_dropout = config.activation_dropout = dropout
    for module in model.modules():
        if isinstance(module, WhisperAttention):
            module.dropout = dropout
        elif isinstance(module, (WhisperEncoderLayer, WhisperDecoderLayer)):
            module.dropout = dropout
            module.activation_dropout = dropout
        elif isinstance(module, (WhisperEncoder, WhisperDecoder)):
            module.dropout = dropout
    return model
