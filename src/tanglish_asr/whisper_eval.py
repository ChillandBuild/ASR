"""Whisper transcription and scoring against machine-draft and human-approved references.

Every clip reference is a machine draft unless a human approved that clip in the review sheet.
Raw scores compare texts as they are; cleaned scores apply `normalize.cleanup` to both sides.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
from datetime import datetime
from pathlib import Path

import torch
from transformers import GenerationConfig, WhisperForConditionalGeneration

from .common import sha256
from .evaluate import check_review, score_pairs, script_stats
from .normalize import cleanup
from .whisper_data import LANGUAGE, SAMPLE_RATE, TASK, load_processor, load_wav, prepare_model, read_split

MAX_NEW_TOKENS = 440
# Length cap per clip. The fastest reference across train, dev and test (2026-12-09) runs at
# 12.63 tokens per second, so 13 tokens per second plus a margin never cuts real speech; it only
# stops outputs that keep looping after the speech has ended.
TOKENS_PER_SECOND = 13
TOKEN_MARGIN = 10
REVIEW_STATUSES = frozenset({'pending', 'approved', 'rejected'})
# What generate(language=..., task=...) needs from a generation config. Checkpoints saved by old
# transformers versions (vasista22/whisper-tamil-large-v2, 4.27.4) lack them.
LANGUAGE_TOKEN_KEYS = ('lang_to_id', 'task_to_id', 'no_timestamps_token_id', 'is_multilingual')


def borrow_language_tokens(generation_config, source) -> None:
    """Copy Whisper's language/task token table from `source` into a config that lacks it.

    Only missing keys are filled. A key the model already has with a different value is an error:
    it would mean the two checkpoints number their tokens differently.
    """
    for key in LANGUAGE_TOKEN_KEYS:
        wanted = getattr(source, key, None)
        if wanted is None:
            raise ValueError(f'source generation config has no {key}')
        current = getattr(generation_config, key, None)
        if current is None:
            setattr(generation_config, key, wanted)
        elif current != wanted:
            raise ValueError(f'{key} differs between the model and the source generation config')


def token_cap(duration_s: float) -> int:
    """Most text tokens a clip of this length may produce."""
    return min(MAX_NEW_TOKENS, math.ceil(TOKENS_PER_SECOND * duration_s) + TOKEN_MARGIN)


def generate_texts(model, processor, input_features, durations) -> tuple[list[str], list[bool]]:
    """Transcribe a batch; each clip's text is cut at its own length cap.

    Returns the texts and, per clip, whether it reached its cap (a likely loop).
    Generation runs in fp16 on CUDA, as training does.
    """
    if len(durations) != input_features.shape[0]:
        raise ValueError(f'got {len(durations)} durations for a batch of {input_features.shape[0]}')
    parameter = next(model.parameters())
    features = input_features.to(device=parameter.device, dtype=parameter.dtype)
    caps = [token_cap(float(seconds)) for seconds in durations]
    fp16 = (torch.autocast('cuda', dtype=torch.float16) if parameter.device.type == 'cuda'
            else contextlib.nullcontext())
    with fp16:
        # One token past the largest cap, so a clip that ends exactly at its cap is told apart
        # from one that keeps going.
        ids = model.generate(features, language=LANGUAGE, task=TASK, max_new_tokens=max(caps) + 1)
    end_of_text = processor.tokenizer.convert_tokens_to_ids('<|endoftext|>')
    texts, capped = [], []
    for row, cap in zip(ids.tolist(), caps):
        # Whisper's special tokens (prompt, end of text, timestamps) all sit at or above end of text.
        text_ids = [token for token in row if token < end_of_text]
        capped.append(len(text_ids) > cap)
        texts.append(processor.tokenizer.decode(text_ids[:cap], skip_special_tokens=True).strip())
    return texts, capped


def load_reviews(path: Path, records: list[dict]) -> dict[str, str]:
    by_id = {record['clip_id']: record for record in records}
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    seen: set[str] = set()
    for row in rows:
        clip_id = row['clip_id']
        if clip_id in seen:
            raise ValueError(f'Duplicate review row: {clip_id}')
        seen.add(clip_id)
        if clip_id not in by_id:
            raise ValueError(f'Review row for unknown clip: {clip_id}')
        if row['review_status'] not in REVIEW_STATUSES:
            raise ValueError(f"Unknown review status for {clip_id}: {row['review_status']!r}")
        if row['draft_text'] != by_id[clip_id]['text']:
            raise ValueError(f'Stale review sheet: draft text changed for {clip_id}')
    approved = [row for row in rows if row['review_status'] == 'approved']
    for row in approved:
        try:
            stamp = datetime.fromisoformat(row['reviewed_at'])
        except ValueError as error:
            raise ValueError(f"reviewed_at for {row['clip_id']} is not an ISO timestamp: "
                             f"{row['reviewed_at']!r}") from error
        if stamp.tzinfo is None:
            raise ValueError(f"reviewed_at for {row['clip_id']} must include a timezone offset")
    check_review(approved)
    return {row['clip_id']: row['corrected_text'].strip() or row['draft_text'] for row in approved}


def check_references(records: list[dict], reviews: dict[str, str] | None) -> None:
    """Refuse references that would score as empty after cleanup, before any model is loaded."""
    for record in records:
        if not cleanup(record['text']):
            raise ValueError(f"reference for clip {record['clip_id']} is empty after cleanup")
    for clip_id, text in (reviews or {}).items():
        if not cleanup(text):
            raise ValueError(f'approved review text for clip {clip_id} is empty after cleanup')


def _score_block(pairs: list[tuple[str, str]]) -> dict:
    return {'raw': score_pairs(pairs),
            'cleaned': score_pairs([(cleanup(reference), cleanup(hypothesis))
                                    for reference, hypothesis in pairs])}


def score_split(records: list[dict], hypotheses: list[str], reviews: dict[str, str] | None = None,
                capped: list[bool] | None = None) -> dict:
    if len(records) != len(hypotheses):
        raise ValueError(f'Expected {len(records)} hypotheses, got {len(hypotheses)}')
    if capped is not None and len(capped) != len(records):
        raise ValueError(f'Expected {len(records)} capped flags, got {len(capped)}')
    all_pairs = [(record['text'], hypothesis) for record, hypothesis in zip(records, hypotheses)]
    result = {
        'clips': len(records),
        'machine_draft_all': {'reference_status': 'machine_draft', **_score_block(all_pairs)},
        'human_reviewed': None,
        'roman_compliant_fraction': (
            sum(script_stats(hypothesis)['roman_compliant'] for hypothesis in hypotheses) / len(hypotheses)
            if hypotheses else 0),
        'capped_outputs': sum(capped) if capped is not None else None,
    }
    if reviews:
        known = {record['clip_id'] for record in records}
        unknown = set(reviews) - known
        if unknown:
            raise ValueError(f'Reviews for unknown clips: {sorted(unknown)}')
        reviewed_pairs = [(reviews[record['clip_id']], hypothesis)
                          for record, hypothesis in zip(records, hypotheses)
                          if record['clip_id'] in reviews]
        result['human_reviewed'] = {'clips': len(reviewed_pairs), **_score_block(reviewed_pairs)}
    return result


def check_output_path(root: Path, output: Path) -> None:
    private = (Path(root) / 'private_outputs').resolve()
    target = Path(output).resolve()
    if not target.is_relative_to(private) or target == private:
        raise ValueError(f'output_json must be inside {private}')
    if target.exists():
        raise ValueError(f'output_json already exists: {target}')


def _transcribe(model, processor, records: list[dict], root: Path,
                batch_size: int) -> tuple[list[str], list[bool]]:
    hypotheses: list[str] = []
    capped: list[bool] = []
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        audio = [load_wav(Path(root) / record['audio_path']) for record in batch]
        features = processor.feature_extractor(audio, sampling_rate=SAMPLE_RATE,
                                               return_tensors='pt').input_features
        texts, flags = generate_texts(model, processor, features,
                                      [record['duration_s'] for record in batch])
        hypotheses.extend(texts)
        capped.extend(flags)
    return hypotheses, capped


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Transcribe a split with Whisper and score it.')
    parser.add_argument('--model', required=True, help='Hub ID or local model directory')
    parser.add_argument('--split', required=True, type=Path, help='Task 1 split JSONL')
    parser.add_argument('--output_json', required=True, type=Path)
    parser.add_argument('--review_csv', type=Path, default=None)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--revision', default=None, help='Hub commit to pin the model to')
    parser.add_argument('--generation_config_from', default=None,
                        help='Hub ID to borrow the language/task token table from (old checkpoints)')
    parser.add_argument('--max_clips', type=int, default=0, help='Score only the first N clips (0 = all)')
    args = parser.parse_args(argv)
    if args.max_clips < 0:
        raise ValueError(f'max_clips must be 0 (all) or more, got {args.max_clips}')

    root = args.root.resolve()
    check_output_path(root, args.output_json)
    records = read_split(args.split)
    if args.max_clips:
        records = records[:args.max_clips]
    split_sha256 = sha256(args.split)
    reviews = load_reviews(args.review_csv, records) if args.review_csv else None
    check_references(records, reviews)

    processor = load_processor(args.model, revision=args.revision)
    model = prepare_model(WhisperForConditionalGeneration.from_pretrained(args.model, revision=args.revision))
    if args.generation_config_from:
        borrow_language_tokens(model.generation_config,
                               GenerationConfig.from_pretrained(args.generation_config_from))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device).eval()
    with torch.no_grad():
        hypotheses, capped = _transcribe(model, processor, records, root, args.batch_size)

    scores = score_split(records, hypotheses, reviews, capped)
    payload = {
        'model': args.model,
        'revision': args.revision,
        'generation_config_from': args.generation_config_from,
        'max_clips': args.max_clips,
        'split': str(args.split),
        'split_sha256': split_sha256,
        'scores': scores,
        'predictions': [{'clip_id': record['clip_id'], 'prediction': hypothesis, 'capped': flag}
                        for record, hypothesis, flag in zip(records, hypotheses, capped)],
    }
    output = args.output_json
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:  # 'x' refuses to overwrite an earlier run
        stream.write(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
