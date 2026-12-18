"""Score every model's saved test outputs the same way and write one comparison table.

Two views, chosen per result file:
  roman: against the split's Roman references (machine drafts), for models that write Roman.
  tamil: against IndicVoices' own Tamil-script transcripts (`source_reference` in
         test_candidates.csv), for models that write Tamil script. No script conversion is done.

Every output gets the same word cap (`tolerant.cap_words`) before scoring, both sides are cleaned
with `normalize.cleanup`, and each row also reports the clips that IndicVoices itself put in its
official validation split: the test pool is mostly drawn from IndicVoices' train split, which
baselines trained on IndicVoices may have heard.

Usage (from the repo root, with src on the path):
    python -m tanglish_asr.score_baselines --split private_outputs/finetune_data_v2/test.jsonl \
        --candidates "private_outputs/Indic Voices/test_candidates.csv" \
        --roman turbo_lora=private_outputs/eval/turbo_soup_v1b_test.json \
        --tamil turbo_untuned=private_outputs/eval/turbo_untuned_test.json \
        --out private_outputs/eval/baseline_comparison
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .common import sha256
from .evaluate import score_pairs, script_stats
from .normalize import cleanup
from .tolerant import cap_words, is_spelling_variant, score_tolerant
from .whisper_data import read_split

VIEWS = ('roman', 'tamil')
HEADLINE = 'edit@0.8'
SUBSET_SPLIT = 'valid'  # IndicVoices' own validation split


def load_candidates(path: Path) -> dict[str, dict]:
    """Test candidates by clip id: IndicVoices' Tamil transcript and its official source split."""
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        rows = {row['clip_id']: row for row in csv.DictReader(stream)}
    return {clip_id: {'tamil_reference': row['source_reference'], 'source_split': row['source_split']}
            for clip_id, row in rows.items()}


def parse_result_argument(text: str) -> tuple[str, Path]:
    name, separator, path = text.partition('=')
    if not separator or not name or not path:
        raise ValueError(f'expected NAME=PATH, got {text!r}')
    return name, Path(path)


def _pairs_and_flags(records, predictions, references):
    pairs, word_capped = [], 0
    for record in records:
        text, capped = cap_words(predictions[record['clip_id']]['prediction'], record['duration_s'])
        word_capped += capped
        pairs.append((cleanup(references[record['clip_id']]), cleanup(text)))
    return pairs, word_capped


def score_result(name: str, view: str, result: dict, split_records: list[dict],
                 candidates: dict[str, dict], allow_partial: bool = False, rule=is_spelling_variant) -> dict:
    """One comparison row for one model's result JSON."""
    if view not in VIEWS:
        raise ValueError(f'view must be one of {VIEWS}, got {view!r}')
    predictions = {row['clip_id']: row for row in result['predictions']}
    if len(predictions) != len(result['predictions']):
        raise ValueError(f'{name}: duplicate clip ids in predictions')
    known = {record['clip_id'] for record in split_records}
    unknown = sorted(set(predictions) - known)
    if unknown:
        raise ValueError(f'{name}: {len(unknown)} predicted clips are not in the split, e.g. {unknown[:3]}')
    missing = known - set(predictions)
    if missing and not allow_partial:
        raise ValueError(f'{name}: {len(missing)} split clips have no prediction (use --allow_partial for a smoke run)')
    records = [record for record in split_records if record['clip_id'] in predictions]

    if view == 'roman':
        references = {record['clip_id']: record['text'] for record in records}
    else:
        absent = [record['clip_id'] for record in records if record['clip_id'] not in candidates]
        if absent:
            raise ValueError(f'{name}: {len(absent)} clips have no IndicVoices transcript, e.g. {absent[:3]}')
        references = {record['clip_id']: candidates[record['clip_id']]['tamil_reference'] for record in records}

    pairs, word_capped = _pairs_and_flags(records, predictions, references)
    plain, tolerant = score_pairs(pairs), score_tolerant(pairs, rule=rule)
    subset = [pair for pair, record in zip(pairs, records)
              if candidates.get(record['clip_id'], {}).get('source_split') == SUBSET_SPLIT]
    subset_tolerant = score_tolerant(subset, rule=rule) if subset else None
    texts = [predictions[record['clip_id']]['prediction'] for record in records]
    return {
        'name': name, 'view': view, 'model': result.get('model'), 'revision': result.get('revision'),
        'result_split': result.get('split'), 'result_split_sha256': result.get('split_sha256'),
        'clips': len(records),
        'wer': plain['wer'], 'cer': plain['cer'], 'word_errors': plain['word_errors'],
        'tolerant_wer': tolerant['tolerant'][HEADLINE]['wer'], 'tolerant': tolerant['tolerant'],
        'roman_fraction': sum(script_stats(text)['roman_compliant'] for text in texts) / len(texts),
        'token_capped': sum(bool(predictions[r['clip_id']].get('capped')) for r in records),
        'word_capped': word_capped,
        'failed_clips': sum('error' in predictions[r['clip_id']] for r in records),
        'subset_clips': len(subset),
        'subset_wer': subset_tolerant['wer'] if subset_tolerant else None,
        'subset_tolerant_wer': subset_tolerant['tolerant'][HEADLINE]['wer'] if subset_tolerant else None,
    }


def _number(value) -> str:
    return '-' if value is None else f'{value:.3f}'


def markdown_table(rows: list[dict]) -> str:
    lines = [f'| Model | View | Clips | WER | Tolerant WER ({HEADLINE}) | CER | Roman output | Capped (word / token) '
             f'| Failed | IndicVoices-valid clips | Their WER | Their tolerant WER |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for row in rows:
        lines.append(f"| {row['name']} | {row['view']} | {row['clips']} | {_number(row['wer'])} "
                     f"| {_number(row['tolerant_wer'])} | {_number(row['cer'])} | {row['roman_fraction']:.1%} "
                     f"| {row['word_capped']} / {row['token_capped']} | {row['failed_clips']} | {row['subset_clips']} "
                     f"| {_number(row['subset_wer'])} | {_number(row['subset_tolerant_wer'])} |")
    keys = list(rows[0]['tolerant']) if rows else []
    lines += ['', 'Tolerant WER at every measure and threshold (near-miss substitutions forgiven in brackets):', '',
              '| Model | ' + ' | '.join(keys) + ' |', '|---|' + '---|' * len(keys)]
    for row in rows:
        cells = [f"{row['tolerant'][k]['wer']:.3f} ({row['tolerant'][k]['near_miss_substitutions']})" for k in keys]
        lines.append(f"| {row['name']} | " + ' | '.join(cells) + ' |')
    return '\n'.join(lines) + '\n'


def main(argv: list[str] | None = None) -> list[dict]:
    parser = argparse.ArgumentParser(description='Score saved model outputs in one comparison table.')
    parser.add_argument('--split', required=True, type=Path, help='test.jsonl with Roman references')
    parser.add_argument('--candidates', required=True, type=Path, help='IndicVoices test_candidates.csv')
    parser.add_argument('--roman', action='append', default=[], metavar='NAME=PATH')
    parser.add_argument('--tamil', action='append', default=[], metavar='NAME=PATH')
    parser.add_argument('--out', required=True, type=Path, help='output path without extension (.json and .md)')
    parser.add_argument('--allow_partial', action='store_true', help='score smoke runs that cover only some clips')
    args = parser.parse_args(argv)
    if not args.roman and not args.tamil:
        parser.error('give at least one --roman or --tamil result')

    split_records = read_split(args.split)
    candidates = load_candidates(args.candidates)
    rows = []
    for view, items in (('roman', args.roman), ('tamil', args.tamil)):
        for item in items:
            name, path = parse_result_argument(item)
            result = json.loads(path.read_text(encoding='utf-8'))
            rows.append(score_result(name, view, result, split_records, candidates, args.allow_partial))
    payload = {'split': str(args.split), 'split_sha256': sha256(args.split),
               'candidates_sha256': sha256(args.candidates), 'headline': HEADLINE, 'rows': rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix('.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    table = markdown_table(rows)
    args.out.with_suffix('.md').write_text(table, encoding='utf-8')
    print(table)
    return rows


if __name__ == '__main__':
    main()
