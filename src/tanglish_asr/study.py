"""Commands over stored predictions. No model is run.

    python -m tanglish_asr.study convert --result tamil.json --out roman.json
    python -m tanglish_asr.study compare --split test.jsonl --a a.json --b b.json --out report.json
    python -m tanglish_asr.study predictions --split test.jsonl --result a.json --run_id R \
        --reference_version V --out rows.jsonl
    python -m tanglish_asr.study audit --records audio.jsonl --consent consent.json
    python -m tanglish_asr.study agreement --a annotator_A.csv --b annotator_B.csv --out report.json
    python -m tanglish_asr.study tasks --split test.jsonl --a a.json --b b.json --subset key.csv \\
        --out_dir listen/ --key comparison_key.csv

`compare` scores the references held in the split. They are only as good as their annotators.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from .common import protect_private_write
from .data_contract import check_records, split_collisions
from .evaluate import edit_counts, score_pairs
from .listening import annotator_agreement, build_comparison, read_sheet, write_sheet
from .normalize import cleanup
from .stats import DRAWS, paired_bootstrap
from .tolerant import cap_words
from .translit import VERSION, romanise
from .whisper_data import read_split

SCORER_VERSION = 'study-v1: cleanup, 6 words/s + 10 cap'


def convert_result(result: dict) -> dict:
    """A copy of a result file with each prediction romanised and the model's own text kept."""
    predictions = [{**row, 'raw_prediction': row['prediction'], 'prediction': romanise(row['prediction'])}
                   for row in result['predictions']]
    return {**result, 'predictions': predictions, 'output_script': 'roman', 'converter_version': VERSION}


def _indexed(result: dict, split: list[dict]) -> dict:
    rows = {row['clip_id']: row for row in result['predictions']}
    if len(rows) != len(result['predictions']) or set(rows) != {record['clip_id'] for record in split}:
        raise ValueError('predictions must cover every split clip exactly once, and nothing else')
    return rows


def prediction_rows(result: dict, split: list[dict], run_id: str, reference_version: str) -> list[dict]:
    """One data-contract prediction record per clip (PRD 3.5)."""
    indexed = _indexed(result, split)
    rows = []
    for record in split:
        source = indexed[record['clip_id']]
        text, capped = cap_words(source['prediction'], record['duration_s'])
        cleaned = cleanup(text)
        rows.append({
            'run_id': run_id, 'clip_id': record['clip_id'],
            'raw_text': source.get('raw_prediction', source['prediction']),
            'converted_text': source['prediction'], 'cleaned_text': cleaned,
            'failure': source.get('error'),
            'caps': {'word': capped, 'token': bool(source.get('capped'))},
            'scorer_version': SCORER_VERSION, 'reference_version': reference_version,
            'error_counts': edit_counts(cleanup(record['text']).split(), cleaned.split()),
        })
    return rows


def compare(a: dict, b: dict, split: list[dict], draws: int = DRAWS, seed: int = 42) -> dict:
    """Strict scores for two systems and their WER difference, resampled by speaker."""
    report, counts = {}, {}
    groups = {record['clip_id']: record.get('speaker_id') or record['clip_id'] for record in split}
    for name, result in (('a', a), ('b', b)):
        rows = prediction_rows(result, split, name, 'split')
        pairs = [(cleanup(record['text']), row['cleaned_text']) for record, row in zip(split, rows)]
        report[name] = {'model': result.get('model'), **score_pairs(pairs),
                        'word_capped': sum(row['caps']['word'] for row in rows),
                        'failed_clips': sum(row['failure'] is not None for row in rows)}
        counts[name] = {row['clip_id']: (sum(row['error_counts'][k] for k in
                                             ('substitutions', 'deletions', 'insertions')),
                                         row['error_counts']['reference_units']) for row in rows}
    report['paired'] = paired_bootstrap(counts['a'], counts['b'], groups, draws=draws, seed=seed)
    return report


def write_tasks(split: list[dict], a: dict, b: dict, subset: list[dict], out_dir: Path, key_path: Path,
                seed: int) -> None:
    """Blind comparison sheet and renamed audio in `out_dir`; the key stays outside that folder."""
    if key_path.resolve().is_relative_to(out_dir.resolve()):
        raise ValueError('the key must not be inside the folder given to listeners')
    records = {record['clip_id']: record for record in split}
    clips = [records[row['clip_id']] for row in subset]
    texts = []
    for result in (a, b):
        rows = {row['clip_id']: row for row in prediction_rows(result, split, 'run', 'split')}
        # cleaned text: punctuation and case must not give a system away
        texts.append({clip['clip_id']: rows[clip['clip_id']]['cleaned_text'] for clip in clips})
    tasks, key = build_comparison(clips, *texts, seed=seed)
    write_sheet(out_dir / 'comparison.csv', tasks)
    (out_dir / 'audio').mkdir(exist_ok=True)
    for task, entry in zip(tasks, key):
        shutil.copyfile(entry['source_audio'], out_dir / task['audio'])
    write_sheet(key_path, key)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def _write_new(path: Path, text: str) -> None:
    protect_private_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:  # never overwrite an earlier result
        stream.write(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    for name, required in (('convert', ('result', 'out')), ('compare', ('split', 'a', 'b', 'out')),
                           ('predictions', ('split', 'result', 'out')), ('audit', ('records',)),
                           ('agreement', ('a', 'b', 'out')),
                           ('tasks', ('split', 'a', 'b', 'subset', 'out_dir', 'key'))):
        command = commands.add_parser(name)
        for option in required:
            command.add_argument(f'--{option}', required=True, type=Path)
        if name == 'predictions':
            command.add_argument('--run_id', required=True)
            command.add_argument('--reference_version', required=True)
        if name == 'tasks':
            command.add_argument('--seed', type=int, default=11)
        if name == 'audit':
            command.add_argument('--consent', type=Path, help='JSON: consent id to permitted uses')
    args = parser.parse_args(argv)

    if args.command == 'convert':
        _write_new(args.out, json.dumps(convert_result(_read_json(args.result)), ensure_ascii=False, indent=2))
    elif args.command == 'compare':
        report = compare(_read_json(args.a), _read_json(args.b), read_split(args.split))
        _write_new(args.out, json.dumps(report, ensure_ascii=False, indent=2))
        paired = report['paired']
        print(f"a WER {report['a']['wer']:.4f}  b WER {report['b']['wer']:.4f}  a-b "
              f"{paired['difference']:.4f} [{paired['low']:.4f}, {paired['high']:.4f}]")
    elif args.command == 'predictions':
        rows = prediction_rows(_read_json(args.result), read_split(args.split), args.run_id,
                               args.reference_version)
        _write_new(args.out, ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    elif args.command == 'agreement':
        report = annotator_agreement(read_sheet(args.a), read_sheet(args.b))
        _write_new(args.out, json.dumps(report, ensure_ascii=False, indent=2))
    elif args.command == 'tasks':
        write_tasks(read_split(args.split), _read_json(args.a), _read_json(args.b), read_sheet(args.subset),
                    args.out_dir, args.key, args.seed)
    else:
        records = read_split(args.records)
        consent = None
        if args.consent:
            consent = {key: set(uses) for key, uses in _read_json(args.consent).items()}
        problems = check_records('audio', records, consent)
        collisions = split_collisions(records) if not problems else []
        print(json.dumps({'problems': problems, 'split_collisions': collisions}, ensure_ascii=False, indent=2))
        return 1 if problems or collisions else 0
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
