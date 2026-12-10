"""Speaker-separated train/validation splits from IndicVoices draft transcripts.

Stdlib only. Reads batch manifests that have a matching `<name>_drafts.csv`, filters
unusable clips, groups clips by speaker and recording, and writes train/val JSONL,
a split report and a blind review sheet for the validation clips.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import unicodedata
import wave
from pathlib import Path

from .common import protect_private_write, sha256
from .normalize import cleanup

MAX_DURATION_S = 30.0
VAL_SOURCES = ('holdout', 'dev')
EXCLUSION_ORDER = ('missing_audio', 'audio_issue', 'bracket_marker', 'empty_text',
                   'non_latin', 'too_long', 'bad_audio_format')
DRAFT_SUFFIX = '_drafts.csv'
BRACKETS = re.compile(r'[\[\]]')
REVIEW_FIELDS = ['clip_id', 'audio_path', 'duration_s', 'draft_text', 'corrected_text',
                 'review_status', 'reviewer', 'reviewed_at']


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def load_drafts(dataset_dir: Path, split: str = 'train') -> list[dict]:
    batches = dataset_dir / 'transcription' / 'batches'
    rows: list[dict] = []
    seen: set[str] = set()
    for manifest in sorted(batches.rglob('*.csv')):
        if manifest.name.endswith(DRAFT_SUFFIX):
            continue
        drafts = manifest.with_name(manifest.stem + DRAFT_SUFFIX)
        if not drafts.is_file():
            continue
        items = _read_csv(manifest)
        # Only batches of the requested split load, so dev and test drafts never leak into training.
        if {(item.get('split') or '').strip() for item in items} != {split}:
            continue
        manifest_rows: dict[str, dict] = {}
        for item in items:
            clip_id = item['clip_id'].strip()
            if clip_id in seen or clip_id in manifest_rows:
                raise ValueError(f'Clip {clip_id} is listed more than once ({manifest.name})')
            manifest_rows[clip_id] = item
        draft_rows: dict[str, dict] = {}
        for item in _read_csv(drafts):
            clip_id = item['clip_id'].strip()
            if clip_id in draft_rows:
                raise ValueError(f'Clip {clip_id} is listed twice in {drafts.name}')
            draft_rows[clip_id] = item
        missing = sorted(set(manifest_rows) - set(draft_rows))
        extra = sorted(set(draft_rows) - set(manifest_rows))
        if missing or extra:
            raise ValueError(f'{manifest.name} and {drafts.name} disagree; '
                             f'only in manifest: {missing}; only in drafts: {extra}')
        for clip_id, item in manifest_rows.items():
            draft = draft_rows[clip_id]
            rows.append({
                'clip_id': clip_id,
                'text': (draft.get('roman_transcript') or '').strip(),
                'audio_issue': (draft.get('audio_issue') or '').strip(),
                'audio_file': dataset_dir / (item['audio_path'] or '').strip().replace('\\', '/'),
                'duration_s': float(item['duration_s']),
                'speaker_id': item['speaker_id'].strip(),
                'recording_id': item['recording_id'].strip(),
            })
        seen.update(manifest_rows)
    return sorted(rows, key=lambda r: r['clip_id'])


def _is_speech_format(path: Path) -> bool:
    try:
        with wave.open(str(path), 'rb') as stream:
            return (stream.getnchannels(), stream.getframerate(), stream.getsampwidth()) == (1, 16000, 2)
    except (wave.Error, EOFError):
        return False


def _exclusion(row: dict) -> str | None:
    text = row['text']
    if not row['audio_file'].is_file():
        return 'missing_audio'
    if row['audio_issue'].lower() not in ('', 'none'):
        return 'audio_issue'
    if BRACKETS.search(text):
        return 'bracket_marker'
    if not cleanup(text):
        return 'empty_text'
    if any(c.isalpha() and not unicodedata.name(c, '').startswith('LATIN') for c in text):
        return 'non_latin'
    if row['duration_s'] > MAX_DURATION_S:
        return 'too_long'
    if not _is_speech_format(row['audio_file']):
        return 'bad_audio_format'
    return None


def filter_rows(rows) -> tuple[list[dict], dict[str, int]]:
    kept: list[dict] = []
    counts: dict[str, int] = {}
    for row in rows:
        reason = _exclusion(row)
        if reason is None:
            kept.append(row)
        else:
            counts[reason] = counts.get(reason, 0) + 1
    return kept, {reason: counts[reason] for reason in EXCLUSION_ORDER if reason in counts}


def split_rows(rows, val_fraction: float = 0.10, seed: int = 42) -> tuple[list[dict], list[dict]]:
    parent: dict[tuple[str, str], tuple[str, str]] = {}

    def find(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a, b):
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    for item in rows:
        union(('speaker', item['speaker_id']), ('recording', item['recording_id']))
    groups: dict[tuple[str, str], list[dict]] = {}
    for item in rows:
        groups.setdefault(find(('speaker', item['speaker_id'])), []).append(item)
    ordered = sorted(groups.values(),
                     key=lambda g: _digest(f"{seed}:{min(r['clip_id'] for r in g)}"))
    if len(ordered) < 2:
        raise ValueError('Need at least two speaker/recording groups to split')

    target = val_fraction * sum(r['duration_s'] for r in rows)
    split_at = 0
    val_seconds = 0.0
    while split_at < len(ordered) - 1 and val_seconds < target:
        val_seconds += sum(r['duration_s'] for r in ordered[split_at])
        split_at += 1
    val = [r for group in ordered[:split_at] for r in group]
    train = [r for group in ordered[split_at:] for r in group]
    if not val:
        raise ValueError('Validation split is empty; check val_fraction')
    return train, val


def _relative(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root).as_posix()


def _replace_text(path: Path, text: str) -> None:
    """Write to a temporary file beside `path`, then swap it into place in one step."""
    tmp = path.with_name(path.name + '.tmp')
    _write_text(tmp, text)
    os.replace(tmp, path)


def _write_text(path: Path, text: str) -> None:
    protect_private_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(text)


def _check_speaker_overlap(dataset_dir: Path, rows: list[dict]) -> None:
    speakers = {r['speaker_id'] for r in rows}
    for split in ('dev', 'test'):
        reserved = {item['speaker_id'].strip()
                    for item in _read_csv(dataset_dir / f'{split}_candidates.csv')}
        shared = speakers & reserved
        if shared:
            raise ValueError(f'{split} candidates share {len(shared)} speaker(s) with the kept training data')


def _check_disjoint(train: list[dict], val: list[dict], label: str = 'train and dev') -> None:
    for key in ('speaker_id', 'recording_id'):
        shared = {r[key] for r in train} & {r[key] for r in val}
        if shared:
            raise ValueError(f'{label} share {len(shared)} {key} value(s)')


def _jsonl_row(item: dict, root: Path) -> dict:
    return {'clip_id': item['clip_id'], 'audio_path': _relative(item['audio_file'], root),
            'text': item['text'], 'duration_s': item['duration_s'],
            'speaker_id': item['speaker_id'], 'recording_id': item['recording_id'],
            'reference_status': 'machine_draft'}


def _jsonl_text(rows: list[dict], root: Path) -> str:
    return ''.join(json.dumps(_jsonl_row(r, root), ensure_ascii=False, allow_nan=False) + '\n'
                   for r in rows)


def add_test_split(dataset_dir: Path, split_dir: Path, root: Path) -> dict:
    """Write test.jsonl and test_report.json into an existing train/val split folder.

    Uses the same filters as training. Refuses a test speaker or recording that is also in the
    folder's train or val split. Rerunning replaces the test files, so the split can grow as more
    test batches are drafted; train.jsonl and val.jsonl are never touched.
    """
    dataset_dir = Path(dataset_dir).resolve()
    root = Path(root).resolve()
    split_dir = Path(split_dir).resolve()
    private = (root / 'private_outputs').resolve()
    if split_dir == private or not split_dir.is_relative_to(private):
        raise ValueError('output_dir must be inside root/private_outputs/')
    used: list[dict] = []
    for name in ('train.jsonl', 'val.jsonl'):
        path = split_dir / name
        if not path.is_file():
            raise ValueError(f'{split_dir} has no {name}; build the train/val splits first')
        with path.open(encoding='utf-8') as stream:
            used.extend(json.loads(line) for line in stream if line.strip())

    test, excluded = filter_rows(load_drafts(dataset_dir, 'test'))
    if not test:
        raise ValueError('No usable test clips; draft at least one test batch first')
    _check_disjoint(used, test, 'train/val and test')
    test = sorted(test, key=lambda r: r['clip_id'])

    test_path = split_dir / 'test.jsonl'
    # Each file is written whole and then swapped in, the list first and its report last, so a rerun
    # stopped part-way never leaves a half-written list or a report describing a different list.
    _replace_text(test_path, _jsonl_text(test, root))
    report = {
        'test_clips': len(test),
        'test_excluded': excluded,
        'test_hours': round(sum(r['duration_s'] for r in test) / 3600, 4),
        'test_speakers': len({r['speaker_id'] for r in test}),
        'test_sha256': sha256(test_path),
        'reference_status': 'machine_draft',
    }
    _replace_text(split_dir / 'test_report.json',
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    return report


def build_splits(dataset_dir: Path, output_dir: Path, root: Path,
                 val_fraction: float = 0.10, seed: int = 42, val_source: str = 'holdout') -> dict:
    """Write train/val JSONL. val_source 'holdout' carves validation out of the train batches
    by speaker; 'dev' trains on every usable train clip and validates on the dev batches."""
    if val_source not in VAL_SOURCES:
        raise ValueError(f'val_source must be one of {VAL_SOURCES}, got {val_source!r}')
    dataset_dir = Path(dataset_dir).resolve()
    root = Path(root).resolve()
    output_dir = Path(output_dir).resolve()
    private = (root / 'private_outputs').resolve()
    if output_dir == private or not output_dir.is_relative_to(private):
        raise ValueError('output_dir must be inside root/private_outputs/')
    if output_dir.exists():
        raise ValueError(f'output_dir already exists: {output_dir}')

    kept, excluded = filter_rows(load_drafts(dataset_dir))
    val_excluded = None
    if val_source == 'dev':
        train = kept
        val, val_excluded = filter_rows(load_drafts(dataset_dir, 'dev'))
        if not val:
            raise ValueError('No usable dev clips for validation')
        _check_disjoint(train, val)
    else:
        train, val = split_rows(kept, val_fraction, seed)
    _check_speaker_overlap(dataset_dir, kept)
    train = sorted(train, key=lambda r: r['clip_id'])
    val = sorted(val, key=lambda r: r['clip_id'])

    output_dir.mkdir(parents=True)
    train_path = output_dir / 'train.jsonl'
    val_path = output_dir / 'val.jsonl'
    _write_text(train_path, _jsonl_text(train, root))
    _write_text(val_path, _jsonl_text(val, root))

    review_rows = [{'clip_id': r['clip_id'], 'audio_path': _relative(r['audio_file'], root),
                    'duration_s': r['duration_s'], 'draft_text': r['text'], 'corrected_text': '',
                    'review_status': 'pending', 'reviewer': '', 'reviewed_at': ''}
                   for r in sorted(val, key=lambda r: _digest(f"{seed}:{r['clip_id']}"))]
    protect_private_write(output_dir / 'val_review.csv')
    with (output_dir / 'val_review.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(review_rows)

    report = {
        'val_source': val_source,
        'kept': len(train) + len(val),
        'excluded': excluded,
        'train_clips': len(train),
        'val_clips': len(val),
        'train_hours': round(sum(r['duration_s'] for r in train) / 3600, 4),
        'val_hours': round(sum(r['duration_s'] for r in val) / 3600, 4),
        'train_speakers': len({r['speaker_id'] for r in train}),
        'val_speakers': len({r['speaker_id'] for r in val}),
        'seed': seed,
        'val_fraction': val_fraction,
        'train_sha256': sha256(train_path),
        'val_sha256': sha256(val_path),
        'reference_status': 'machine_draft',
    }
    if val_excluded is not None:
        report['val_excluded'] = val_excluded
        report['val_fraction'] = None
    _write_text(output_dir / 'split_report.json',
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Build speaker-separated IndicVoices splits.')
    parser.add_argument('--dataset_dir', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--val_fraction', type=float, default=0.10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--val_source', choices=VAL_SOURCES, default='holdout',
                        help="'holdout': 10%% of train speakers; 'dev': validate on the dev batches")
    parser.add_argument('--add_test', action='store_true',
                        help='write test.jsonl from the drafted test batches into the existing '
                             '--output_dir split folder (rerun as more batches are drafted)')
    args = parser.parse_args(argv)
    if args.add_test:
        report = add_test_split(args.dataset_dir, args.output_dir, Path.cwd())
    else:
        report = build_splits(args.dataset_dir, args.output_dir, Path.cwd(), args.val_fraction,
                              args.seed, args.val_source)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
