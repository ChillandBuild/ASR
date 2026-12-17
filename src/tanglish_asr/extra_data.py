"""Add the Season 2 podcast clips to a training split, leaving validation and test untouched.

Stdlib only. The podcast folder holds one folder per episode, each with a manifest
`<episode>.csv` (clip_id, audio_path, duration_s), one or more `*.partial.jsonl` files of Roman
Tanglish drafts, and the cut 16 kHz WAV clips under `audio/`. The same filters as the IndicVoices
splits apply: a clip is dropped if its audio is missing or in the wrong format, if the drafter
marked an audio issue (`cut_start`, `cut_end`, `unclear`), or if the text is empty, bracketed
or not Latin script.

The result is a NEW split folder: the base split's train rows plus the kept podcast rows. The base
folder is never modified, and val.jsonl and test.jsonl are copied byte for byte, so scores on them
stay comparable with runs trained on the base split.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

from .common import sha256
from .indicvoices import _jsonl_row, _write_text, filter_rows

SPEAKER_ID = 'podcast_season2'   # the hosts are not labelled per clip
CUT_ISSUES = ('cut_start', 'cut_end')
COPIED_FILES = ('val.jsonl', 'val_review.csv', 'test.jsonl', 'test_report.json')


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_podcast_rows(season_dir: Path) -> list[dict]:
    """Rows in the shape `indicvoices.filter_rows` expects, one per manifest clip.

    A clip with no draft gets empty text, so the filter counts it as `empty_text`. A clip listed
    twice in manifests is an error. A clip drafted twice with different text (episode 5's tail file
    re-drafts 24 clips of its main file with different spellings) is marked `conflict`: nobody has
    said which draft is right, so `build_merged_split` leaves it out. The same draft repeated in
    two files is fine.
    """
    season_dir = Path(season_dir)
    rows: list[dict] = []
    seen: set[str] = set()
    for episode in sorted(p for p in season_dir.iterdir() if p.is_dir()):
        manifest_path = episode / f'{episode.name}.csv'
        if not manifest_path.is_file():
            continue
        drafts: dict[str, dict] = {}
        conflicts: set[str] = set()
        for draft_file in sorted(episode.glob('*.partial.jsonl')):
            for draft in _read_jsonl(draft_file):
                clip_id = draft['clip_id']
                earlier = drafts.get(clip_id)
                if earlier is not None and earlier['roman_transcript'] != draft['roman_transcript']:
                    conflicts.add(clip_id)
                drafts.setdefault(clip_id, draft)
        for item in _read_csv(manifest_path):
            clip_id = item['clip_id'].strip()
            if clip_id in seen:
                raise ValueError(f'Clip {clip_id} is listed more than once ({manifest_path.name})')
            seen.add(clip_id)
            draft = drafts.get(clip_id, {})
            rows.append({
                'clip_id': clip_id,
                'text': (draft.get('roman_transcript') or '').strip(),
                'audio_issue': (draft.get('audio_issue') or 'none').strip(),
                'audio_file': episode / item['audio_path'].strip().replace('\\', '/'),
                'duration_s': float(item['duration_s']),
                'speaker_id': SPEAKER_ID,
                'recording_id': episode.name,
                'conflict': clip_id in conflicts,
            })
    return sorted(rows, key=lambda r: r['clip_id'])


def build_merged_split(season_dir: Path, base_dir: Path, output_dir: Path, root: Path,
                       include_cut: bool = False, dry_run: bool = False) -> dict:
    """Write base train + kept podcast clips to `output_dir`; return the report."""
    root = Path(root).resolve()
    private = (root / 'private_outputs').resolve()
    base_dir = Path(base_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir == private or not output_dir.is_relative_to(private):
        raise ValueError('output_dir must be inside root/private_outputs/')
    if output_dir.exists():
        raise ValueError(f'output_dir already exists: {output_dir}')
    base_report = json.loads((base_dir / 'split_report.json').read_text(encoding='utf-8'))
    base_train = _read_jsonl(base_dir / 'train.jsonl')

    candidates = load_podcast_rows(season_dir)
    conflicting = sum(r['conflict'] for r in candidates)
    usable = [r for r in candidates if not r['conflict']]
    if include_cut:  # a clip cut mid-word still has a correct transcript of what is audible
        usable = [{**r, 'audio_issue': 'none'} if r['audio_issue'] in CUT_ISSUES else r
                  for r in usable]
    kept, excluded = filter_rows(usable)
    if conflicting:
        excluded = {'conflicting_drafts': conflicting, **excluded}
    if not kept:
        raise ValueError('No usable podcast clips')
    base_ids = {row['clip_id'] for name in ('train.jsonl', 'val.jsonl', 'test.jsonl')
                if (base_dir / name).is_file() for row in _read_jsonl(base_dir / name)}
    clash = base_ids & {r['clip_id'] for r in kept}
    if clash:
        raise ValueError(f'{len(clash)} podcast clip id(s) already exist in {base_dir.name}')

    extra = [_jsonl_row(r, root) for r in kept]
    train = sorted(base_train + extra, key=lambda r: r['clip_id'])
    seconds = sum(r['duration_s'] for r in kept)
    report = {
        **base_report,
        'kept': base_report['kept'] + len(kept),
        'train_clips': len(train),
        'train_hours': round(sum(r['duration_s'] for r in train) / 3600, 4),
        'train_speakers': len({r['speaker_id'] for r in train}),
        'base_split': base_dir.name,
        'base_train_sha256': base_report['train_sha256'],
        'extra_data': {'source': str(Path(season_dir).name), 'candidates': len(candidates),
                       'kept': len(kept), 'kept_hours': round(seconds / 3600, 4),
                       'excluded': excluded, 'include_cut': include_cut,
                       'recordings': len({r['recording_id'] for r in kept})},
    }
    if dry_run:
        return report

    output_dir.mkdir(parents=True)
    train_path = output_dir / 'train.jsonl'
    _write_text(train_path, ''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in train))
    for name in COPIED_FILES:
        if (base_dir / name).is_file():
            shutil.copyfile(base_dir / name, output_dir / name)
    report['train_sha256'] = sha256(train_path)
    _write_text(output_dir / 'split_report.json',
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Add Season 2 podcast clips to a training split.')
    parser.add_argument('--season_dir', type=Path, required=True,
                        help='folder holding one folder per episode (the one with season2_ep01 ...)')
    parser.add_argument('--base_dir', type=Path, required=True, help='existing split folder, left unchanged')
    parser.add_argument('--output_dir', type=Path, required=True, help='new split folder to create')
    parser.add_argument('--include_cut', action='store_true',
                        help='also keep clips marked cut_start or cut_end (dropped by default, as in IndicVoices)')
    parser.add_argument('--dry_run', action='store_true', help='print the report; write nothing')
    args = parser.parse_args(argv)
    report = build_merged_split(args.season_dir, args.base_dir, args.output_dir, Path.cwd(),
                                args.include_cut, args.dry_run)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
