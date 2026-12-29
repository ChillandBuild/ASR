"""Blind listening tasks (PRD 3.4).

Two separate jobs: independent transcription (no model output at all), then comparison of two
systems whose on-screen order is randomised. The key linking items to clips and systems is kept
apart from anything a listener sees.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

from .common import protect_private_write
from .evaluate import edit_counts
from .normalize import cleanup

CHOICES = {'A', 'B', 'equal', 'both_wrong', 'unjudgeable'}
TRANSCRIPTION_COLUMNS = {'item', 'audio', 'transcript', 'unclear_or_cut', 'notes'}


def build_comparison(clips: list[dict], first: dict, second: dict, seed: int) -> tuple[list[dict], list[dict]]:
    """Task rows and the private key. `first` and `second` map clip id to that system's transcript.

    Listeners get audio renamed to audio/<item>.wav; the key records which source file that is.
    """
    ids = [clip['clip_id'] for clip in clips]
    if len(set(ids)) != len(ids) or set(first) != set(ids) or set(second) != set(ids):
        raise ValueError('both systems must cover exactly the listed clips, each listed once')
    rng = random.Random(seed)
    order = rng.sample(range(len(clips)), len(clips))
    tasks, key = [], []
    for number, index in enumerate(order, 1):
        clip, item = clips[index], f'cmp_{number:03d}'
        a_is = rng.choice(('first', 'second'))
        texts = {'first': first[clip['clip_id']], 'second': second[clip['clip_id']]}
        other = 'second' if a_is == 'first' else 'first'
        tasks.append({'item': item, 'audio': f'audio/{item}.wav', 'transcript_a': texts[a_is],
                      'transcript_b': texts[other], 'choice': '', 'notes': ''})
        key.append({'item': item, 'clip_id': clip['clip_id'], 'source_audio': clip['audio_path'], 'a_is': a_is})
    return tasks, key


def decode_ratings(filled: list[dict], key: list[dict], judge_id: str) -> list[dict]:
    """One judge's sheet back to system identity, ready for `stats.preference`. Blank rows are skipped."""
    by_item = {entry['item']: entry for entry in key}
    ratings = []
    for row in filled:
        choice = (row.get('choice') or '').strip()
        if not choice:
            continue
        if choice not in CHOICES:
            raise ValueError(f"{row['item']}: choice must be one of {sorted(CHOICES)}, got {choice!r}")
        entry = by_item[row['item']]
        if choice in ('A', 'B'):
            other = 'second' if entry['a_is'] == 'first' else 'first'
            choice = entry['a_is'] if choice == 'A' else other
        ratings.append({'clip_id': entry['clip_id'], 'judge_id': judge_id, 'choice': choice})
    return ratings


def leaks(rows: list[dict], secrets: list[str]) -> list[str]:
    """Anything in a first-pass transcription queue that could steer the listener.

    `secrets` are strings that must appear nowhere: clip ids, model names, method folder names.
    """
    found = []
    for row in rows:
        extra = set(row) - TRANSCRIPTION_COLUMNS
        if extra:
            found.append(f"{row.get('item')}: unexpected columns {sorted(extra)}")
        if (row.get('transcript') or '').strip():
            found.append(f"{row.get('item')}: transcript is prefilled")
        visible = ' '.join(str(value) for value in row.values()).lower()
        found += [f"{row.get('item')}: shows {secret!r}" for secret in secrets if secret.lower() in visible]
    return found


def annotator_agreement(a: list[dict], b: list[dict]) -> dict:
    """WER between two independent transcriptions and the items that differ."""
    second = {row['item']: cleanup(row['transcript']) for row in b}
    if {row['item'] for row in a} != set(second):
        raise ValueError('the two sheets must cover the same items')
    errors = words = 0
    differing = []
    for row in a:
        first, other = cleanup(row['transcript']), second[row['item']]
        if not first or not other:
            raise ValueError(f"{row['item']}: not transcribed by both annotators")
        counts = edit_counts(first.split(), other.split())
        errors += counts['substitutions'] + counts['deletions'] + counts['insertions']
        words += counts['reference_units']
        if first != other:
            differing.append(row['item'])
    return {'items': len(a), 'wer': errors / words, 'to_adjudicate': differing}


def write_sheet(path: Path, rows: list[dict]) -> None:
    """Write a CSV that Excel opens with Tamil intact. Refuses to overwrite filled-in work."""
    protect_private_write(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_sheet(path: Path) -> list[dict]:
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))
