"""The minimum data contract (PRD 3.5) and the split audit (PRD 3.2).

Unrecoverable metadata is written as the string 'unknown'. An empty value is a missing value, and
'unknown' never links two clips. Near-duplicate audio is not detected here: only identical hashes.
"""
from __future__ import annotations

import collections

UNKNOWN = 'unknown'
REQUIRED = {
    'audio': ('clip_id', 'source_id', 'source_revision', 'recording_id', 'session_id', 'speaker_ids',
              'start_ms', 'end_ms', 'audio_hash', 'duration_s', 'domain', 'consent_id', 'split',
              'split_version'),
    'annotation': ('clip_id', 'representation', 'transcript', 'annotator_id', 'origin',
                   'draft_model_version', 'policy_version', 'status', 'uncertainty', 'spans', 'created_at'),
    'adjudication': ('clip_id', 'source_annotation_ids', 'accepted_forms', 'rejected_forms', 'reason',
                     'adjudicator_id', 'locked_at'),
    'run': ('run_id', 'git_revision', 'config_hash', 'checkpoint_revision', 'train_manifest_hash',
            'split_hash', 'seed', 'converter_version', 'decoding_settings', 'compute_time'),
    'prediction': ('run_id', 'clip_id', 'raw_text', 'converted_text', 'cleaned_text', 'failure', 'caps',
                   'scorer_version', 'reference_version', 'error_counts'),
}
KEYS = {'audio': ('clip_id',), 'annotation': ('clip_id', 'representation', 'annotator_id'),
        'adjudication': ('clip_id',), 'run': ('run_id',), 'prediction': ('run_id', 'clip_id')}
# Fields that are legitimately empty: no uncertainty, no spans, an empty output, no failure, ...
MAY_BE_EMPTY = {'uncertainty', 'spans', 'raw_text', 'converted_text', 'cleaned_text', 'failure', 'caps',
                'rejected_forms', 'draft_model_version'}
# The permission a clip needs for the split it sits in.
USE = {'train': 'training', 'val': 'evaluation', 'dev': 'evaluation', 'test': 'evaluation',
       'external_test': 'evaluation'}


def check_records(kind: str, rows: list[dict], consent: dict[str, set] | None = None) -> list[str]:
    """Every problem found, as text. An empty list means the records pass."""
    if kind not in REQUIRED:
        raise ValueError(f'kind must be one of {sorted(REQUIRED)}, got {kind!r}')
    problems, seen = [], set()
    for number, row in enumerate(rows, 1):
        name = f"{kind} row {number} ({row.get('clip_id') or row.get('run_id') or '?'})"
        for field in REQUIRED[kind]:
            if field not in row:
                problems.append(f'{name}: missing field {field}')
            elif field not in MAY_BE_EMPTY and row[field] in (None, '', []):
                problems.append(f"{name}: empty {field}; write '{UNKNOWN}' if it cannot be recovered")
        key = tuple(row.get(field) for field in KEYS[kind])
        if key in seen:
            problems.append(f'{name}: duplicate key {key}')
        seen.add(key)
        if kind == 'audio' and consent is not None:
            use = USE.get(row.get('split'))
            if use is None:
                problems.append(f"{name}: unknown split {row.get('split')!r}")
            elif use not in consent.get(row.get('consent_id'), set()):
                problems.append(f"{name}: consent {row.get('consent_id')!r} does not permit {use}")
    return problems


def check_final_references(clip_ids: list[str], annotations: list[dict]) -> list[str]:
    """Clips that lack a locked human reference, so they may not enter a final score."""
    human = {row['clip_id'] for row in annotations
             if row.get('origin') == 'human' and row.get('status') == 'locked'}
    return [clip_id for clip_id in clip_ids if clip_id not in human]


def _links(row: dict):
    for field in ('recording_id', 'session_id', 'audio_hash'):
        value = row.get(field)
        if value and value != UNKNOWN:
            yield field, value
    for speaker in row.get('speaker_ids') or []:
        if speaker != UNKNOWN:
            yield 'speaker', speaker


def connected_groups(rows: list[dict]) -> dict[str, str]:
    """Clip id to group id. Clips sharing a speaker, recording, session or audio hash are one group.

    Overlapping segments belong to one recording, so they are covered by the recording link.
    """
    parent = {row['clip_id']: row['clip_id'] for row in rows}

    def root(clip_id: str) -> str:
        while parent[clip_id] != clip_id:
            parent[clip_id] = parent[parent[clip_id]]
            clip_id = parent[clip_id]
        return clip_id

    first: dict = {}
    for row in rows:
        for link in _links(row):
            other = first.setdefault(link, row['clip_id'])
            a, b = root(row['clip_id']), root(other)
            parent[max(a, b)] = min(a, b)
    return {clip_id: root(clip_id) for clip_id in parent}


def split_collisions(rows: list[dict]) -> list[dict]:
    """Connected groups that reach into more than one split."""
    groups = connected_groups(rows)
    members = collections.defaultdict(list)
    for row in rows:
        members[groups[row['clip_id']]].append(row)
    collisions = []
    for group, clips in sorted(members.items()):
        splits = sorted({row['split'] for row in clips})
        if len(splits) > 1:
            collisions.append({'group': group, 'splits': splits, 'clips': sorted(r['clip_id'] for r in clips)})
    return collisions
