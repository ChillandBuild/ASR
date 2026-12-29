"""Parallel labels (PRD 3.3) and the reference definition of the B0-B3 objective (PRD 5).

`preference_loss` is the plain-Python statement of the formula, on per-token log probabilities with
padding and decoder prompt tokens already removed. It computes values, not gradients: no trainer in
this repository uses it yet.
"""
from __future__ import annotations

import hashlib
import math

from .normalize import cleanup
from .translit import romanise

ERROR_TYPES = {'formalisation', 'translation', 'deletion', 'person', 'negation', 'number'}


def parallel_labels(spoken: str, changes: list[dict]) -> dict:
    """S, F, C(S) and C(F) from a spoken transcript and its recorded spoken-to-written changes."""
    formal = spoken
    for change in changes:
        if not change.get('reason', '').strip():
            raise ValueError('every spoken-to-formal change needs a reason')
        if change['spoken'] not in formal.split():
            raise ValueError(f"{change['spoken']!r} is not a word of the transcript")
        words = formal.split()
        words[words.index(change['spoken'])] = change['formal']
        formal = ' '.join(words)
    return {'S': spoken, 'F': formal, 'C(S)': romanise(spoken), 'C(F)': romanise(formal)}


def sample_reference(clip_id: str, references: list[str], epoch: int, seed: int) -> str:
    """One approved transcript per clip per epoch (B1). Repeating a form adds no weight."""
    forms = list(dict.fromkeys(references))
    if not forms:
        raise ValueError(f'{clip_id}: no approved reference')
    digest = hashlib.sha256(f'{seed}|{epoch}|{clip_id}'.encode()).digest()
    return forms[int.from_bytes(digest[:8], 'big') % len(forms)]


def preference_loss(supervised_loss: float, pairs: list[dict], *, weight: float, margin: float) -> float:
    """supervised + weight * mean(softplus(margin - (s(preferred) - s(rejected))))."""
    if weight < 0 or margin < 0:
        raise ValueError('weight and margin must not be negative')
    penalties = []
    for pair in pairs:
        if not pair['preferred'] or not pair['rejected']:
            raise ValueError('a pair needs token log probabilities for both transcripts')
        gap = (sum(pair['preferred']) / len(pair['preferred'])
               - sum(pair['rejected']) / len(pair['rejected']))
        x = margin - gap
        penalties.append(max(x, 0.0) + math.log1p(math.exp(-abs(x))))
    if not penalties or not weight:
        return supervised_loss
    return supervised_loss + weight * sum(penalties) / len(penalties)


def check_pair(pair: dict) -> list[str]:
    """Why a preference pair may not be used. Empty means usable."""
    problems = []
    if pair.get('split') != 'train':
        problems.append('pairs come from training audio only')
    for field in ('reviewer', 'justification'):
        if not str(pair.get(field, '')).strip():
            problems.append(f'missing {field}')
    if pair.get('error_type') not in ERROR_TYPES:
        problems.append(f'error_type must be one of {sorted(ERROR_TYPES)}')
    if cleanup(pair.get('preferred', '')) == cleanup(pair.get('rejected', '')):
        problems.append('preferred and rejected are the same text')
    return problems
