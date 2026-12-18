"""Spelling-tolerant WER and a model-agnostic length cap.

Roman Tanglish has no standard spelling, so a word written 'panrom' where the reference says
'pandrom' is counted as a substitution by plain WER even though the word was heard correctly.
Spelling-tolerant WER aligns the two texts word by word exactly as plain WER does
(`evaluate.edit_counts`), then forgives a substitution when the two words are close spellings.
Deletions and insertions are never forgiven.

Callers pass texts that are already cleaned (`normalize.cleanup`), the same as the cleaned
scores in `whisper_eval`.
"""
from __future__ import annotations

import math
from difflib import SequenceMatcher
from typing import Callable

# Length cap per clip, in words, for every model alike (Whisper's own cap counts Whisper tokens, so
# it cannot be applied to Bodhan or IndicConformer). The fastest Roman reference across 8,087
# drafted clips (train batches and test candidates, measured 2026-12-18 after cleanup) runs at
# 5.55 words per second, so 6 words per second plus a margin never cuts real speech; it only stops
# outputs that keep looping after the speech has ended.
WORDS_PER_SECOND = 6
WORD_MARGIN = 10
DEFAULT_THRESHOLDS = (0.7, 0.8, 0.9)
MEASURES = ('edit', 'difflib')


def word_cap(duration_s: float) -> int:
    """Most words a clip of this length may produce."""
    if duration_s <= 0:
        raise ValueError(f'duration must be positive, got {duration_s}')
    return math.ceil(WORDS_PER_SECOND * duration_s) + WORD_MARGIN


def cap_words(text: str, duration_s: float) -> tuple[str, bool]:
    """Cut a transcript at its clip's word cap. Returns the text and whether it was cut."""
    words = text.split()
    cap = word_cap(duration_s)
    if len(words) <= cap:
        return text, False
    return ' '.join(words[:cap]), True


def align(reference: list[str], hypothesis: list[str]) -> list[tuple[str, str | None, str | None]]:
    """Word alignment as (operation, reference word, hypothesis word) triples.

    Operations are 'equal', 'substitute', 'delete' and 'insert'. Ties are broken exactly as
    `evaluate.edit_counts` breaks them (diagonal, then deletion, then insertion), so the counts
    from this alignment always equal that function's counts.
    """
    rows, cols = len(reference), len(hypothesis)
    cost = [[0] * (cols + 1) for _ in range(rows + 1)]
    move = [[''] * (cols + 1) for _ in range(rows + 1)]
    for j in range(1, cols + 1):
        cost[0][j], move[0][j] = j, 'insert'
    for i in range(1, rows + 1):
        cost[i][0], move[i][0] = i, 'delete'
        for j in range(1, cols + 1):
            same = reference[i - 1] == hypothesis[j - 1]
            options = ((cost[i - 1][j - 1] + (not same), 'equal' if same else 'substitute'),
                       (cost[i - 1][j] + 1, 'delete'),
                       (cost[i][j - 1] + 1, 'insert'))
            cost[i][j], move[i][j] = min(options, key=lambda option: option[0])
    steps = []
    i, j = rows, cols
    while i or j:
        operation = move[i][j]
        if operation in ('equal', 'substitute'):
            steps.append((operation, reference[i - 1], hypothesis[j - 1]))
            i, j = i - 1, j - 1
        elif operation == 'delete':
            steps.append((operation, reference[i - 1], None))
            i -= 1
        else:
            steps.append((operation, None, hypothesis[j - 1]))
            j -= 1
    steps.reverse()
    return steps


def _levenshtein(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_a != char_b)))
        previous = current
    return previous[-1]


def similarity(a: str, b: str, measure: str = 'edit') -> float:
    """Character similarity from 0 (nothing shared) to 1 (identical).

    'edit': 1 - Levenshtein distance / length of the longer word. The headline measure.
    'difflib': Python's SequenceMatcher ratio. More lenient; kept to reproduce the 0.22 estimate in
    docs/whisper_finetune_results.md, but it also forgives -la/-il formalisations such as
    'veetla'/'veetil' (0.83), so it is not the headline measure.
    """
    if measure not in MEASURES:
        raise ValueError(f'measure must be one of {MEASURES}, got {measure!r}')
    if not a and not b:
        return 1.0
    if measure == 'difflib':
        return SequenceMatcher(None, a, b).ratio()
    return 1 - _levenshtein(a, b) / max(len(a), len(b))


def is_spelling_variant(reference_word: str, hypothesis_word: str, threshold: float,
                        measure: str = 'edit') -> bool:
    """Whether a substituted word pair is a harmless spelling difference rather than an error.

    Called only for substitutions, so the two words always differ.
    """
    # TODO(human)
    raise NotImplementedError('is_spelling_variant: the forgive-or-not rule is not written yet')


Rule = Callable[[str, str, float, str], bool]


def score_tolerant(pairs: list[tuple[str, str]], thresholds=DEFAULT_THRESHOLDS,
                   measures=MEASURES, rule: Rule = is_spelling_variant) -> dict:
    """Corpus-level plain WER and spelling-tolerant WER for every (measure, threshold).

    Pairs are (reference, hypothesis) texts, already cleaned. The result's 'tolerant' maps
    '<measure>@<threshold>' to {'wer', 'near_miss_substitutions'}.
    """
    if not pairs or any(not reference.strip() for reference, _ in pairs):
        raise ValueError('Scoring requires nonempty references and at least one pair')
    split = [(reference.split(), hypothesis.split()) for reference, hypothesis in pairs]
    plain = {'substitutions': 0, 'deletions': 0, 'insertions': 0, 'reference_units': 0}
    near_miss: dict[str, int] = {f'{m}@{t}': 0 for m in measures for t in thresholds}
    for reference, hypothesis in split:
        steps = align(reference, hypothesis)
        plain['reference_units'] += len(reference)
        for operation, ref_word, hyp_word in steps:
            if operation == 'substitute':
                plain['substitutions'] += 1
                for measure in measures:
                    for threshold in thresholds:
                        near_miss[f'{measure}@{threshold}'] += bool(rule(ref_word, hyp_word, threshold, measure))
            elif operation == 'delete':
                plain['deletions'] += 1
            elif operation == 'insert':
                plain['insertions'] += 1
    errors = plain['substitutions'] + plain['deletions'] + plain['insertions']
    words = plain['reference_units']
    return {'wer': errors / words, 'word_errors': plain,
            'tolerant': {key: {'wer': (errors - forgiven) / words, 'near_miss_substitutions': forgiven}
                         for key, forgiven in near_miss.items()}}
