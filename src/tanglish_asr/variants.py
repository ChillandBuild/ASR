"""Variant-aware WER (PRD 6.2).

A reference is the canonical word list plus listener-approved alternatives for particular spans.
The cost is the smallest edit distance over coherent paths: each span takes exactly one of its
forms, so words from two forms of a linked span are never combined. The denominator is always the
canonical reference length.

A variant spec is {'span': 'office ku', 'accept': ['officeku']}. Spans that depend on each other
(agreement between two words) must be listed as one wider span.
"""
from __future__ import annotations

from .normalize import cleanup

# A cell is (errors, substitutions, deletions, insertions).
_STEP = {'match': (0, 0, 0, 0), 'substitute': (1, 1, 0, 0), 'delete': (1, 0, 1, 0), 'insert': (1, 0, 0, 1)}


def _add(cell: tuple, step: str) -> tuple:
    return tuple(a + b for a, b in zip(cell, _STEP[step]))


def build_reference(text: str, variants: list[dict]) -> list[list[list[str]]]:
    """Segments of the reference, each a list of accepted word lists with the canonical one first."""
    words = cleanup(text).split()
    spans = []
    for spec in variants:
        span = cleanup(spec['span']).split()
        starts = [i for i in range(len(words) - len(span) + 1) if words[i:i + len(span)] == span]
        if not span or not starts:
            raise ValueError(f"span {spec['span']!r} is not in the reference")
        forms = [span] + [cleanup(form).split() for form in spec['accept']]
        spans.extend((start, start + len(span), forms) for start in starts)
    spans.sort(key=lambda item: item[0])
    segments, position = [], 0
    for start, end, forms in spans:
        if start < position:
            raise ValueError('variant spans overlap; list linked words as one wider span')
        segments.extend([[word]] for word in words[position:start])
        segments.append(forms)
        position = end
    segments.extend([[word]] for word in words[position:])
    return segments


def _extend(row: list[tuple], form: list[str], hypothesis: list[str]) -> list[tuple]:
    """Advance one edit-distance row across every word of one accepted form."""
    for word in form:
        current = [_add(row[0], 'delete')]
        for j, hyp in enumerate(hypothesis, 1):
            current.append(min((_add(row[j - 1], 'match' if word == hyp else 'substitute'),
                                _add(row[j], 'delete'),
                                _add(current[j - 1], 'insert')), key=lambda cell: cell[0]))
        row = current
    return row


def variant_errors(reference: list[list[list[str]]], hypothesis: str) -> dict:
    words = cleanup(hypothesis).split()
    row = [(j, 0, 0, j) for j in range(len(words) + 1)]
    for forms in reference:
        rows = [_extend(row, form, words) for form in forms]
        row = [min(cells, key=lambda cell: cell[0]) for cells in zip(*rows)]
    errors, substitutions, deletions, insertions = row[-1]
    return {'errors': errors, 'substitutions': substitutions, 'deletions': deletions,
            'insertions': insertions, 'reference_units': sum(len(forms[0]) for forms in reference)}


def score_variants(pairs: list[tuple[str, str]], variants: list[list[dict]]) -> dict:
    """Corpus-level variant-aware WER. `variants[i]` lists the accepted spans for `pairs[i]`."""
    if not pairs or len(pairs) != len(variants):
        raise ValueError('need one variant list per pair, and at least one pair')
    totals = dict.fromkeys(('errors', 'substitutions', 'deletions', 'insertions', 'reference_units'), 0)
    for (reference, hypothesis), specs in zip(pairs, variants):
        for key, value in variant_errors(build_reference(reference, specs), hypothesis).items():
            totals[key] += value
    if not totals['reference_units']:
        raise ValueError('references are empty')
    return {'wer': totals['errors'] / totals['reference_units'], 'word_errors': totals}
