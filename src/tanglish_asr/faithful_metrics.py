"""What happened to each human-marked span of the reference (PRD 6.2).

A listener marks spans in the reference: {'category': ..., 'text': ..., 'occurrence': 0,
'accept': [...], 'rewrite': [...]}. 'accept' lists other faithful spellings; 'rewrite' lists the
forms that count as a register change (written for spoken, or spoken for formal). Each span ends
as preserved, rewritten, deleted or other. Deletions and unrelated substitutions are never counted
as rewrites. Meaning errors are human judgements and are not inferred here.
"""
from __future__ import annotations

from .normalize import cleanup
from .tolerant import align

OUTCOMES = ('preserved', 'rewritten', 'deleted', 'other')


def _locate(words: list[str], span: list[str], occurrence: int) -> int:
    starts = [i for i in range(len(words) - len(span) + 1) if words[i:i + len(span)] == span]
    if not span or occurrence >= len(starts):
        raise ValueError(f"span {' '.join(span)!r} (occurrence {occurrence}) is not in the reference")
    return starts[occurrence]


def clip_outcomes(reference: str, hypothesis: str, spans: list[dict]) -> list[dict]:
    words = cleanup(reference).split()
    # aligned[i] holds the output words standing for reference word i, including words inserted
    # just before it that belong to the same span.
    aligned: list[str | None] = []
    inserted_before: list[list[str]] = []
    pending: list[str] = []
    for operation, _, hyp_word in align(words, cleanup(hypothesis).split()):
        if operation == 'insert':
            pending.append(hyp_word)
        else:
            aligned.append(hyp_word)
            inserted_before.append(pending)
            pending = []
    results = []
    for spec in spans:
        span = cleanup(spec['text']).split()
        start = _locate(words, span, spec.get('occurrence', 0))
        output = []
        for i in range(start, start + len(span)):
            if i > start:
                output += inserted_before[i]
            if aligned[i] is not None:
                output.append(aligned[i])
        said = ' '.join(output)
        if not said:
            outcome = 'deleted'
        elif said in [' '.join(span)] + [cleanup(form) for form in spec.get('accept', [])]:
            outcome = 'preserved'
        elif said in [cleanup(form) for form in spec.get('rewrite', [])]:
            outcome = 'rewritten'
        else:
            outcome = 'other'
        results.append({'category': spec['category'], 'text': spec['text'], 'output': said, 'outcome': outcome})
    return results


def summarise(rows: list[dict]) -> dict:
    """Counts and rates per category over every eligible span."""
    summary: dict = {}
    for row in rows:
        entry = summary.setdefault(row['category'], {'eligible': 0, **dict.fromkeys(OUTCOMES, 0)})
        entry['eligible'] += 1
        entry[row['outcome']] += 1
    for entry in summary.values():
        for outcome in OUTCOMES:
            entry[f'{outcome}_rate'] = entry[outcome] / entry['eligible']
    return summary
