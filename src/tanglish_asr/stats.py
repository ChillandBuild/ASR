"""Paired statistics for the study (PRD 6.1 and 6.4). Standard library only.

Resampling is over independent speakers or connected conversation groups, never over clips.
"""
from __future__ import annotations

import collections
import random

DRAWS = 10_000
# Choices on a comparison task. 'first' and 'second' are the two systems being compared, after the
# on-screen order has been undone. Both tie categories score 0.5.
CHOICE_SCORES = {'first': 1.0, 'second': 0.0, 'equal': 0.5, 'both_wrong': 0.5, 'unjudgeable': None}


def _interval(values: list[float]) -> tuple[float, float]:
    ordered = sorted(values)
    return ordered[int(0.025 * len(ordered))], ordered[min(len(ordered) - 1, int(0.975 * len(ordered)))]


def paired_bootstrap(a: dict, b: dict, groups: dict, draws: int = DRAWS, seed: int = 42) -> dict:
    """Difference in error rate, a minus b. `a` and `b` map clip id to (errors, reference units)."""
    if not a or set(a) != set(b):
        raise ValueError('both systems must cover exactly the same clips')
    ungrouped = set(a) - set(groups)
    if ungrouped:
        raise ValueError(f'{len(ungrouped)} clips have no group, e.g. {sorted(ungrouped)[:3]}')
    totals = collections.defaultdict(lambda: [0, 0, 0, 0])
    for clip, (errors, units) in a.items():
        total = totals[groups[clip]]
        for i, value in enumerate((errors, units, *b[clip])):
            total[i] += value

    def difference(rows: list) -> float:
        first_errors, first_units, second_errors, second_units = (sum(column) for column in zip(*rows))
        return first_errors / first_units - second_errors / second_units

    rows = [totals[key] for key in sorted(totals)]
    rng = random.Random(seed)
    low, high = _interval([difference(rng.choices(rows, k=len(rows))) for _ in range(draws)])
    return {'difference': difference(rows), 'low': low, 'high': high, 'groups': len(rows),
            'clips': len(a), 'draws': draws, 'seed': seed}


def preference(ratings: list[dict], groups: dict, draws: int = DRAWS, seed: int = 42) -> dict:
    """Listener preference for the first system: judges per clip, then clips per group, then groups."""
    by_clip: dict = collections.defaultdict(list)
    counts = dict.fromkeys(CHOICE_SCORES, 0)
    seen = set()
    for row in ratings:
        key = (row['clip_id'], row['judge_id'])
        if key in seen:
            raise ValueError(f'judge {key[1]} rated clip {key[0]} twice')
        seen.add(key)
        if row['choice'] not in CHOICE_SCORES:
            raise ValueError(f"unknown choice {row['choice']!r}")
        counts[row['choice']] += 1
        if CHOICE_SCORES[row['choice']] is not None:
            by_clip[row['clip_id']].append(CHOICE_SCORES[row['choice']])
    if not by_clip:
        raise ValueError('no judgeable ratings')
    by_group = collections.defaultdict(list)
    for clip, scores in by_clip.items():
        by_group[groups[clip]].append(sum(scores) / len(scores))
    means = [sum(by_group[key]) / len(by_group[key]) for key in sorted(by_group)]
    rng = random.Random(seed)
    low, high = _interval([sum(rng.choices(means, k=len(means))) / len(means) for _ in range(draws)])
    return {'score': sum(means) / len(means), 'low': low, 'high': high, 'groups': len(means),
            'clips': len(by_clip), 'counts': counts}


def decide(result: dict, added_meaning_error_upper: float, *, min_score: float, meaning_margin: float) -> dict:
    """The proposed decision rule of PRD 6.1. The two thresholds must be frozen before opening the test."""
    checks = {'interval_above_half': result['low'] > 0.5,
              'gain_meets_threshold': result['score'] >= min_score,
              'meaning_errors_within_margin': added_meaning_error_upper < meaning_margin}
    return {**checks, 'superior': all(checks.values())}


def percent_agreement(units: list[list[str]]) -> float:
    """Share of units whose raters all gave the same label."""
    rated = [unit for unit in units if len(unit) >= 2]
    if not rated:
        raise ValueError('need at least one unit with two ratings')
    return sum(len(set(unit)) == 1 for unit in rated) / len(rated)


def krippendorff_alpha(units: list[list[str]]) -> float | None:
    """Nominal alpha. None when only one category was ever used, where alpha is undefined."""
    rated = [unit for unit in units if len(unit) >= 2]
    totals = collections.Counter(label for unit in rated for label in unit)
    n = sum(totals.values())
    expected = n * n - sum(count * count for count in totals.values())
    if not expected:
        return None
    observed = sum((len(unit) ** 2 - sum(c * c for c in collections.Counter(unit).values())) / (len(unit) - 1)
                   for unit in rated)
    return 1 - (n - 1) * observed / expected


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values for one family of comparisons."""
    adjusted, running = {}, 0.0
    for rank, (name, p) in enumerate(sorted(p_values.items(), key=lambda item: item[1])):
        running = max(running, min(1.0, (len(p_values) - rank) * p))
        adjusted[name] = running
    return adjusted


def zero_count_upper_bound(trials: int, confidence: float = 0.95) -> float:
    """Upper bound on a rate when no event was seen in `trials` independent trials."""
    if trials <= 0:
        raise ValueError('trials must be positive')
    return 1 - (1 - confidence) ** (1 / trials)
