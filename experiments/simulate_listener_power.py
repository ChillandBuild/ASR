"""Sample-size options for the blind preference test (PRD 6.4). Assumed inputs, no listener data yet.

Each conversation group has its own preference rate (Beta, intraclass correlation `icc`). Each clip is
a tie or a win; each of two judges reports the clip's result with probability `agree`, otherwise an
independent draw. Scoring follows PRD 6.1: judges, then clips, then groups. Power is the share of
simulated studies whose 95% lower limit exceeds 0.50. The limit uses the normal approximation to the
group bootstrap. It ignores the practical-gain and meaning-error conditions, so true power is lower.

Usage: python experiments/simulate_listener_power.py --out FILE.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

STUDIES, JUDGES, SEED = 4000, 2, 42


def power(rng, groups, clips, win_rate, tie, icc, agree):
    spread = 1 / icc - 1
    rate = rng.beta(win_rate * spread, (1 - win_rate) * spread, (STUDIES, groups, 1, 1))

    def draw(judges):
        shape = (STUDIES, groups, clips, judges)
        return np.where(rng.random(shape) < tie, 0.5, (rng.random(shape) < rate).astype(float))

    score = np.where(rng.random((STUDIES, groups, clips, JUDGES)) < agree, draw(1), draw(JUDGES))
    means = score.mean(axis=(2, 3))
    error = means.std(axis=1, ddof=1) / np.sqrt(groups)
    return float((means.mean(axis=1) - 1.96 * error > 0.5).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out
    rng, rows = np.random.default_rng(SEED), []
    for win_rate in (0.55, 0.60, 0.65):  # among clips that are not ties
        for tie in (0.3, 0.5):
            for icc in (0.05, 0.15):
                for groups in (50, 100, 200, 300):
                    rows.append({'win_rate_when_not_tied': win_rate, 'tie_rate': tie, 'icc': icc, 'groups': groups,
                                 'clips': groups * 4, 'mean_score': round(tie / 2 + (1 - tie) * win_rate, 4),
                                 'power': power(rng, groups, 4, win_rate, tie, icc, 0.7)})
    # With no true difference the lower limit should exceed 0.50 in about 2.5% of studies.
    null = power(rng, 200, 4, 0.5, 0.3, 0.05, 0.7)
    with out.open('x', encoding='utf-8') as stream:
        json.dump({'studies': STUDIES, 'judges': JUDGES, 'clips_per_group': 4, 'judge_agreement': 0.7, 'seed': SEED,
                   'false_positive_rate_at_200_groups': null, 'rows': rows}, stream, indent=2)
    print('no true difference:', null)
    for row in rows:
        print(*row.values())


if __name__ == '__main__':
    main()
