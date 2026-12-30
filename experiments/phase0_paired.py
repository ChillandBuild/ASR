"""Paired WER differences, 10,000 draws over speakers, for any number of stored result files.

Same scoring as `tanglish_asr.study compare` but word level only and vectorised, so it takes seconds.

Usage: python experiments/phase0_paired.py --split test.jsonl --out paired.json NAME=PATH NAME=PATH ... --pairs A:B C:D
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from tanglish_asr.study import prediction_rows  # noqa: E402

DRAWS, SEED = 10_000, 42


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', nargs='+', metavar='NAME=PATH')
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pairs', nargs='+', required=True, metavar='A:B')
    args = parser.parse_args()
    split = [json.loads(line) for line in args.split.read_text(encoding='utf-8').splitlines() if line.strip()]
    speakers = sorted({row['speaker_id'] for row in split})
    index = np.array([speakers.index(row['speaker_id']) for row in split])
    errors, words, totals = {}, None, {}
    for item in args.results:
        name, path = item.split('=', 1)
        counts = [row['error_counts'] for row in prediction_rows(json.loads(Path(path).read_text(encoding='utf-8')),
                                                                 split, name, 'split')]
        totals[name] = {k: sum(c[k] for c in counts) for k in counts[0]}
        errors[name] = np.bincount(index, [c['substitutions'] + c['deletions'] + c['insertions'] for c in counts])
        words = np.bincount(index, [c['reference_units'] for c in counts])
    weights = np.random.default_rng(SEED).multinomial(len(speakers), np.full(len(speakers), 1 / len(speakers)), DRAWS)
    report = {'draws': DRAWS, 'seed': SEED, 'speakers': len(speakers), 'clips': len(split), 'totals': totals, 'pairs': {}}
    for pair in args.pairs:
        a, b = pair.split(':')
        gap = errors[a] - errors[b]
        low, high = np.percentile(weights @ gap / (weights @ words), [2.5, 97.5])
        report['pairs'][f'{a} minus {b}'] = {'points': 100 * gap.sum() / words.sum(), 'low': 100 * low, 'high': 100 * high}
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
    for name, total in totals.items():
        print(name, total)
    for name, row in report['pairs'].items():
        print(name, {k: round(v, 2) for k, v in row.items()})


if __name__ == '__main__':
    main()
