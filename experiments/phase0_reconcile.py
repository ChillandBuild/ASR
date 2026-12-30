"""Phase 0: tie the historical scores to exact files. Reads stored files only; runs no model.

Compares every version of the 833-clip test split, rebuilds the published counts and writes a
checksum inventory. Refuses to overwrite an earlier output.

Usage (from the repo root): python experiments/phase0_reconcile.py --archive D:/Projects/ASR-Dataset-archive --out DIR
"""
import argparse
import collections
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from tanglish_asr.common import sha256  # noqa: E402
from tanglish_asr.normalize import cleanup  # noqa: E402
from tanglish_asr.study import prediction_rows  # noqa: E402

EVAL, PILOT = Path('private_outputs/eval'), Path('private_outputs/faithful_asr/pilot_v1')
# The published counts from the handover: words, substitutions, deletions, insertions.
PUBLISHED = {'turbo_v1b': (19125, 4390, 528, 977), 'flex': (19125, 8355, 1393, 558)}
PUBLISHED_UNCAPPED_V1B_INSERTIONS = 1022


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def counts(result, split, cap=True):
    if not cap:  # a very long duration switches the word cap off
        split = [{**row, 'duration_s': 1e6} for row in split]
    total = collections.Counter()
    for row in prediction_rows(result, split, 'phase0', 'split'):
        total.update(row['error_counts'])
    return (total['reference_units'], total['substitutions'], total['deletions'], total['insertions'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    target = args.out / 'reconciliation.json'
    if target.exists():
        raise SystemExit(f'{target} already exists; not overwriting it')

    records = args.archive / 'Records'  # original metadata; the archive's Manifests/ copies have rewritten audio paths
    paths = {'v2': records / 'finetune_data_v2/test.jsonl', 'merged': records / 'merged_training/test.jsonl',
             'v4': Path('private_outputs/finetune_data_v4/test.jsonl')}
    splits = {name: {row['clip_id']: row for row in jsonl(path)} for name, path in paths.items()}
    base = splits['v4']
    comparison = {}
    for name in ('v2', 'merged'):
        other = splits[name]
        shared = set(base) & set(other)
        comparison[f'{name}_vs_v4'] = {
            'only_in_v4': len(set(base) - shared), f'only_in_{name}': len(set(other) - shared),
            'same_order': list(base) == list(other),
            **{f'different_{field}': sum(base[i].get(field) != other[i].get(field) for i in shared)
               for field in ('text', 'duration_s', 'speaker_id', 'recording_id', 'audio_path')},
            'different_cleaned_text': sum(cleanup(base[i]['text']) != cleanup(other[i]['text']) for i in shared)}

    files = {'turbo_v1b': EVAL / 'turbo_soup_v1b_test.json', 'flex': EVAL / 'bodhan_flex_test.json',
             'turbo_v4': PILOT / 'runs/turbo_soup_v4_test.json'}
    results = {name: json.loads(path.read_text(encoding='utf-8')) for name, path in files.items()}
    split_hashes = {name: sha256(path) for name, path in paths.items()}
    by_hash = {digest: name for name, digest in split_hashes.items()}
    rows = {}
    for name, result in results.items():
        got = counts(result, list(base.values()))
        words, *errors = got
        rows[name] = {'words_S_D_I': got, 'wer': sum(errors) / words,
                      'scored_on': by_hash.get(result['split_sha256'], 'UNKNOWN'),
                      'matches_published': got == PUBLISHED[name] if name in PUBLISHED else None}
    uncapped = counts(results['turbo_v1b'], list(base.values()), cap=False)
    rows['turbo_v1b_uncapped'] = {'words_S_D_I': uncapped, 'wer': sum(uncapped[1:]) / uncapped[0],
                                  'matches_published': uncapped[3] == PUBLISHED_UNCAPPED_V1B_INSERTIONS}

    inventory = [*paths.values(), *files.values(), *sorted(Path('private_outputs/runs').glob('*/best_model/*')),
                 *(records / d / f'{s}.jsonl' for d in ('finetune_data_v2', 'merged_training') for s in ('train', 'val')),
                 Path('private_outputs/finetune_data_v4/train.jsonl'), Path('private_outputs/finetune_data_v4/val.jsonl'),
                 args.archive / 'Indic Voices/test_candidates.csv']
    report = {'git_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'uncommitted': subprocess.check_output(['git', 'status', '--short'], text=True).splitlines(),
              'clips': len(base), 'speakers': len({r['speaker_id'] for r in base.values()}),
              'split_sha256': split_hashes, 'split_comparison': comparison, 'scores': rows,
              'inventory': [{'path': p.as_posix(), 'bytes': p.stat().st_size if p.exists() else None,
                             'sha256': sha256(p) if p.exists() else 'MISSING'} for p in inventory]}
    args.out.mkdir(parents=True, exist_ok=True)
    with target.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != 'inventory'}, indent=1))
    print('inventory', len(inventory), 'files, missing:', [r['path'] for r in report['inventory'] if r['sha256'] == 'MISSING'])


if __name__ == '__main__':
    main()
