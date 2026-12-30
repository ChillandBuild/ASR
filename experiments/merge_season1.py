"""Add Season 1 podcast clips to a local ASR-Dataset folder: whole episodes go to train or to test.

Episodes 36-38 are "Best of" compilations that replay earlier episodes, so they are left out.
Existing rows are not changed. The old train.csv and test.csv are copied to --backup first.

    python experiments/merge_season1.py --source <season_1> --dataset <ASR-Dataset> --backup <new folder>
"""
import argparse
import csv
import hashlib
import io
import os
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

COLLECTION = 'Season 1'
SEED = 42
TEST_EPISODES = 3
MIN_TEST_CLIPS = 50
BEST_OF = {'season1_ep36', 'season1_ep37', 'season1_ep38'}


def read(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'dataset', 'backup'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()

    tables = {s: args.dataset / s / f'{s}.csv' for s in ('train', 'dev', 'test')}
    old = [row for path in tables.values() for row in read(path)]
    if any(row['collection'] == COLLECTION for row in old):
        raise SystemExit('Season 1 is already in the dataset')
    old_ids, old_hashes = {r['clip_id'] for r in old}, {r['sha256'] for r in old}
    columns = list(old[0])

    episodes = {d.name: read(d / f'{d.name}.csv') for d in sorted(args.source.iterdir())
                if d.is_dir() and d.name not in BEST_OF}
    big = sorted(name for name, clips in episodes.items() if len(clips) >= MIN_TEST_CLIPS)
    held_out = sorted(random.Random(SEED).sample(big, TEST_EPISODES))
    print('test episodes:', held_out)

    new, copies = {'train': [], 'test': []}, []
    for name, clips in episodes.items():
        split = 'test' if name in held_out else 'train'
        drafts_path = args.source / name / f'{name}_drafts.csv'
        drafts = {r['clip_id']: r for r in read(drafts_path)}
        for clip in clips:
            clip_id, draft = clip['clip_id'], drafts[clip['clip_id']]
            audio = f'{split}/audio/{clip_id}.wav'
            row = dict.fromkeys(columns, '')
            row.update(clip_id=clip_id, audio_path=audio, roman_transcript=draft['roman_transcript'],
                       duration_s=str(float(clip['duration_s'])), split=split, collection=COLLECTION,
                       draft_type='batch', audio_issue=draft['audio_issue'],
                       transcript_source=str(drafts_path))
            if clip_id in old_ids or (args.dataset / audio).exists():
                raise SystemExit(f'clip already in the dataset: {clip_id}')
            old_ids.add(clip_id)
            new[split].append(row)
            copies.append((args.source / name / clip['audio_path'], args.dataset / audio, row))

    args.backup.mkdir(parents=True)
    for split in new:
        shutil.copy2(tables[split], args.backup / f'{split}.csv')

    def copy(item) -> None:
        source, target, row = item
        row['sha256'] = digest(source)
        if row['sha256'] in old_hashes:
            raise SystemExit(f'audio already in the dataset: {source}')
        shutil.copyfile(source, target)
        if digest(target) != row['sha256']:
            raise SystemExit(f'bad audio copy: {target}')

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(copy, copies))

    # The tables change last, and only once all audio is in place.
    for split, rows in new.items():
        before = tables[split].read_bytes()
        newline = '\r\n' if b'\r\n' in before else '\n'
        text = io.StringIO(newline='')
        csv.DictWriter(text, columns, lineterminator=newline).writerows(rows)
        glue = b'' if before.endswith(b'\n') else newline.encode()
        temporary = tables[split].with_suffix('.tmp')
        temporary.write_bytes(before + glue + text.getvalue().encode('utf-8'))
        os.replace(temporary, tables[split])
        print(split, 'added', len(rows), 'clips,', round(sum(float(r['duration_s']) for r in rows) / 3600, 2), 'hours')


if __name__ == '__main__':
    main()
