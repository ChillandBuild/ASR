"""Build the old + keerthi training split, with all of its audio, from a local ASR-Dataset folder.

Old train, validation and test rows come from the previous run's JSONL files, so validation and test
stay comparable with earlier scores. Keerthi clips marked `unclear` are kept for training with the
literal `[unclear]` tag removed. Whole keerthi episodes are held out as a podcast test set, which
leaves out their `unclear` clips because a reference with missing words cannot be scored fairly.

    python experiments/build_combined_split.py --dataset <ASR-Dataset> --old <folder with the old jsonl files>
"""
import argparse
import csv
import json
import random
import re
import shutil
from pathlib import Path, PureWindowsPath

from tanglish_asr.common import sha256
from tanglish_asr.indicvoices import BRACKETS, MAX_DURATION_S, _is_speech_format
from tanglish_asr.normalize import cleanup

NAME = 'finetune_data_v4'
KEERTHI = 'Recordings-keerthi'
UNCLEAR_TAG = re.compile(r'\[unclear\]', re.IGNORECASE)
SEED = 42
HELD_OUT_EPISODES = 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--old', type=Path, required=True)
    args = parser.parse_args()

    out = Path('private_outputs') / NAME
    if out.exists():
        raise SystemExit(f'{out} already exists; it is never overwritten')

    table = {}
    for split in ('train', 'dev', 'test'):
        with (args.dataset / split / f'{split}.csv').open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                table[row['clip_id']] = row

    old = {}
    for split in ('train', 'val', 'test'):
        with (args.old / f'{split}.jsonl').open(encoding='utf-8') as stream:
            old[split] = [json.loads(line) for line in stream if line.strip()]

    changed_text = 0
    for row in old['train']:
        current = table[row['clip_id']]['roman_transcript'].strip()
        if current != row['text']:
            changed_text += 1
            if not BRACKETS.search(current):
                row['text'] = current

    keerthi = [r for r in table.values() if r['collection'] == KEERTHI]
    episode = {r['clip_id']: PureWindowsPath(r['transcript_source']).parent.name for r in keerthi}
    held_out = sorted(random.Random(SEED).sample(sorted(set(episode.values())), HELD_OUT_EPISODES))

    new_train, podcast_test, dropped = [], [], {}
    for item in sorted(keerthi, key=lambda r: r['clip_id']):
        clip_id = item['clip_id']
        in_test = episode[clip_id] in held_out
        unclear = item['audio_issue'] == 'unclear' or bool(UNCLEAR_TAG.search(item['roman_transcript']))
        text = ' '.join(UNCLEAR_TAG.sub(' ', item['roman_transcript']).split())
        reason = None
        if in_test and unclear:
            reason = 'unclear_in_held_out_episode'
        elif BRACKETS.search(text):
            reason = 'other_bracket_marker'
        elif not cleanup(text):
            reason = 'empty_text'
        elif float(item['duration_s']) > MAX_DURATION_S:
            reason = 'too_long'
        if reason:
            dropped[reason] = dropped.get(reason, 0) + 1
            continue
        (podcast_test if in_test else new_train).append({
            'clip_id': clip_id, 'text': text, 'duration_s': float(item['duration_s']),
            'speaker_id': 'podcast_keerthi', 'recording_id': episode[clip_id],
            'reference_status': 'machine_draft'})

    splits = {'train': old['train'] + new_train, 'val': old['val'], 'test': old['test'],
              'keerthi_test': podcast_test}
    ids = [row['clip_id'] for rows in splits.values() for row in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit('a clip id appears in more than one split')

    clips = out / 'clips'
    clips.mkdir(parents=True)
    report = {'held_out_episodes': held_out, 'seed': SEED, 'dropped_keerthi': dropped,
              'old_train_clips': len(old['train']), 'new_train_clips': len(new_train),
              'old_train_texts_changed': changed_text, 'reference_status': 'machine_draft'}
    for split, rows in splits.items():
        for row in rows:
            item = table[row['clip_id']]
            target = clips / f"{row['clip_id']}.wav"
            shutil.copyfile(args.dataset / item['audio_path'], target)
            if sha256(target) != item['sha256'] or not _is_speech_format(target):
                raise SystemExit(f'bad audio copy: {target}')
            row['audio_path'] = target.as_posix()
        path = out / f'{split}.jsonl'
        path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows),
                        encoding='utf-8', newline='\n')
        report[f'{split}_clips'] = len(rows)
        report[f'{split}_hours'] = round(sum(r['duration_s'] for r in rows) / 3600, 4)
        report[f'{split}_sha256'] = sha256(path)

    for name in ('split_report.json', 'test_report.json'):
        content = report if name == 'split_report.json' else {
            'test_clips': report['test_clips'], 'test_hours': report['test_hours'],
            'test_sha256': report['test_sha256'], 'reference_status': 'machine_draft'}
        (out / name).write_text(json.dumps(content, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
