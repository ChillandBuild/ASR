"""Offline tests for speaker-separated IndicVoices splits. Synthetic fixtures only."""
import csv
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from tanglish_asr.indicvoices import add_test_split, build_splits, filter_rows, load_drafts, split_rows


def clip(clip_id, speaker, recording, text='naan office-ku varen', issue='none',
         seconds=4.0, audio=True):
    return {'clip_id': clip_id, 'speaker': speaker, 'recording': recording, 'text': text,
            'issue': issue, 'seconds': seconds, 'audio': audio}


def row(clip_id, speaker, recording, text='naan office-ku varen', issue='none', seconds=4.0):
    return {'clip_id': clip_id, 'text': text, 'audio_issue': issue,
            'audio_file': Path(clip_id + '.wav'), 'duration_s': seconds,
            'speaker_id': speaker, 'recording_id': recording}


def default_clips(count=10):
    return [clip(f'c{i}', f's{i}', f'r{i}') for i in range(count)]


def write_wav(path, rate=16000, channels=1, width=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as stream:
        stream.setnchannels(channels)
        stream.setsampwidth(width)
        stream.setframerate(rate)
        # Content length is irrelevant: durations come from the manifest.
        stream.writeframes(b'\x00' * (width * channels * rate // 10))


def write_candidates(path, speakers):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['speaker_id'])
        for speaker in speakers:
            writer.writerow([speaker])


def write_batch(dataset, folder, name, clips):
    batch = dataset / 'transcription' / 'batches' / folder
    batch.mkdir(parents=True, exist_ok=True)
    with (batch / f'{name}.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['clip_number', 'clip_id', 'audio_path', 'duration_s',
                         'speaker_id', 'recording_id', 'split'])
        for number, item in enumerate(clips, 1):
            # Backslashes on purpose: the loader must normalise them.
            writer.writerow([number, item['clip_id'], f"audio\\{item['clip_id']}.wav",
                             item['seconds'], item['speaker'], item['recording'], folder])
    with (batch / f'{name}_drafts.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['clip_id', 'roman_transcript', 'audio_issue'])
        for item in clips:
            writer.writerow([item['clip_id'], item['text'], item['issue']])
    for item in clips:
        if item['audio']:
            write_wav(dataset / 'audio' / f"{item['clip_id']}.wav")


def make_dataset(root, clips, dev_speakers=('dev-only',), test_speakers=('test-only',)):
    dataset = root / 'private_outputs' / 'data'
    write_batch(dataset, 'train', 'train_001', clips)
    write_candidates(dataset / 'dev_candidates.csv', dev_speakers)
    write_candidates(dataset / 'test_candidates.csv', test_speakers)
    return dataset


class IndicVoicesTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def dataset(self, clips, **kwargs):
        return make_dataset(self.root, clips, **kwargs)

    def test_filter_counts_each_excluded_clip_once(self):
        kept, excluded = filter_rows(load_drafts(self.dataset([
            clip('a', 's1', 'r1'), clip('b', 's2', 'r2', audio=False, issue='unclear'),
            clip('c', 's3', 'r3', issue='cut_end'), clip('d', 's4', 'r4', text='naan [unclear] varen'),
            clip('e', 's5', 'r5', text='நான் varen'), clip('f', 's6', 'r6', text='  ')])))
        self.assertEqual([r['clip_id'] for r in kept], ['a'])
        self.assertEqual(excluded, {'missing_audio': 1, 'audio_issue': 1, 'bracket_marker': 1,
                                    'non_latin': 1, 'empty_text': 1})

    def test_punctuation_only_draft_counts_as_empty(self):
        kept, excluded = filter_rows(load_drafts(self.dataset([
            clip('a', 's1', 'r1'), clip('b', 's2', 'r2', text='...'),
            clip('c', 's3', 'r3', text=' ?! ')])))
        self.assertEqual([r['clip_id'] for r in kept], ['a'])
        self.assertEqual(excluded, {'empty_text': 2})

    def test_wrong_audio_format_is_excluded(self):
        dataset = self.dataset([clip('a', 's1', 'r1'), clip('b', 's2', 'r2')])
        write_wav(dataset / 'audio' / 'b.wav', rate=8000)
        kept, excluded = filter_rows(load_drafts(dataset))
        self.assertEqual([r['clip_id'] for r in kept], ['a'])
        self.assertEqual(excluded, {'bad_audio_format': 1})

    def test_split_never_shares_speakers_or_recordings(self):
        rows = [row(f'c{i}', speaker=f's{i//2}', recording=f'r{(i+1)//2}') for i in range(40)]
        rows += [row(f'd{i}', speaker=f't{i}', recording=f'q{i}') for i in range(40)]
        train, val = split_rows(rows)
        for key in ('speaker_id', 'recording_id'):
            self.assertFalse({r[key] for r in train} & {r[key] for r in val})
        self.assertEqual(len(train) + len(val), len(rows))
        self.assertTrue(train and val)

    def test_split_is_deterministic_and_independent_of_row_order(self):
        rows = [row(f'c{i}', speaker=f's{i}', recording=f'r{i}') for i in range(20)]
        self.assertEqual({r['clip_id'] for r in split_rows(rows)[1]},
                         {r['clip_id'] for r in split_rows(rows[::-1])[1]})

    def test_split_with_a_single_group_fails(self):
        with self.assertRaises(ValueError):
            split_rows([row('a', speaker='s', recording='r'), row('b', speaker='s', recording='r')])

    def test_mismatched_ids_name_the_clip(self):
        dataset = self.dataset([clip('a', 's1', 'r1')])
        with (dataset / 'transcription' / 'batches' / 'train' / 'train_001_drafts.csv').open(
                'a', encoding='utf-8', newline='') as stream:
            stream.write('zz,naan varen,none\n')
        with self.assertRaisesRegex(ValueError, 'zz'):
            load_drafts(dataset)

    def test_clip_in_two_batches_fails(self):
        dataset = self.dataset([clip('dupclip', 's1', 'r1')])
        write_batch(dataset, 'train', 'train_002', [clip('dupclip', 's2', 'r2')])
        with self.assertRaisesRegex(ValueError, 'dupclip'):
            load_drafts(dataset)

    def test_manifest_without_drafts_is_not_loaded(self):
        dataset = self.dataset([clip('a', 's1', 'r1')])
        batch = dataset / 'transcription' / 'batches' / 'pilot'
        batch.mkdir(parents=True)
        (batch / 'pilot_review.csv').write_text('clip_id,note\nzz,x\n', encoding='utf-8')
        (batch / 'existing_drafts_provenance.csv').write_text('clip_id\nzz\n', encoding='utf-8')
        self.assertEqual([r['clip_id'] for r in load_drafts(dataset)], ['a'])

    def test_dev_and_test_drafts_are_not_loaded_for_training(self):
        dataset = self.dataset([clip('a', 's1', 'r1')])
        write_batch(dataset, 'dev', 'dev_001', [clip('d1', 'dev-only', 'rd')])
        write_batch(dataset, 'test', 'test_001', [clip('t1', 'test-only', 'rt'), clip('t2', 'test-only', 'rt')])
        drafts = dataset / 'transcription' / 'batches' / 'test' / 'test_001_drafts.csv'
        # Drafting in progress: the test drafts cover only part of the manifest.
        drafts.write_text('clip_id,roman_transcript,audio_issue\nt1,naan varen,none\n', encoding='utf-8')
        self.assertEqual([r['clip_id'] for r in load_drafts(dataset)], ['a'])

    def test_dev_validation_trains_on_all_train_batches_and_validates_on_dev(self):
        dataset = self.dataset(default_clips(), dev_speakers=('d0', 'd1', 'd2'))
        write_batch(dataset, 'dev', 'dev_001', [clip('v0', 'd0', 'q0'), clip('v1', 'd1', 'q1'),
                                                clip('v2', 'd2', 'q2', issue='unclear')])
        output = self.root / 'private_outputs' / 'splits'
        report = build_splits(dataset, output, self.root, val_source='dev')

        def ids(name):
            return [json.loads(line)['clip_id']
                    for line in (output / name).read_text(encoding='utf-8').splitlines()]
        self.assertEqual(ids('train.jsonl'), sorted(f'c{i}' for i in range(10)))
        self.assertEqual(ids('val.jsonl'), ['v0', 'v1'])
        self.assertEqual(report['val_source'], 'dev')
        self.assertEqual(report['val_excluded'], {'audio_issue': 1})

    def test_dev_validation_refuses_a_speaker_in_both_train_and_dev(self):
        dataset = self.dataset(default_clips(), dev_speakers=('d0',))
        write_batch(dataset, 'dev', 'dev_001', [clip('v0', 'd0', 'q0'), clip('v1', 's3', 'q1')])
        with self.assertRaisesRegex(ValueError, 'share'):
            build_splits(dataset, self.root / 'private_outputs' / 'splits', self.root, val_source='dev')

    def dev_split(self):
        dataset = self.dataset(default_clips(), dev_speakers=('d0', 'd1'))
        write_batch(dataset, 'dev', 'dev_001', [clip('v0', 'd0', 'q0'), clip('v1', 'd1', 'q1')])
        output = self.root / 'private_outputs' / 'splits'
        build_splits(dataset, output, self.root, val_source='dev')
        return dataset, output

    def test_add_test_writes_the_filtered_test_split_beside_train_and_val(self):
        dataset, output = self.dev_split()
        before = {name: (output / name).read_bytes() for name in ('train.jsonl', 'val.jsonl')}
        write_batch(dataset, 'test', 'test_001', [clip('t0', 'e0', 'p0'), clip('t1', 'e1', 'p1'),
                                                  clip('t2', 'e2', 'p2', issue='cut_end')])
        report = add_test_split(dataset, output, self.root)
        rows = [json.loads(line) for line in (output / 'test.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual([r['clip_id'] for r in rows], ['t0', 't1'])
        self.assertTrue((self.root / rows[0]['audio_path']).is_file())
        self.assertEqual(rows[0]['reference_status'], 'machine_draft')
        self.assertEqual((report['test_clips'], report['test_excluded']), (2, {'audio_issue': 1}))
        self.assertEqual(json.loads((output / 'test_report.json').read_text(encoding='utf-8')), report)
        self.assertEqual(before, {name: (output / name).read_bytes() for name in before})

    def test_add_test_leaves_no_temporary_files(self):
        dataset, output = self.dev_split()
        write_batch(dataset, 'test', 'test_001', [clip('t0', 'e0', 'p0')])
        add_test_split(dataset, output, self.root)
        self.assertEqual(sorted(p.name for p in output.iterdir() if p.name.startswith('test')),
                         ['test.jsonl', 'test_report.json'])
        self.assertEqual(list(output.glob('*.tmp')), [])

    def test_add_test_refreshes_the_split_as_more_batches_are_drafted(self):
        dataset, output = self.dev_split()
        write_batch(dataset, 'test', 'test_001', [clip('t0', 'e0', 'p0')])
        add_test_split(dataset, output, self.root)
        write_batch(dataset, 'test', 'test_002', [clip('t1', 'e1', 'p1')])
        self.assertEqual(add_test_split(dataset, output, self.root)['test_clips'], 2)

    def test_add_test_refuses_a_speaker_or_recording_shared_with_train_or_val(self):
        dataset, output = self.dev_split()
        # s3 is a training speaker; q1 is a validation recording.
        for shared in (clip('t0', 's3', 'p0'), clip('t0', 'e0', 'q1')):
            with self.subTest(speaker=shared['speaker'], recording=shared['recording']):
                write_batch(dataset, 'test', 'test_001', [shared])
                with self.assertRaisesRegex(ValueError, 'share'):
                    add_test_split(dataset, output, self.root)
                self.assertFalse((output / 'test.jsonl').exists())

    def test_add_test_needs_an_existing_split_folder_and_test_drafts(self):
        dataset, output = self.dev_split()
        with self.assertRaisesRegex(ValueError, 'test'):
            add_test_split(dataset, output, self.root)
        with self.assertRaisesRegex(ValueError, 'train.jsonl'):
            add_test_split(dataset, self.root / 'private_outputs' / 'missing', self.root)

    def test_speaker_also_in_dev_or_test_fails(self):
        dataset = self.dataset(default_clips(), dev_speakers=('s3',))
        with self.assertRaisesRegex(ValueError, 'dev'):
            build_splits(dataset, self.root / 'private_outputs' / 'splits', self.root)

    def test_build_writes_splits_report_and_review_sheet(self):
        dataset = self.dataset(default_clips())
        output = self.root / 'private_outputs' / 'splits'
        report = build_splits(dataset, output, self.root)
        first = json.loads((output / 'train.jsonl').read_text(encoding='utf-8').splitlines()[0])
        self.assertEqual(first['reference_status'], 'machine_draft')
        self.assertTrue(first['audio_path'].startswith('private_outputs/'))
        self.assertTrue((self.root / first['audio_path']).is_file())
        self.assertEqual(report['train_clips'] + report['val_clips'], report['kept'])
        self.assertTrue((output / 'split_report.json').is_file())
        with (output / 'val_review.csv').open(encoding='utf-8-sig', newline='') as stream:
            review = list(csv.DictReader(stream))
        self.assertEqual(len(review), report['val_clips'])
        self.assertEqual({r['review_status'] for r in review}, {'pending'})

    def test_build_refuses_existing_output_or_outside_private_outputs(self):
        dataset = self.dataset(default_clips())
        existing_dir = self.root / 'private_outputs' / 'exists'
        existing_dir.mkdir(parents=True)
        for bad in (existing_dir, self.root / 'elsewhere'):
            with self.assertRaises(ValueError):
                build_splits(dataset, bad, self.root)


if __name__ == '__main__':
    unittest.main()
