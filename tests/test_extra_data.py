"""Offline tests for merging podcast clips into a training split. Synthetic data only."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tanglish_asr.extra_data import build_merged_split, load_podcast_rows
from whisper_stubs import write_wav


def dump_jsonl(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')


class ExtraDataTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        private = self.root / 'private_outputs'
        self.base = private / 'base'
        self.season = private / 'season'
        self.base.mkdir(parents=True)
        base_rows = [{'clip_id': 'b2', 'audio_path': 'private_outputs/x/b2.wav', 'text': 'two',
                      'duration_s': 2.0, 'speaker_id': 's1', 'recording_id': 'r1',
                      'reference_status': 'machine_draft'},
                     {'clip_id': 'b1', 'audio_path': 'private_outputs/x/b1.wav', 'text': 'one',
                      'duration_s': 1.0, 'speaker_id': 's1', 'recording_id': 'r1',
                      'reference_status': 'machine_draft'}]
        dump_jsonl(self.base / 'train.jsonl', sorted(base_rows, key=lambda r: r['clip_id']))
        dump_jsonl(self.base / 'val.jsonl', [dict(base_rows[0], clip_id='v1')])
        dump_jsonl(self.base / 'test.jsonl', [dict(base_rows[0], clip_id='t1')])
        (self.base / 'val_review.csv').write_text('clip_id\nv1\n', encoding='utf-8')
        (self.base / 'test_report.json').write_text('{}\n', encoding='utf-8')
        (self.base / 'split_report.json').write_text(json.dumps(
            {'kept': 3, 'train_clips': 2, 'train_hours': 0.0008, 'train_speakers': 1,
             'train_sha256': 'base-sha', 'val_sha256': 'val-sha'}), encoding='utf-8')
        self.episode = self.season / 'ep01'
        (self.episode / 'audio').mkdir(parents=True)
        # a: good, b: cut_end, c: bracket marker, d: no draft, e: drafted twice with different text,
        # f: drafted twice with the same text, g: audio file missing
        self.clips = {'a': 'none', 'b': 'cut_end', 'c': 'none', 'd': 'none', 'e': 'none', 'f': 'none', 'g': 'none'}
        with (self.episode / 'ep01.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['clip_number', 'clip_id', 'audio_path', 'duration_s'])
            for number, clip in enumerate(self.clips, 1):
                writer.writerow([number, f'p_{clip}', f'audio/p_{clip}.wav', '1.0'])
                if clip != 'g':
                    write_wav(self.episode / 'audio' / f'p_{clip}.wav', [0] * 16000)
        draft = lambda clip, text, issue='none': {'clip_id': f'p_{clip}', 'roman_transcript': text,
                                                  'audio_issue': issue}
        dump_jsonl(self.episode / 'ep01.partial.jsonl', [
            draft('a', 'naan poren'), draft('b', 'vandhu', 'cut_end'), draft('c', 'ennadhu [unclear]'),
            draft('e', 'first spelling'), draft('f', 'same text'), draft('g', 'no audio')])
        dump_jsonl(self.episode / 'ep01_tail.partial.jsonl',
                   [draft('e', 'second spelling'), draft('f', 'same text')])
        self.out = private / 'merged'

    def tearDown(self):
        self._tmp.cleanup()

    def build(self, **kwargs):
        return build_merged_split(self.season, self.base, self.out, self.root, **kwargs)

    def rows(self, path):
        return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]

    def test_conflicts_and_missing_drafts_are_marked(self):
        by_id = {r['clip_id']: r for r in load_podcast_rows(self.season)}
        self.assertTrue(by_id['p_e']['conflict'])
        self.assertFalse(by_id['p_f']['conflict'])   # same text twice is not a conflict
        self.assertEqual(by_id['p_d']['text'], '')    # no draft
        self.assertEqual(by_id['p_a']['audio_file'], self.episode / 'audio' / 'p_a.wav')

    def test_default_keeps_only_clean_clips(self):
        report = self.build()
        extra = report['extra_data']
        self.assertEqual(extra['candidates'], 7)
        self.assertEqual(extra['kept'], 2)            # a and f
        self.assertEqual(extra['excluded'], {'conflicting_drafts': 1, 'missing_audio': 1, 'audio_issue': 1,
                                             'bracket_marker': 1, 'empty_text': 1})
        train = self.rows(self.out / 'train.jsonl')
        self.assertEqual([r['clip_id'] for r in train], ['b1', 'b2', 'p_a', 'p_f'])
        podcast = train[2]
        self.assertEqual(podcast['audio_path'], 'private_outputs/season/ep01/audio/p_a.wav')
        self.assertEqual((podcast['text'], podcast['recording_id'], podcast['reference_status']),
                         ('naan poren', 'ep01', 'machine_draft'))

    def test_include_cut_keeps_cut_clips(self):
        report = self.build(include_cut=True)
        self.assertEqual(report['extra_data']['kept'], 3)
        self.assertNotIn('audio_issue', report['extra_data']['excluded'])
        self.assertIn('p_b', [r['clip_id'] for r in self.rows(self.out / 'train.jsonl')])

    def test_validation_and_test_are_copied_unchanged_and_base_is_untouched(self):
        before = {p.name: p.read_bytes() for p in self.base.iterdir()}
        self.build()
        for name in ('val.jsonl', 'val_review.csv', 'test.jsonl', 'test_report.json'):
            self.assertEqual((self.out / name).read_bytes(), before[name])
        self.assertEqual({p.name: p.read_bytes() for p in self.base.iterdir()}, before)

    def test_report_matches_the_written_files(self):
        report = self.build()
        written = json.loads((self.out / 'split_report.json').read_text(encoding='utf-8'))
        self.assertEqual(written, report)
        self.assertEqual((report['train_clips'], report['kept'], report['base_split']), (4, 5, 'base'))
        self.assertEqual(report['base_train_sha256'], 'base-sha')
        self.assertEqual(report['val_sha256'], 'val-sha')
        self.assertNotEqual(report['train_sha256'], 'base-sha')
        self.assertEqual(report['train_speakers'], 2)   # s1 and the podcast speaker

    def test_dry_run_writes_nothing(self):
        report = self.build(dry_run=True)
        self.assertEqual(report['extra_data']['kept'], 2)
        self.assertFalse(self.out.exists())

    def test_refuses_existing_output_and_outside_private_outputs(self):
        self.build()
        with self.assertRaises(ValueError):
            self.build()
        with self.assertRaises(ValueError):
            build_merged_split(self.season, self.base, self.root / 'elsewhere', self.root)

    def test_refuses_a_clip_id_already_in_the_base_split(self):
        rows = self.rows(self.base / 'val.jsonl')
        rows[0]['clip_id'] = 'p_a'
        dump_jsonl(self.base / 'val.jsonl', rows)
        with self.assertRaises(ValueError):
            self.build()
        self.assertFalse(self.out.exists())


if __name__ == '__main__':
    unittest.main()
