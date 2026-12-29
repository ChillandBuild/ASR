"""Commands over stored predictions: conversion, prediction rows, paired comparison."""
import json
import tempfile
import unittest
from pathlib import Path

from tanglish_asr.data_contract import check_records
from tanglish_asr.study import compare, convert_result, main, prediction_rows

SPLIT = [{'clip_id': 'c1', 'text': 'naan varen', 'duration_s': 2.0, 'speaker_id': 's1'},
         {'clip_id': 'c2', 'text': 'sari da', 'duration_s': 1.0, 'speaker_id': 's2'}]


def result(*texts):
    return {'model': 'm', 'output_script': 'tamil',
            'predictions': [{'clip_id': r['clip_id'], 'prediction': t} for r, t in zip(SPLIT, texts)]}


class StudyTest(unittest.TestCase):
    def test_conversion_keeps_the_raw_output_and_the_source_untouched(self):
        source = result('நான் வரேன்', 'சரி டா')
        converted = convert_result(source)
        self.assertEqual(converted['predictions'][0]['prediction'], 'naan varen')
        self.assertEqual(converted['predictions'][0]['raw_prediction'], 'நான் வரேன்')
        self.assertEqual(converted['converter_version'], 'rules-v1')
        self.assertEqual(converted['output_script'], 'roman')
        self.assertEqual(source['predictions'][0]['prediction'], 'நான் வரேன்')

    def test_prediction_rows_meet_the_contract_and_keep_failures(self):
        source = convert_result(result('நான் வரேன்', ''))
        source['predictions'][1]['error'] = 'TimeoutError: x'
        rows = prediction_rows(source, SPLIT, run_id='run1', reference_version='drafts')
        self.assertEqual(check_records('prediction', rows), [])
        self.assertEqual(rows[1]['failure'], 'TimeoutError: x')
        self.assertEqual(rows[1]['error_counts']['deletions'], 2)
        self.assertEqual(rows[0]['raw_text'], 'நான் வரேன்')

    def test_compare_reports_paired_difference_by_speaker(self):
        report = compare(result('naan varen', 'sari da'), result('naan vare', 'sari'), SPLIT, draws=100)
        self.assertEqual(report['a']['wer'], 0.0)
        self.assertEqual(report['b']['wer'], 0.5)
        self.assertEqual(report['paired']['difference'], -0.5)
        self.assertEqual(report['paired']['groups'], 2)

    def test_missing_clip_is_refused(self):
        short = result('naan varen', 'sari da')
        short['predictions'].pop()
        with self.assertRaises(ValueError):
            compare(short, result('a', 'b'), SPLIT)

    def test_agreement_command_reads_two_sheets(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'a.csv').write_text('item,transcript\ni1,sari da\ni2,ippo vaa\n', encoding='utf-8')
            (root / 'b.csv').write_text('item,transcript\ni1,sari da\ni2,ippa vaa\n', encoding='utf-8')
            main(['agreement', '--a', str(root / 'a.csv'), '--b', str(root / 'b.csv'), '--out', str(root / 'r.json')])
            report = json.loads((root / 'r.json').read_text(encoding='utf-8'))
            self.assertEqual((report['wer'], report['to_adjudicate']), (0.25, ['i2']))

    def test_tasks_command_copies_renamed_audio_and_keeps_the_key_apart(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            split = [dict(r, audio_path=str(root / f"{r['clip_id']}.wav")) for r in SPLIT]
            for record in split:
                Path(record['audio_path']).write_bytes(record['clip_id'].encode())
            (root / 'split.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in split), encoding='utf-8')
            (root / 'subset.csv').write_text('item,clip_id\nitem_001,c2\n', encoding='utf-8')
            (root / 'a.json').write_text(json.dumps(result('one c1', 'one c2')), encoding='utf-8')
            (root / 'b.json').write_text(json.dumps(result('two c1', 'two c2')), encoding='utf-8')
            args = ['tasks', '--split', str(root / 'split.jsonl'), '--a', str(root / 'a.json'),
                    '--b', str(root / 'b.json'), '--subset', str(root / 'subset.csv'),
                    '--out_dir', str(root / 'listen'), '--key', str(root / 'key.csv')]
            main(args)
            sheet = (root / 'listen/comparison.csv').read_text(encoding='utf-8-sig')
            self.assertNotIn('c1', sheet.replace('one c2', '').replace('two c2', ''))
            self.assertEqual((root / 'listen/audio/cmp_001.wav').read_bytes(), b'c2')
            self.assertIn('c2', (root / 'key.csv').read_text(encoding='utf-8-sig'))
            with self.assertRaises(ValueError):
                main(args[:-1] + [str(root / 'listen/key.csv')])

    def test_audit_command_fails_on_a_shared_speaker(self):
        with tempfile.TemporaryDirectory() as folder:
            rows = [{'clip_id': c, 'source_id': 's', 'source_revision': 'r', 'recording_id': c, 'session_id': c,
                     'speaker_ids': ['same'], 'start_ms': 0, 'end_ms': 1, 'audio_hash': c, 'duration_s': 1.0,
                     'domain': 'unknown', 'consent_id': 'k', 'split': split, 'split_version': 'v'}
                    for c, split in (('a', 'train'), ('b', 'test'))]
            path = Path(folder) / 'audio.jsonl'
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
            self.assertEqual(main(['audit', '--records', str(path)]), 1)

    def test_compare_command_writes_once(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            split = root / 'split.jsonl'
            split.write_text(''.join(json.dumps(r) + '\n' for r in SPLIT), encoding='utf-8')
            (root / 'a.json').write_text(json.dumps(result('naan varen', 'sari da')), encoding='utf-8')
            args = ['compare', '--split', str(split), '--a', str(root / 'a.json'), '--b', str(root / 'a.json'),
                    '--out', str(root / 'report.json')]
            main(args)
            report = json.loads((root / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(report['paired']['difference'], 0.0)
            with self.assertRaises(FileExistsError):
                main(args)


if __name__ == '__main__':
    unittest.main()
