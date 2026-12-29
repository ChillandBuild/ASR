"""Blind comparison tasks and two-annotator agreement (PRD 3.4). Synthetic data only."""
import csv
import tempfile
import unittest
from pathlib import Path

from tanglish_asr.listening import (CHOICES, annotator_agreement, build_comparison, decode_ratings,
                                    leaks, read_sheet, write_sheet)

CLIPS = [{'clip_id': f'clip{i}', 'audio_path': f'private/flex/clip{i}.wav'} for i in range(20)]
FIRST = {f'clip{i}': f'one {i}' for i in range(20)}
SECOND = {f'clip{i}': f'two {i}' for i in range(20)}


class ComparisonTest(unittest.TestCase):
    def test_order_is_random_hidden_and_reproducible(self):
        tasks, key = build_comparison(CLIPS, FIRST, SECOND, seed=3)
        self.assertEqual((tasks, key), build_comparison(CLIPS, FIRST, SECOND, seed=3))
        self.assertEqual({k['a_is'] for k in key}, {'first', 'second'})
        for task in tasks:
            self.assertEqual(set(task), {'item', 'audio', 'transcript_a', 'transcript_b', 'choice', 'notes'})
            self.assertNotIn('clip', task['item'] + task['audio'])

    def test_clip_lists_must_match(self):
        with self.assertRaises(ValueError):
            build_comparison(CLIPS, FIRST, {'clip0': 'x'}, seed=1)

    def test_choices_are_undone_back_to_system_identity(self):
        tasks, key = build_comparison(CLIPS, FIRST, SECOND, seed=3)
        filled = [dict(task, choice='A') for task in tasks]
        ratings = decode_ratings(filled, key, judge_id='j1')
        by_clip = {row['clip_id']: row['choice'] for row in ratings}
        for entry in key:
            self.assertEqual(by_clip[entry['clip_id']], entry['a_is'])
        self.assertIn('both_wrong', CHOICES)
        with self.assertRaises(ValueError):
            decode_ratings([dict(tasks[0], choice='C')], key, judge_id='j1')

    def test_blank_rows_are_skipped_not_guessed(self):
        tasks, key = build_comparison(CLIPS, FIRST, SECOND, seed=3)
        self.assertEqual(decode_ratings(tasks, key, judge_id='j1'), [])


class LeakTest(unittest.TestCase):
    def test_transcription_queue_must_not_carry_hints(self):
        clean = [{'item': 'item_001', 'audio': 'audio/item_001.wav', 'transcript': ''}]
        self.assertEqual(leaks(clean, ['flex', 'turbo', 'clip7']), [])
        dirty = [{'item': 'item_001', 'audio': 'audio/clip7.wav', 'transcript': 'draft', 'model': 'flex'}]
        text = ' | '.join(leaks(dirty, ['flex', 'clip7']))
        for word in ('model', 'transcript', 'clip7'):
            self.assertIn(word, text)


class AgreementTest(unittest.TestCase):
    def test_disagreement_between_independent_transcripts(self):
        a = [{'item': 'i1', 'transcript': 'sari da'}, {'item': 'i2', 'transcript': 'ippo vaa'}]
        b = [{'item': 'i1', 'transcript': 'Sari, da'}, {'item': 'i2', 'transcript': 'ippa vaa'}]
        result = annotator_agreement(a, b)
        self.assertEqual(result['items'], 2)
        self.assertEqual(result['wer'], 0.25)
        self.assertEqual(result['to_adjudicate'], ['i2'])

    def test_unfinished_sheet_is_refused(self):
        a = [{'item': 'i1', 'transcript': ''}]
        with self.assertRaises(ValueError):
            annotator_agreement(a, a)


class SheetTest(unittest.TestCase):
    def test_tamil_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 's.csv'
            write_sheet(path, [{'item': 'i1', 'transcript': 'நான்'}])
            self.assertEqual(read_sheet(path), [{'item': 'i1', 'transcript': 'நான்'}])
            with self.assertRaises(FileExistsError):
                write_sheet(path, [{'item': 'i1', 'transcript': ''}])


if __name__ == '__main__':
    unittest.main()
