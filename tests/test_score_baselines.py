"""Offline tests for the comparison scorer. Synthetic data only."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from tanglish_asr.score_baselines import (load_candidates, markdown_table, parse_result_argument,
                                          score_result)
from tanglish_asr.tolerant import similarity

SPLIT = [
    {'clip_id': 'c1', 'text': 'Naan panrom.', 'duration_s': 2.0},
    {'clip_id': 'c2', 'text': 'sari da', 'duration_s': 1.0},
]
CANDIDATES = {'c1': {'tamil_reference': 'நான் பண்றோம்', 'source_split': 'valid'},
              'c2': {'tamil_reference': 'சரி டா', 'source_split': 'train'}}


def by_similarity(reference_word, hypothesis_word, threshold, measure):
    return similarity(reference_word, hypothesis_word, measure) >= threshold


def result(predictions, **extra):
    return {'model': 'm', 'split': 's', 'split_sha256': 'x',
            'predictions': [{'clip_id': c, 'prediction': p, **extra} for c, p in predictions]}


class ScoreResultTest(unittest.TestCase):
    def test_roman_view_with_cleanup_and_subset(self):
        row = score_result('bodhan', 'roman', result([('c1', 'naan pandrom'), ('c2', 'sari')]),
                           SPLIT, CANDIDATES, rule=by_similarity)
        # cleaned refs: 'naan panrom' / 'sari da' -> 1 substitution + 1 deletion of 4 words.
        self.assertAlmostEqual(row['wer'], 2 / 4)
        self.assertAlmostEqual(row['tolerant_wer'], 1 / 4)  # panrom/pandrom is 0.857
        self.assertEqual(row['subset_clips'], 1)
        self.assertAlmostEqual(row['subset_wer'], 1 / 2)
        self.assertAlmostEqual(row['subset_tolerant_wer'], 0.0)
        self.assertEqual(row['roman_fraction'], 1.0)

    def test_tamil_view_uses_indicvoices_transcript(self):
        row = score_result('conformer', 'tamil', result([('c1', 'நான் பண்றோம்'), ('c2', 'சரி டா')]),
                           SPLIT, CANDIDATES, rule=by_similarity)
        self.assertEqual(row['wer'], 0.0)
        self.assertEqual(row['roman_fraction'], 0.0)

    def test_word_cap_applies_to_every_model(self):
        looping = ' '.join(['sari'] * 100)
        row = score_result('loop', 'roman', result([('c1', 'naan panrom'), ('c2', looping)], capped=False),
                           SPLIT, CANDIDATES, rule=by_similarity)
        self.assertEqual(row['word_capped'], 1)
        self.assertEqual(row['token_capped'], 0)
        # c2 keeps word_cap(1.0) = 16 words: 'sari' matches, 'da' substituted, 14 insertions.
        self.assertEqual(row['word_errors']['insertions'], 14)

    def test_missing_clips_need_allow_partial(self):
        partial = result([('c1', 'naan panrom')])
        with self.assertRaises(ValueError):
            score_result('smoke', 'roman', partial, SPLIT, CANDIDATES, rule=by_similarity)
        row = score_result('smoke', 'roman', partial, SPLIT, CANDIDATES, allow_partial=True, rule=by_similarity)
        self.assertEqual(row['clips'], 1)

    def test_unknown_and_duplicate_clips_are_refused(self):
        with self.assertRaises(ValueError):
            score_result('x', 'roman', result([('c9', 'a'), ('c1', 'b'), ('c2', 'c')]), SPLIT, CANDIDATES,
                         rule=by_similarity)
        with self.assertRaises(ValueError):
            score_result('x', 'roman', result([('c1', 'a'), ('c1', 'b'), ('c2', 'c')]), SPLIT, CANDIDATES,
                         rule=by_similarity)

    def test_failed_clips_are_counted(self):
        rows = result([('c1', 'naan panrom'), ('c2', '')])
        rows['predictions'][1]['error'] = 'RuntimeError: boom'
        self.assertEqual(score_result('x', 'roman', rows, SPLIT, CANDIDATES, rule=by_similarity)['failed_clips'], 1)

    def test_table_has_one_line_per_model(self):
        row = score_result('bodhan', 'roman', result([('c1', 'naan pandrom'), ('c2', 'sari')]),
                           SPLIT, CANDIDATES, rule=by_similarity)
        table = markdown_table([row])
        self.assertIn('| bodhan | roman | 2 | 0.500 | 0.250 |', table)
        self.assertIn('edit@0.8', table)


class InputsTest(unittest.TestCase):
    def test_parse_result_argument(self):
        self.assertEqual(parse_result_argument('a=b/c.json'), ('a', Path('b/c.json')))
        with self.assertRaises(ValueError):
            parse_result_argument('no-equals-sign')

    def test_load_candidates_reads_bom_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'test_candidates.csv'
            with path.open('w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, ['clip_id', 'split', 'source_split', 'source_reference'])
                writer.writeheader()
                writer.writerow({'clip_id': 'c1', 'split': 'test', 'source_split': 'valid',
                                 'source_reference': 'நான்'})
            self.assertEqual(load_candidates(path), {'c1': {'tamil_reference': 'நான்', 'source_split': 'valid'}})


if __name__ == '__main__':
    unittest.main()
