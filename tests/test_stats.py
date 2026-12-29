"""Paired statistics and listener-preference analysis (PRD 6.1, 6.4)."""
import unittest

from tanglish_asr.stats import (decide, holm, krippendorff_alpha, paired_bootstrap, percent_agreement,
                                preference, zero_count_upper_bound)

# clip id -> (errors, reference words)
A = {'c1': (1, 10), 'c2': (2, 10), 'c3': (0, 10)}
B = {'c1': (3, 10), 'c2': (2, 10), 'c3': (4, 10)}
GROUPS = {'c1': 's1', 'c2': 's1', 'c3': 's2'}


class BootstrapTest(unittest.TestCase):
    def test_point_difference_is_ratio_of_totals(self):
        result = paired_bootstrap(A, B, GROUPS, draws=200, seed=1)
        self.assertAlmostEqual(result['difference'], 3 / 30 - 9 / 30)
        self.assertEqual(result['groups'], 2)
        self.assertLessEqual(result['low'], result['difference'])
        self.assertGreaterEqual(result['high'], result['difference'])

    def test_identical_systems_give_exactly_zero(self):
        result = paired_bootstrap(A, A, GROUPS, draws=200, seed=1)
        self.assertEqual((result['difference'], result['low'], result['high']), (0.0, 0.0, 0.0))

    def test_unmatched_ids_are_refused(self):
        with self.assertRaises(ValueError):
            paired_bootstrap(A, {'c1': (1, 10)}, GROUPS)
        with self.assertRaises(ValueError):
            paired_bootstrap(A, B, {'c1': 's1'})


def rating(clip, judge, choice):
    return {'clip_id': clip, 'judge_id': judge, 'choice': choice}


class PreferenceTest(unittest.TestCase):
    def test_averages_judges_then_clips_then_groups(self):
        ratings = [rating('c1', 'j1', 'first'), rating('c1', 'j2', 'first'),  # clip 1.0
                   rating('c2', 'j1', 'second'),                             # clip 0.0
                   rating('c3', 'j1', 'equal'), rating('c3', 'j2', 'unjudgeable')]  # clip 0.5
        result = preference(ratings, GROUPS, draws=100, seed=1)
        self.assertAlmostEqual(result['score'], (0.5 + 0.5) / 2)
        self.assertEqual(result['counts']['equal'], 1)
        self.assertEqual(result['counts']['unjudgeable'], 1)

    def test_both_ties_score_half_and_unknown_choice_is_refused(self):
        result = preference([rating('c1', 'j1', 'both_wrong')], GROUPS, draws=10, seed=1)
        self.assertEqual(result['score'], 0.5)
        with self.assertRaises(ValueError):
            preference([rating('c1', 'j1', 'maybe')], GROUPS)

    def test_repeated_judgement_is_refused(self):
        with self.assertRaises(ValueError):
            preference([rating('c1', 'j1', 'first'), rating('c1', 'j1', 'first')], GROUPS)

    def test_decision_needs_interval_margin_and_meaning_errors_together(self):
        good = {'score': 0.65, 'low': 0.55}
        self.assertTrue(decide(good, 0.01, min_score=0.60, meaning_margin=0.02)['superior'])
        self.assertFalse(decide(good, 0.03, min_score=0.60, meaning_margin=0.02)['superior'])
        self.assertFalse(decide({'score': 0.65, 'low': 0.49}, 0.01, min_score=0.60,
                                meaning_margin=0.02)['superior'])


class AgreementTest(unittest.TestCase):
    def test_perfect_and_chance_agreement(self):
        self.assertEqual(krippendorff_alpha([['a', 'a'], ['b', 'b']]), 1.0)
        # one disagreement in four units of two raters: alpha = 1 - 7 * 2 / (2 * 3 * 5) = 8/15
        units = [['a', 'a'], ['a', 'a'], ['b', 'b'], ['a', 'b']]
        self.assertAlmostEqual(krippendorff_alpha(units), 8 / 15)
        self.assertEqual(percent_agreement(units), 0.75)

    def test_single_category_has_no_defined_alpha(self):
        self.assertIsNone(krippendorff_alpha([['a', 'a'], ['a', 'a']]))

    def test_holm_adjustment_is_monotone(self):
        adjusted = holm({'x': 0.01, 'y': 0.04, 'z': 0.03})
        self.assertAlmostEqual(adjusted['x'], 0.03)
        self.assertAlmostEqual(adjusted['z'], 0.06)
        self.assertAlmostEqual(adjusted['y'], 0.06)

    def test_zero_count_bound(self):
        self.assertAlmostEqual(zero_count_upper_bound(100), 1 - 0.05 ** (1 / 100))


if __name__ == '__main__':
    unittest.main()
