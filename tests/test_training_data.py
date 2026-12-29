"""Parallel labels (PRD 3.3) and the B0-B3 training objective (PRD 5). Synthetic data only."""
import math
import unittest

from tanglish_asr.training_objective import (check_pair, parallel_labels, preference_loss, sample_reference)


class ParallelLabelTest(unittest.TestCase):
    def test_formal_differs_only_at_recorded_spans(self):
        rows = parallel_labels('நான் வீட்ல work பண்றேன்',
                               [{'spoken': 'வீட்ல', 'formal': 'வீட்டில்', 'reason': 'locative'}])
        self.assertEqual(rows['F'], 'நான் வீட்டில் work பண்றேன்')
        self.assertEqual(rows['C(S)'], 'naan veetla work panren')
        self.assertEqual(rows['C(F)'], 'naan veettil work panren')

    def test_change_needs_a_reason_and_a_real_span(self):
        with self.assertRaises(ValueError):
            parallel_labels('நான்', [{'spoken': 'வீட்ல', 'formal': 'வீட்டில்', 'reason': 'locative'}])
        with self.assertRaises(ValueError):
            parallel_labels('நான்', [{'spoken': 'நான்', 'formal': 'யான்', 'reason': ''}])


class SamplingTest(unittest.TestCase):
    def test_duplicates_add_no_weight_and_choice_is_reproducible(self):
        forms = ['ippo vaa', 'ippa vaa']
        picks = [sample_reference('c1', forms, epoch, seed=17) for epoch in range(200)]
        doubled = [sample_reference('c1', forms + ['ippo vaa'], epoch, seed=17) for epoch in range(200)]
        self.assertEqual(picks, doubled)
        self.assertEqual(set(picks), set(forms))


class LossTest(unittest.TestCase):
    PAIR = {'preferred': [-0.1, -0.1], 'rejected': [-2.0, -2.0]}

    def test_zero_weight_equals_supervised_loss(self):
        self.assertEqual(preference_loss(1.5, [self.PAIR], weight=0.0, margin=1.0), 1.5)
        self.assertEqual(preference_loss(1.5, [], weight=0.5, margin=1.0), 1.5)

    def test_formula_uses_mean_token_log_probability(self):
        expected = 1.5 + 0.5 * math.log1p(math.exp(1.0 - 1.9))
        self.assertAlmostEqual(preference_loss(1.5, [self.PAIR], weight=0.5, margin=1.0), expected)

    def test_scoring_the_preferred_text_higher_lowers_the_loss(self):
        wrong = {'preferred': self.PAIR['rejected'], 'rejected': self.PAIR['preferred']}
        self.assertLess(preference_loss(0, [self.PAIR], weight=1, margin=1),
                        preference_loss(0, [wrong], weight=1, margin=1))

    def test_negative_weight_and_empty_transcript_are_refused(self):
        with self.assertRaises(ValueError):
            preference_loss(1, [], weight=-1, margin=1)
        with self.assertRaises(ValueError):
            preference_loss(1, [{'preferred': [], 'rejected': [-1]}], weight=1, margin=1)


class PairTest(unittest.TestCase):
    def pair(self, **extra):
        row = {'clip_id': 'c', 'split': 'train', 'preferred': 'enaku venum', 'rejected': 'enaku venam',
               'error_type': 'negation', 'reviewer': 'r1', 'justification': 'speaker says venum'}
        row.update(extra)
        return row

    def test_reviewed_training_pair_passes(self):
        self.assertEqual(check_pair(self.pair()), [])

    def test_held_out_unreviewed_or_identical_pairs_fail(self):
        self.assertTrue(check_pair(self.pair(split='test')))
        self.assertTrue(check_pair(self.pair(reviewer='')))
        self.assertTrue(check_pair(self.pair(rejected='Enaku venum.')))
        self.assertTrue(check_pair(self.pair(error_type='style')))


if __name__ == '__main__':
    unittest.main()
