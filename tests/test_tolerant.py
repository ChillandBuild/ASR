"""Offline tests for spelling-tolerant WER and the word cap. Synthetic text only."""
import random
import unittest

from tanglish_asr.evaluate import edit_counts
from tanglish_asr.tolerant import (WORD_MARGIN, WORDS_PER_SECOND, align, cap_words, is_spelling_variant,
                                   score_tolerant, similarity, word_cap)


def forgive_everything(reference_word, hypothesis_word, threshold, measure):
    return True


def forgive_nothing(reference_word, hypothesis_word, threshold, measure):
    return False


def forgive_by_similarity(reference_word, hypothesis_word, threshold, measure):
    return similarity(reference_word, hypothesis_word, measure) >= threshold


class AlignTest(unittest.TestCase):
    def test_counts_match_edit_counts_on_random_texts(self):
        generator = random.Random(7)
        vocabulary = ['a', 'b', 'c', 'd']
        for _ in range(500):
            reference = [generator.choice(vocabulary) for _ in range(generator.randint(0, 7))]
            hypothesis = [generator.choice(vocabulary) for _ in range(generator.randint(0, 7))]
            steps = align(reference, hypothesis)
            expected = edit_counts(reference, hypothesis)
            got = {'substitutions': sum(s[0] == 'substitute' for s in steps),
                   'deletions': sum(s[0] == 'delete' for s in steps),
                   'insertions': sum(s[0] == 'insert' for s in steps),
                   'reference_units': len(reference)}
            self.assertEqual(got, expected, (reference, hypothesis))
            self.assertEqual([s[1] for s in steps if s[1] is not None], reference)
            self.assertEqual([s[2] for s in steps if s[2] is not None], hypothesis)

    def test_pairs_each_substitution_with_its_words(self):
        steps = align('naan veetla irukken'.split(), 'naan veetil irukken da'.split())
        self.assertEqual(steps, [('equal', 'naan', 'naan'), ('substitute', 'veetla', 'veetil'),
                                 ('equal', 'irukken', 'irukken'), ('insert', None, 'da')])


class SimilarityTest(unittest.TestCase):
    def test_edit_measure(self):
        self.assertAlmostEqual(similarity('pandrom', 'panrom'), 1 - 1 / 7)
        self.assertAlmostEqual(similarity('veetla', 'veetil'), 1 - 2 / 6)
        self.assertEqual(similarity('same', 'same'), 1.0)

    def test_difflib_measure_is_more_lenient_on_formalisation(self):
        self.assertGreaterEqual(similarity('veetla', 'veetil', 'difflib'), 0.8)
        self.assertLess(similarity('veetla', 'veetil', 'edit'), 0.8)

    def test_unknown_measure_is_refused(self):
        with self.assertRaises(ValueError):
            similarity('a', 'b', 'jaro')


class ScoreTolerantTest(unittest.TestCase):
    PAIRS = [('ippo naan pandrom', 'ippa naan panrom'), ('veetla irukken', 'veetil irukken'),
             ('sari da', 'sari')]

    def test_plain_wer_matches_edit_counts(self):
        result = score_tolerant(self.PAIRS, rule=forgive_nothing)
        # ippo/ippa, pandrom/panrom and veetla/veetil are substitutions; 'da' is deleted.
        self.assertEqual(result['word_errors'], {'substitutions': 3, 'deletions': 1, 'insertions': 0,
                                                 'reference_units': 7})
        self.assertAlmostEqual(result['wer'], 4 / 7)
        self.assertEqual(result['tolerant']['edit@0.8'], {'wer': 4 / 7, 'near_miss_substitutions': 0})

    def test_forgiven_substitutions_leave_deletions_counted(self):
        result = score_tolerant(self.PAIRS, rule=forgive_everything)
        self.assertEqual(result['tolerant']['edit@0.8'], {'wer': 1 / 7, 'near_miss_substitutions': 3})

    def test_every_measure_and_threshold_is_reported(self):
        result = score_tolerant(self.PAIRS, rule=forgive_by_similarity)
        self.assertEqual(set(result['tolerant']),
                         {f'{m}@{t}' for m in ('edit', 'difflib') for t in (0.7, 0.8, 0.9)})
        # Only pandrom/panrom (0.857) passes edit@0.8; difflib@0.8 also passes veetla/veetil.
        self.assertEqual(result['tolerant']['edit@0.8']['near_miss_substitutions'], 1)
        self.assertEqual(result['tolerant']['difflib@0.8']['near_miss_substitutions'], 2)

    def test_empty_reference_is_refused(self):
        with self.assertRaises(ValueError):
            score_tolerant([(' ', 'x')], rule=forgive_nothing)


class WordCapTest(unittest.TestCase):
    def test_cap_grows_with_duration(self):
        self.assertEqual(word_cap(10.0), WORDS_PER_SECOND * 10 + WORD_MARGIN)
        self.assertEqual(word_cap(0.5), 3 + WORD_MARGIN)

    def test_loop_is_cut_and_flagged(self):
        text, capped = cap_words(' '.join(['vice'] * 101), 1.0)
        self.assertTrue(capped)
        self.assertEqual(len(text.split()), word_cap(1.0))

    def test_normal_text_is_untouched(self):
        self.assertEqual(cap_words('naan varen', 1.0), ('naan varen', False))

    def test_nonpositive_duration_is_refused(self):
        with self.assertRaises(ValueError):
            word_cap(0)


class SpellingVariantRuleTest(unittest.TestCase):
    """The forgive-or-not rule agreed on 2026-12-18: edit similarity at or above the threshold."""

    def test_close_spelling_is_forgiven(self):
        self.assertTrue(is_spelling_variant('pandrom', 'panrom', 0.8))

    def test_formalisation_is_not_forgiven(self):
        self.assertFalse(is_spelling_variant('veetla', 'veetil', 0.8))
        self.assertFalse(is_spelling_variant('schoolla', 'schoolil', 0.8))

    def test_different_word_is_not_forgiven(self):
        self.assertFalse(is_spelling_variant('laam', 'ellaam', 0.8))


if __name__ == '__main__':
    unittest.main()
