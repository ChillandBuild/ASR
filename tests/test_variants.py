"""Variant-aware WER (PRD 6.2). Synthetic data only."""
import unittest

from tanglish_asr.variants import build_reference, score_variants, variant_errors


class VariantErrorsTest(unittest.TestCase):
    def test_any_accepted_form_of_a_span_costs_nothing(self):
        reference = build_reference('naan office-ku poren', [{'span': 'office ku', 'accept': ['officeku']}])
        self.assertEqual(variant_errors(reference, 'naan office ku poren')['errors'], 0)
        self.assertEqual(variant_errors(reference, 'naan officeku poren')['errors'], 0)

    def test_denominator_is_the_canonical_reference(self):
        reference = build_reference('naan office ku poren', [{'span': 'office ku', 'accept': ['officeku']}])
        self.assertEqual(variant_errors(reference, 'naan officeku poren')['reference_units'], 4)

    def test_meaning_change_that_is_not_listed_is_an_error(self):
        reference = build_reference('enaku venum', [{'span': 'enaku', 'accept': ['enakku']}])
        counts = variant_errors(reference, 'enakku venam')
        self.assertEqual((counts['errors'], counts['substitutions']), (1, 1))

    def test_linked_span_alternatives_are_never_mixed(self):
        reference = build_reference('avan vandhan', [{'span': 'avan vandhan', 'accept': ['avanga vandhanga']}])
        self.assertEqual(variant_errors(reference, 'avanga vandhanga')['errors'], 0)
        self.assertEqual(variant_errors(reference, 'avanga vandhan')['errors'], 1)

    def test_insertions_and_deletions_are_counted(self):
        reference = build_reference('sari da', [])
        self.assertEqual(variant_errors(reference, 'sari')['deletions'], 1)
        self.assertEqual(variant_errors(reference, 'sari da da')['insertions'], 1)

    def test_span_missing_from_reference_or_overlapping_is_refused(self):
        with self.assertRaises(ValueError):
            build_reference('sari da', [{'span': 'illa', 'accept': ['ila']}])
        with self.assertRaises(ValueError):
            build_reference('a b c', [{'span': 'a b', 'accept': ['x']}, {'span': 'b c', 'accept': ['y']}])


class ScoreVariantsTest(unittest.TestCase):
    def test_corpus_totals(self):
        pairs = [('Sari, da.', 'sari da'), ('ippo vaa', 'ippa vaa')]
        variants = [[], [{'span': 'ippo', 'accept': ['ippa']}]]
        self.assertEqual(score_variants(pairs, variants)['wer'], 0.0)
        self.assertEqual(score_variants(pairs, [[], []])['wer'], 0.25)

    def test_unequal_lengths_are_refused(self):
        with self.assertRaises(ValueError):
            score_variants([('a', 'a')], [])


if __name__ == '__main__':
    unittest.main()
