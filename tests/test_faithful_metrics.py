"""Per-category measures over human-marked spans (PRD 6.2)."""
import unittest

from tanglish_asr.faithful_metrics import clip_outcomes, summarise


def span(category, text, **extra):
    return {'category': category, 'text': text, **extra}


class OutcomeTest(unittest.TestCase):
    def outcomes(self, reference, hypothesis, *spans):
        return [row['outcome'] for row in clip_outcomes(reference, hypothesis, list(spans))]

    def test_preserved_rewritten_deleted_and_substituted(self):
        marked = span('spoken_form', 'veetla', rewrite=['veettil'])
        self.assertEqual(self.outcomes('naan veetla iruken', 'naan veetla iruken', marked), ['preserved'])
        self.assertEqual(self.outcomes('naan veetla iruken', 'naan veettil iruken', marked), ['rewritten'])
        self.assertEqual(self.outcomes('naan veetla iruken', 'naan iruken', marked), ['deleted'])
        self.assertEqual(self.outcomes('naan veetla iruken', 'naan vera iruken', marked), ['other'])

    def test_multi_word_span_and_accepted_variant(self):
        marked = span('english', 'team meeting', accept=['team meetings'])
        self.assertEqual(self.outcomes('innaiku team meeting irukku', 'innaiku team meetings irukku', marked),
                         ['preserved'])
        self.assertEqual(self.outcomes('innaiku team meeting irukku', 'innaiku meeting irukku', marked),
                         ['other'])

    def test_repeated_word_is_matched_by_occurrence(self):
        second = span('negation', 'illa', occurrence=1)
        self.assertEqual(self.outcomes('illa da illa', 'illa da aama', second), ['other'])

    def test_missing_span_is_refused(self):
        with self.assertRaises(ValueError):
            clip_outcomes('sari da', 'sari da', [span('english', 'office')])


class SummaryTest(unittest.TestCase):
    def test_rates_keep_deletions_separate_from_rewrites(self):
        rows = [{'category': 'spoken_form', 'outcome': outcome}
                for outcome in ('preserved', 'rewritten', 'deleted', 'other')]
        summary = summarise(rows)['spoken_form']
        self.assertEqual(summary['eligible'], 4)
        self.assertEqual(summary['rewritten_rate'], 0.25)
        self.assertEqual(summary['deleted'], 1)
        self.assertEqual(summary['preserved_rate'], 0.25)


if __name__ == '__main__':
    unittest.main()
