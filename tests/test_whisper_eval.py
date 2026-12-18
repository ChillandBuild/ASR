"""Offline tests for Whisper evaluation. Synthetic text only; no model is loaded."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import torch  # noqa: F401
    from transformers import WhisperProcessor  # noqa: F401
except ImportError as error:  # pragma: no cover - depends on the environment
    raise unittest.SkipTest(f'torch/transformers unavailable: {error}')

from tanglish_asr.whisper_eval import (MAX_NEW_TOKENS, borrow_language_tokens, check_output_path, check_references, generate_texts,
                                       load_reviews, score_split, token_cap)

EOT = 50257
PROMPT = [50258, 50287, 50359, 50363]


class FakeTokenizer:
    def convert_tokens_to_ids(self, token):
        return {'<|endoftext|>': EOT}[token]

    def decode(self, ids, skip_special_tokens=True):
        return ' '.join(str(i) for i in ids)


class FakeProcessor:
    tokenizer = FakeTokenizer()


class LoopingModel(torch.nn.Module):
    """First clip repeats token 7 until generation stops; second clip says '1 2 3' and ends."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.max_new_tokens = None

    def generate(self, features, language, task, max_new_tokens):
        self.max_new_tokens = max_new_tokens
        loop = PROMPT + [7] * max_new_tokens
        short = PROMPT + [1, 2, 3] + [EOT] * (max_new_tokens - 3)
        return torch.tensor([loop, short])

REVIEW_FIELDS = ['clip_id', 'audio_path', 'duration_s', 'draft_text', 'corrected_text',
                 'review_status', 'reviewer', 'reviewed_at']


def record(clip_id, text):
    return {'clip_id': clip_id, 'audio_path': f'private_outputs/data/{clip_id}.wav', 'text': text,
            'duration_s': 1.0, 'speaker_id': f'spk-{clip_id}', 'recording_id': f'rec-{clip_id}',
            'reference_status': 'machine_draft'}


class ScoreSplitTests(unittest.TestCase):
    def test_scores_raw_and_cleaned_separately(self):
        result = score_split([record('a', 'Naan varen.')], ['naan varen'])
        self.assertEqual(result['machine_draft_all']['cleaned']['wer'], 0)
        self.assertEqual(result['machine_draft_all']['raw']['wer'], 1.0)
        self.assertIsNone(result['human_reviewed'])

    def test_human_scores_use_only_approved_references(self):
        records = [record('a', 'naan varen'), record('b', 'sari okay')]
        result = score_split(records, ['naan poren', 'sari okay'], {'a': 'naan poren'})
        self.assertEqual(result['human_reviewed']['clips'], 1)
        self.assertEqual(result['human_reviewed']['cleaned']['wer'], 0)
        self.assertEqual(result['machine_draft_all']['cleaned']['wer'], 0.25)

    def test_all_clips_block_is_labelled_as_machine_draft(self):
        result = score_split([record('a', 'naan varen')], ['naan varen'])
        self.assertEqual(result['machine_draft_all']['reference_status'], 'machine_draft')

    def test_empty_review_mapping_gives_no_human_block(self):
        result = score_split([record('a', 'naan varen')], ['naan varen'], {})
        self.assertIsNone(result['human_reviewed'])

    def test_tamil_script_output_is_not_roman_compliant(self):
        self.assertEqual(score_split([record('a', 'naan')], ['நான்'])['roman_compliant_fraction'], 0)

    def test_hypothesis_count_must_match(self):
        with self.assertRaises(ValueError):
            score_split([record('a', 'naan')], [])

    def test_outputs_that_hit_the_length_cap_are_counted(self):
        records = [record('a', 'naan'), record('b', 'varen')]
        self.assertEqual(score_split(records, ['naan', 'varen'], capped=[True, False])['capped_outputs'], 1)
        self.assertIsNone(score_split(records, ['naan', 'varen'])['capped_outputs'])


class LengthCapTests(unittest.TestCase):
    def test_cap_grows_with_clip_length_and_stops_at_the_model_limit(self):
        self.assertEqual(token_cap(1.0), 23)
        self.assertEqual(token_cap(5.0), 75)
        self.assertEqual(token_cap(60.0), MAX_NEW_TOKENS)

    def test_cap_leaves_room_for_the_fastest_real_speech(self):
        # The fastest reference across train, dev and test runs at 12.63 tokens per second.
        for seconds in (0.5, 1.0, 3.0, 10.0, 24.6):
            self.assertGreaterEqual(token_cap(seconds), 12.63 * seconds)

    def test_a_looping_clip_is_cut_at_its_own_cap_and_flagged(self):
        model = LoopingModel()
        texts, capped = generate_texts(model, FakeProcessor(), torch.zeros(2, 80, 3000), [1.0, 5.0])
        # One generate call for the batch, one token past the largest cap so a loop can be detected.
        self.assertEqual(model.max_new_tokens, token_cap(5.0) + 1)
        self.assertEqual(texts[0], ' '.join(['7'] * token_cap(1.0)))
        self.assertEqual(texts[1], '1 2 3')
        self.assertEqual(capped, [True, False])

    def test_a_clip_that_ends_exactly_at_its_cap_is_not_flagged(self):
        cap = token_cap(1.0)

        class ExactModel(LoopingModel):
            def generate(self, features, language, task, max_new_tokens):
                return torch.tensor([PROMPT + [5] * cap + [EOT] * (max_new_tokens - cap)])

        texts, capped = generate_texts(ExactModel(), FakeProcessor(), torch.zeros(1, 80, 3000), [1.0])
        self.assertEqual(texts, [' '.join(['5'] * cap)])
        self.assertEqual(capped, [False])

    def test_durations_must_match_the_batch(self):
        with self.assertRaises(ValueError):
            generate_texts(LoopingModel(), FakeProcessor(), torch.zeros(2, 80, 3000), [1.0])


class LoadReviewsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.records = [record('a', 'naan varen')]

    def tearDown(self):
        self._tmp.cleanup()

    def sheet(self, clip_id='a', draft='naan varen', status='approved', corrected='',
              reviewer='Reviewer One', reviewed_at='2026-12-01T10:00:00+05:30'):
        path = self.dir / f'val_review_{len(list(self.dir.iterdir()))}.csv'
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
            writer.writeheader()
            writer.writerow({'clip_id': clip_id, 'audio_path': f'private_outputs/data/{clip_id}.wav',
                             'duration_s': '1.0', 'draft_text': draft, 'corrected_text': corrected,
                             'review_status': status, 'reviewer': reviewer,
                             'reviewed_at': reviewed_at})
        return path

    def test_pending_and_rejected_rows_are_ignored(self):
        for status in ('pending', 'rejected'):
            self.assertEqual(load_reviews(self.sheet(status=status), self.records), {})

    def test_empty_correction_keeps_the_draft(self):
        self.assertEqual(load_reviews(self.sheet(corrected=''), self.records), {'a': 'naan varen'})

    def test_correction_replaces_the_draft(self):
        self.assertEqual(load_reviews(self.sheet(corrected='naan poren'), self.records),
                         {'a': 'naan poren'})

    def test_approved_row_needs_reviewer_and_timezone(self):
        for kwargs in ({'reviewer': ''}, {'reviewed_at': '2026-12-01T10:00:00'}, {'reviewed_at': ''}):
            with self.assertRaises(ValueError):
                load_reviews(self.sheet(**kwargs), self.records)

    def test_unparseable_or_naive_timestamp_names_the_clip(self):
        records = [record('clip-7', 'naan varen')]
        for stamp in ('2026-12-01 10:00', 'yesterday', ''):
            with self.assertRaisesRegex(ValueError, 'clip-7'):
                load_reviews(self.sheet(clip_id='clip-7', reviewed_at=stamp), records)

    def test_stale_unknown_or_misspelled_rows_fail(self):
        for kwargs in ({'draft': 'changed'}, {'clip_id': 'zz'}, {'status': 'aproved'}):
            with self.assertRaises(ValueError):
                load_reviews(self.sheet(**kwargs), self.records)


class ReferenceCheckTests(unittest.TestCase):
    def test_clean_references_pass(self):
        check_references([record('a', 'naan varen')], {'a': 'naan poren'})
        check_references([record('a', 'naan varen')], None)

    def test_record_text_empty_after_cleanup_names_the_clip(self):
        with self.assertRaisesRegex(ValueError, 'bad-clip'):
            check_references([record('good', 'naan varen'), record('bad-clip', ' ... ')], None)

    def test_approved_review_text_empty_after_cleanup_names_the_clip(self):
        with self.assertRaisesRegex(ValueError, 'a'):
            check_references([record('a', 'naan varen')], {'a': '?!'})


class OutputPathTests(unittest.TestCase):
    def test_output_must_be_inside_private_outputs_and_not_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'private_outputs').mkdir()
            check_output_path(root, root / 'private_outputs' / 'eval.json')
            with self.assertRaises(ValueError):
                check_output_path(root, root / 'eval.json')
            existing = root / 'private_outputs' / 'old.json'
            existing.write_text('{}', encoding='utf-8')
            with self.assertRaises(ValueError):
                check_output_path(root, existing)



class BorrowLanguageTokensTest(unittest.TestCase):
    """vasista22/whisper-tamil-large-v2 was saved by transformers 4.27 without a language table."""

    SOURCE = {'lang_to_id': {'<|ta|>': 50287}, 'task_to_id': {'transcribe': 50359},
              'no_timestamps_token_id': 50363, 'is_multilingual': True}

    def test_missing_keys_are_copied(self):
        from types import SimpleNamespace
        old = SimpleNamespace(suppress_tokens=[])
        borrow_language_tokens(old, SimpleNamespace(**self.SOURCE))
        self.assertEqual(old.lang_to_id, {'<|ta|>': 50287})
        self.assertEqual(old.no_timestamps_token_id, 50363)

    def test_matching_keys_are_left_alone(self):
        from types import SimpleNamespace
        current = SimpleNamespace(**self.SOURCE)
        borrow_language_tokens(current, SimpleNamespace(**self.SOURCE))
        self.assertEqual(current.task_to_id, {'transcribe': 50359})

    def test_conflicting_token_numbering_is_refused(self):
        from types import SimpleNamespace
        current = SimpleNamespace(**{**self.SOURCE, 'no_timestamps_token_id': 1})
        with self.assertRaises(ValueError):
            borrow_language_tokens(current, SimpleNamespace(**self.SOURCE))


if __name__ == '__main__':
    unittest.main()
