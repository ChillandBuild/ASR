"""Data contract and split audit (PRD 3.2 and 3.5). Synthetic records only."""
import unittest

from tanglish_asr.data_contract import (check_final_references, check_records, connected_groups,
                                        split_collisions)


def clip(clip_id, split, **extra):
    row = {'clip_id': clip_id, 'source_id': 'src', 'source_revision': 'r1', 'recording_id': f'rec_{clip_id}',
           'session_id': f'ses_{clip_id}', 'speaker_ids': [f'spk_{clip_id}'], 'start_ms': 0, 'end_ms': 1000,
           'audio_hash': f'hash_{clip_id}', 'duration_s': 1.0, 'domain': 'calls', 'consent_id': 'k1',
           'split': split, 'split_version': 'v1'}
    row.update(extra)
    return row


CONSENT = {'k1': {'training', 'evaluation'}, 'k2': {'training'}}


class RecordTest(unittest.TestCase):
    def test_good_records_pass(self):
        self.assertEqual(check_records('audio', [clip('a', 'train'), clip('b', 'test')], CONSENT), [])

    def test_missing_field_duplicate_key_and_unpermitted_use(self):
        broken = clip('a', 'train')
        del broken['audio_hash']
        problems = check_records('audio', [broken, clip('a', 'test', consent_id='k2')], CONSENT)
        text = ' | '.join(problems)
        self.assertIn('audio_hash', text)
        self.assertIn('duplicate', text)
        self.assertIn('evaluation', text)

    def test_unknown_must_be_written_out(self):
        problems = check_records('audio', [clip('a', 'train', domain='')], CONSENT)
        self.assertIn('domain', problems[0])
        self.assertEqual(check_records('audio', [clip('a', 'train', domain='unknown')], CONSENT), [])

    def test_run_and_prediction_kinds(self):
        self.assertIn('seed', ' '.join(check_records('run', [{'run_id': 'r'}])))
        self.assertIn('raw_text', ' '.join(check_records('prediction', [{'run_id': 'r', 'clip_id': 'c'}])))
        with self.assertRaises(ValueError):
            check_records('nope', [])

    def test_draft_only_reference_cannot_be_final(self):
        annotations = [{'clip_id': 'a', 'origin': 'machine_draft', 'status': 'locked'},
                       {'clip_id': 'b', 'origin': 'human', 'status': 'locked'}]
        self.assertEqual(check_final_references(['a', 'b', 'c'], annotations), ['a', 'c'])


class SplitTest(unittest.TestCase):
    def test_clean_split_has_no_collisions(self):
        self.assertEqual(split_collisions([clip('a', 'train'), clip('b', 'test')]), [])

    def test_shared_session_is_caught(self):
        rows = [clip('a', 'train', session_id='s'), clip('b', 'test', session_id='s')]
        self.assertEqual(split_collisions(rows)[0]['clips'], ['a', 'b'])

    def test_chain_through_speaker_then_audio_hash_connects_groups(self):
        rows = [clip('a', 'train', speaker_ids=['x']),
                clip('b', 'train', speaker_ids=['x'], audio_hash='h'),
                clip('c', 'test', audio_hash='h')]
        self.assertEqual(split_collisions(rows)[0]['splits'], ['test', 'train'])
        self.assertEqual(len(set(connected_groups(rows).values())), 1)

    def test_overlapping_source_segments_connect_but_adjacent_ones_do_not(self):
        base = dict(recording_id='long')
        overlap = [clip('a', 'train', start_ms=0, end_ms=2000, **base),
                   clip('b', 'test', start_ms=1500, end_ms=3000, **base)]
        self.assertTrue(split_collisions(overlap))
        apart = [clip('a', 'train', start_ms=0, end_ms=1000, **base),
                 clip('b', 'train', start_ms=1000, end_ms=2000, **base)]
        self.assertEqual(len(set(connected_groups(apart).values())), 1)  # same recording

    def test_unknown_values_never_connect_clips(self):
        rows = [clip('a', 'train', session_id='unknown', speaker_ids=['unknown']),
                clip('b', 'test', session_id='unknown', speaker_ids=['unknown'])]
        self.assertEqual(split_collisions(rows), [])


if __name__ == '__main__':
    unittest.main()
