"""Offline tests for the non-Whisper baseline runner. No model or audio is loaded."""
import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch  # noqa: F401  (whisper_eval imports torch)
except ImportError as error:  # pragma: no cover - depends on the environment
    raise unittest.SkipTest(f'torch unavailable: {error}')

from tanglish_asr.baseline_eval import run_baseline, transcribe_all

RECORDS = [
    {'clip_id': 'c1', 'audio_path': 'private_outputs/a/c1.wav', 'text': 'naan varen', 'duration_s': 2.0},
    {'clip_id': 'c2', 'audio_path': 'private_outputs/a/c2.wav', 'text': 'sari da', 'duration_s': 1.5},
    {'clip_id': 'c3', 'audio_path': 'private_outputs/a/c3.wav', 'text': 'enna aachu', 'duration_s': 1.0},
]
OUTPUTS = {'c1.wav': 'naan varen', 'c2.wav': 'sari'}  # c3 makes the fake model fail


def fake_model(audio: Path) -> str:
    if audio.name not in OUTPUTS:
        raise RuntimeError('decoder crashed')
    return OUTPUTS[audio.name] + '  '


class TranscribeAllTest(unittest.TestCase):
    def test_failure_is_recorded_and_run_continues(self):
        rows = transcribe_all(RECORDS, Path('/root'), fake_model, log=lambda line: None)
        self.assertEqual([r['prediction'] for r in rows], ['naan varen', 'sari', ''])
        self.assertEqual(rows[2]['error'], 'RuntimeError: decoder crashed')
        self.assertNotIn('error', rows[0])

    def test_non_text_output_counts_as_failure(self):
        rows = transcribe_all(RECORDS[:1], Path('/root'), lambda audio: ['naan'], log=lambda line: None)
        self.assertEqual(rows[0]['prediction'], '')
        self.assertIn('TypeError', rows[0]['error'])


class RunBaselineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.split = self.root / 'private_outputs/split/test.jsonl'
        self.split.parent.mkdir(parents=True)
        self.split.write_text(''.join(json.dumps(r) + '\n' for r in RECORDS), encoding='utf-8')
        self.output = self.root / 'private_outputs/eval/fake.json'

    def tearDown(self):
        self.tmp.cleanup()

    def run_fake(self, **overrides):
        arguments = dict(model='fake/model', revision='abc', settings={'mode': 'romanized'},
                         output_script='roman', split=self.split, output_json=self.output,
                         root=self.root, transcribe=fake_model)
        arguments.update(overrides)
        return run_baseline(**arguments)

    def test_writes_whisper_eval_shaped_json(self):
        scores = self.run_fake()
        payload = json.loads(self.output.read_text(encoding='utf-8'))
        self.assertEqual(payload['revision'], 'abc')
        self.assertEqual(payload['output_script'], 'roman')
        self.assertEqual([p['clip_id'] for p in payload['predictions']], ['c1', 'c2', 'c3'])
        self.assertEqual(scores['failed_clips'], 1)
        # 6 reference words: c2 drops 'da', c3 drops both words.
        self.assertAlmostEqual(scores['machine_draft_all']['cleaned']['wer'], 3 / 6)

    def test_max_clips_limits_the_run(self):
        self.run_fake(max_clips=2)
        payload = json.loads(self.output.read_text(encoding='utf-8'))
        self.assertEqual(len(payload['predictions']), 2)

    def test_refuses_to_overwrite(self):
        self.run_fake()
        with self.assertRaises(ValueError):
            self.run_fake()

    def test_unknown_script_is_refused(self):
        with self.assertRaises(ValueError):
            self.run_fake(output_script='devanagari')


if __name__ == '__main__':
    unittest.main()
