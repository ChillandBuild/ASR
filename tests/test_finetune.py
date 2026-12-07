"""Offline tests for the resumable Whisper trainer. Synthetic audio and text only."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import torch
    from transformers import WhisperFeatureExtractor
except ImportError as error:  # pragma: no cover - depends on the environment
    raise unittest.SkipTest(f'torch/transformers unavailable: {error}')

from tanglish_asr.finetune import Components, TrainConfig, resolve_model, train
from whisper_stubs import stub_encode, tiny_model, write_split


def interrupt():
    raise KeyboardInterrupt


class FinetuneTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        write_split(self.root, 'train', 4)
        write_split(self.root, 'val', 2)
        self.data_dir = self.root / 'private_outputs' / 'data'
        self.out = self.root / 'private_outputs' / 'runs' / 'run1'
        # The trainer prints one JSON line per epoch; keep test output clean and let tests read it.
        self.stdout = io.StringIO()
        silenced = contextlib.redirect_stdout(self.stdout)
        silenced.__enter__()
        self.addCleanup(silenced.__exit__, None, None, None)

    def tearDown(self):
        self._tmp.cleanup()

    def config(self, **overrides):
        values = dict(model='tiny', root=self.root, data_dir=self.data_dir,
                      output_dir=self.out, batch_size=2)
        values.update(overrides)
        return TrainConfig(**values)

    def components(self):
        def save(path):
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / 'saved.txt').write_text('saved', encoding='utf-8')

        return Components(model=tiny_model(),
                          feature_extractor=WhisperFeatureExtractor(),
                          encode=stub_encode,
                          transcribe=lambda model, features: ['x'] * features.shape[0],
                          save=save)

    def metrics(self):
        path = self.out / 'metrics.jsonl'
        return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()
                if line.strip()]

    def append_row_to_train_split(self, clip_id='extra-000', text=None, split='train'):
        path = self.data_dir / f'{split}.jsonl'
        row = json.loads(path.read_text(encoding='utf-8').splitlines()[0])
        row['clip_id'] = clip_id
        if text is not None:
            row['text'] = text
        with path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')

    def test_only_tiny_base_and_small_are_accepted(self):
        self.assertEqual(resolve_model('tiny'), 'openai/whisper-tiny')
        self.assertEqual(resolve_model('base'), 'openai/whisper-base')
        self.assertEqual(resolve_model('small'), 'openai/whisper-small')
        for bad in ('medium', 'openai/whisper-small', ''):
            with self.assertRaises(ValueError):
                resolve_model(bad)

    def test_run_writes_checkpoints_metrics_and_provenance(self):
        train(self.config(epochs=2), self.components())
        self.assertTrue((self.out / 'best_model' / 'saved.txt').is_file())
        self.assertTrue((self.out / 'last' / 'training_state.pt').is_file())
        self.assertEqual([m['epoch'] for m in self.metrics()], [1, 2])
        self.assertIn('train_sha256', json.loads((self.out / 'run_config.json').read_text(encoding='utf-8')))

    def test_training_changes_decoder_weights_but_not_convolutions(self):
        parts = self.components()
        decoder = parts.model.model.decoder.layers[0].fc1.weight
        conv = parts.model.model.encoder.conv1.weight
        before = decoder.detach().clone(), conv.detach().clone()
        train(self.config(epochs=2, learning_rate=1e-2), parts)
        self.assertFalse(torch.equal(before[0], decoder.detach().cpu()))
        self.assertTrue(torch.equal(before[1].cpu(), conv.detach().cpu()))

    def test_stops_after_patience_without_improvement(self):
        result = train(self.config(epochs=10, patience=2), self.components())
        self.assertEqual((result['epochs_run'], result['best_epoch']), (3, 1))

    def test_resume_continues_after_the_last_complete_epoch(self):
        with self.assertRaises(KeyboardInterrupt):
            train(self.config(epochs=3), self.components(), on_checkpoint=interrupt)
        train(self.config(epochs=3, resume=True), self.components())
        self.assertEqual([m['epoch'] for m in self.metrics()], [1, 2, 3])

    def test_resume_restores_the_saved_weights(self):
        with self.assertRaises(KeyboardInterrupt):
            train(self.config(epochs=2), self.components(), on_checkpoint=interrupt)
        saved = torch.load(self.out / 'last' / 'training_state.pt',
                           map_location='cpu', weights_only=False)['model']
        fresh, seen = self.components(), {}

        def capture_first_forward(model, args):
            if not seen:
                seen.update({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

        fresh.model.register_forward_pre_hook(capture_first_forward)
        train(self.config(epochs=2, resume=True), fresh)
        self.assertTrue(all(torch.equal(saved[k], seen[k]) for k in saved))

    def test_each_epoch_prints_its_metrics_row(self):
        train(self.config(epochs=2), self.components())
        printed = [json.loads(line) for line in self.stdout.getvalue().splitlines() if line.strip()]
        self.assertEqual(printed, self.metrics())

    def test_relative_data_dir_resolves_against_root(self):
        with tempfile.TemporaryDirectory() as elsewhere, contextlib.chdir(elsewhere):
            config = self.config(epochs=1, data_dir=self.data_dir.relative_to(self.root))
            self.assertEqual(train(config, self.components())['epochs_run'], 1)

    def test_resume_refuses_changed_data(self):
        train(self.config(epochs=1), self.components())
        self.append_row_to_train_split()
        with self.assertRaisesRegex(ValueError, 'train_sha256'):
            train(self.config(epochs=2, resume=True), self.components())

    def test_identity_mismatch_fails_before_the_model_is_loaded(self):
        train(self.config(epochs=1), self.components())
        with mock.patch('tanglish_asr.finetune.load_components',
                        side_effect=AssertionError('model loaded before identity check')):
            with self.assertRaisesRegex(ValueError, 'seed'):
                train(self.config(epochs=1, seed=7, resume=True))

    def test_resume_refuses_changed_epochs(self):
        train(self.config(epochs=1), self.components())
        with self.assertRaisesRegex(ValueError, 'epochs'):
            train(self.config(epochs=2, resume=True), self.components())

    def test_best_model_is_swapped_in_without_staging_leftovers(self):
        train(self.config(epochs=2), self.components())
        self.assertTrue((self.out / 'best_model' / 'saved.txt').is_file())
        self.assertFalse((self.out / 'best_model.tmp').exists())
        self.assertFalse((self.out / 'best_model.old').exists())

    def test_reference_that_cleans_to_empty_names_the_clip(self):
        self.append_row_to_train_split(clip_id='bad-train', text='...')
        with self.assertRaisesRegex(ValueError, 'bad-train'):
            train(self.config(epochs=1), self.components())
        self.assertFalse(self.out.exists())

    def test_validation_reference_that_cleans_to_empty_names_the_clip(self):
        self.append_row_to_train_split(clip_id='bad-val', text=' ... ', split='val')
        with self.assertRaisesRegex(ValueError, 'bad-val'):
            train(self.config(epochs=1), self.components())
        self.assertFalse(self.out.exists())

    def test_resume_restores_best_model_left_under_old_name(self):
        train(self.config(epochs=1), self.components())
        (self.out / 'best_model').rename(self.out / 'best_model.old')
        train(self.config(epochs=1, resume=True), self.components())
        self.assertTrue((self.out / 'best_model' / 'saved.txt').is_file())
        self.assertFalse((self.out / 'best_model.old').exists())

    def test_finished_run_is_not_retrained(self):
        train(self.config(epochs=1), self.components())
        train(self.config(epochs=1, resume=True), self.components())
        self.assertEqual(len(self.metrics()), 1)

    def test_resume_without_saved_state_starts_fresh(self):
        self.assertEqual(train(self.config(epochs=1, resume=True), self.components())['epochs_run'], 1)

    def test_resume_into_an_empty_output_folder_starts_fresh(self):
        (self.out / 'last').mkdir(parents=True)
        (self.out / 'metrics.jsonl').write_text('', encoding='utf-8')
        self.assertEqual(train(self.config(epochs=1, resume=True), self.components())['epochs_run'], 1)
        self.assertEqual([m['epoch'] for m in self.metrics()], [1])
        self.assertTrue((self.out / 'run_config.json').is_file())

    def test_resume_after_crash_before_first_state_starts_over(self):
        # simulates preemption after the epoch-1 metrics line but before training_state.pt
        with self.assertRaises(KeyboardInterrupt):
            train(self.config(epochs=1), self.components(), on_checkpoint=interrupt)
        (self.out / 'last' / 'training_state.pt').unlink()
        train(self.config(epochs=1, resume=True), self.components())
        self.assertEqual([m['epoch'] for m in self.metrics()], [1])

    def test_torn_trailing_metrics_line_is_dropped_on_resume(self):
        with self.assertRaises(KeyboardInterrupt):
            train(self.config(epochs=2), self.components(), on_checkpoint=interrupt)
        with (self.out / 'metrics.jsonl').open('a', encoding='utf-8') as stream:
            stream.write('{"epoch": 2, "train_lo')
        train(self.config(epochs=2, resume=True), self.components())
        self.assertEqual([m['epoch'] for m in self.metrics()], [1, 2])

    def test_unparseable_metrics_line_before_the_last_one_still_raises(self):
        with self.assertRaises(KeyboardInterrupt):
            train(self.config(epochs=2), self.components(), on_checkpoint=interrupt)
        path = self.out / 'metrics.jsonl'
        path.write_text('{"epoch": \n' + path.read_text(encoding='utf-8'), encoding='utf-8')
        with self.assertRaises(ValueError):
            train(self.config(epochs=2, resume=True), self.components())

    def test_existing_or_outside_output_is_refused(self):
        self.out.mkdir(parents=True)
        with self.assertRaises(ValueError):
            train(self.config(), self.components())
        with self.assertRaises(ValueError):
            train(self.config(output_dir=self.root / 'elsewhere'), self.components())

    def test_non_finite_loss_stops_the_run(self):
        parts = self.components()
        with torch.no_grad():
            parts.model.model.decoder.layers[0].fc1.weight.fill_(float('nan'))
        with self.assertRaises(RuntimeError):
            train(self.config(), parts)


if __name__ == '__main__':
    unittest.main()
