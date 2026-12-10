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
    import numpy as np
    import torch
    from transformers import WhisperFeatureExtractor
except ImportError as error:  # pragma: no cover - depends on the environment
    raise unittest.SkipTest(f'torch/transformers unavailable: {error}')

from tanglish_asr.finetune import (MODEL_ID, MODEL_REVISION, Components, TrainConfig,
                                   accumulation_divisor, load_components, main, train)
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
        values = dict(root=self.root, data_dir=self.data_dir,
                      output_dir=self.out, batch_size=2)
        values.update(overrides)
        return TrainConfig(**values)

    def components(self, capped=False):
        def save(path):
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / 'saved.txt').write_text('saved', encoding='utf-8')

        def transcribe(model, features, durations):
            self.assertEqual(len(durations), features.shape[0])
            return ['x'] * len(durations), [capped] * len(durations)

        return Components(model=tiny_model(),
                          feature_extractor=WhisperFeatureExtractor(),
                          encode=stub_encode,
                          transcribe=transcribe,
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

    def test_trainer_is_fixed_to_whisper_small(self):
        self.assertEqual(MODEL_ID, 'openai/whisper-small')
        train(self.config(epochs=1), self.components())
        saved = json.loads((self.out / 'run_config.json').read_text(encoding='utf-8'))
        self.assertEqual(saved['model_id'], 'openai/whisper-small')
        self.assertNotIn('model', saved['config'])

    def test_resume_refuses_a_run_started_from_another_model(self):
        train(self.config(epochs=1), self.components())
        path = self.out / 'run_config.json'
        saved = json.loads(path.read_text(encoding='utf-8'))
        saved['model_id'] = 'openai/whisper-tiny'
        path.write_text(json.dumps(saved), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'model_id'):
            train(self.config(epochs=1, resume=True), self.components())

    def test_default_batch_is_4_by_4_for_an_effective_batch_of_16(self):
        config = TrainConfig(root=self.root, data_dir=self.data_dir, output_dir=self.out)
        self.assertEqual((config.batch_size, config.grad_accum), (4, 4))

    def test_cli_takes_no_model_option_and_uses_the_default_batch(self):
        args = ['--data_dir', 'private_outputs/data', '--output_dir', 'private_outputs/runs/cli']
        with mock.patch('tanglish_asr.finetune.train', return_value={}) as fake:
            main(args)
        config = fake.call_args.args[0]
        self.assertEqual((config.batch_size, config.grad_accum), (4, 4))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(args + ['--model', 'tiny'])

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

    def test_a_short_last_accumulation_group_is_averaged_over_its_own_batches(self):
        # 10 batches in groups of 4: two full groups, then a group of only 2.
        self.assertEqual([accumulation_divisor(step, 10, 4) for step in range(1, 11)], [4] * 8 + [2, 2])
        self.assertEqual({accumulation_divisor(step, 8, 4) for step in range(1, 9)}, {4})
        self.assertEqual({accumulation_divisor(step, 3, 1) for step in range(1, 4)}, {1})
        self.assertEqual([accumulation_divisor(step, 2, 4) for step in (1, 2)], [2, 2])

    def test_spec_augment_runs_repeat_exactly_with_the_same_seed(self):
        def final_weights(name):
            torch.manual_seed(0)
            parts = self.components()
            out = self.root / 'private_outputs' / 'runs' / name
            train(self.config(epochs=1, output_dir=out, spec_augment=True, learning_rate=1e-2), parts)
            return {key: value.detach().clone() for key, value in parts.model.state_dict().items()}

        first = final_weights('a')
        np.random.rand(7)  # disturb numpy's global state; a seeded run must not care
        second = final_weights('b')
        self.assertTrue(all(torch.equal(first[key], second[key]) for key in first))

    def test_run_pins_and_records_the_base_model_revision(self):
        self.assertRegex(MODEL_REVISION, r'^[0-9a-f]{40}$')
        train(self.config(epochs=1), self.components())
        saved = json.loads((self.out / 'run_config.json').read_text(encoding='utf-8'))
        self.assertEqual(saved['model_revision'], MODEL_REVISION)

    def test_resume_refuses_a_run_from_another_model_revision(self):
        train(self.config(epochs=1), self.components())
        path = self.out / 'run_config.json'
        saved = json.loads(path.read_text(encoding='utf-8'))
        saved['model_revision'] = '0' * 40
        path.write_text(json.dumps(saved), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'model_revision'):
            train(self.config(epochs=1, resume=True), self.components())

    def test_real_components_load_the_pinned_revision(self):
        with mock.patch('tanglish_asr.finetune.WhisperForConditionalGeneration') as model_class, \
                mock.patch('tanglish_asr.finetune.load_processor') as processor:
            load_components(MODEL_ID)
        model_class.from_pretrained.assert_called_once_with(MODEL_ID, revision=MODEL_REVISION)
        processor.assert_called_once_with(MODEL_ID, revision=MODEL_REVISION)

    def test_regularization_is_applied_to_the_model_and_recorded(self):
        parts = self.components()
        train(self.config(epochs=1, spec_augment=True, dropout=0.1), parts)
        self.assertTrue(parts.model.config.apply_spec_augment)
        self.assertEqual(parts.model.model.encoder.layers[0].dropout, 0.1)
        saved = json.loads((self.out / 'run_config.json').read_text(encoding='utf-8'))['config']
        self.assertEqual((saved['spec_augment'], saved['dropout']), (True, 0.1))

    def test_regularization_is_off_by_default(self):
        config = TrainConfig(root=self.root, data_dir=self.data_dir, output_dir=self.out)
        self.assertEqual((config.spec_augment, config.dropout), (False, 0.0))

    def test_resume_refuses_changed_regularization(self):
        train(self.config(epochs=1), self.components())
        with self.assertRaisesRegex(ValueError, 'dropout'):
            train(self.config(epochs=1, dropout=0.1, resume=True), self.components())

    def test_out_of_range_dropout_is_refused_before_anything_is_written(self):
        with self.assertRaises(ValueError):
            train(self.config(epochs=1, dropout=1.0), self.components())
        self.assertFalse(self.out.exists())

    def test_cli_passes_regularization_settings(self):
        args = ['--data_dir', 'private_outputs/data', '--output_dir', 'private_outputs/runs/cli',
                '--spec_augment', '--dropout', '0.1']
        with mock.patch('tanglish_asr.finetune.train', return_value={}) as fake:
            main(args)
        config = fake.call_args.args[0]
        self.assertEqual((config.spec_augment, config.dropout), (True, 0.1))

    def test_each_epoch_counts_validation_outputs_that_hit_the_length_cap(self):
        train(self.config(epochs=1), self.components(capped=True))
        self.assertEqual(self.metrics()[0]['capped_outputs'], 2)  # both validation clips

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
