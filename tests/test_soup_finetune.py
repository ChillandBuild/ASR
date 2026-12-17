"""Offline tests for the Soup fine-tuning helpers. Synthetic data only; no GPU, no Soup install."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from tanglish_asr.soup_finetune import (LORA_TARGETS, SoupSettings, adapter_dirs, build_config,
                                        keep_every_checkpoint,
                                        pick_best, render_yaml, soup_row, steps_per_epoch, write_config,
                                        write_soup_split)

try:
    import yaml
except ImportError:  # pyyaml is not a dependency of this project; the round-trip test is optional
    yaml = None


def record(**changes):
    row = {'clip_id': 'c1', 'audio_path': 'private_outputs/data/c1.wav', 'text': 'naan office ku poren',
           'duration_s': 3.2}
    row.update(changes)
    return row


def settings(**changes):
    values = {'base': 'openai/whisper-large-v3', 'data_path': 'private_outputs/runs/r/soup_data/train.jsonl',
              'output_dir': 'private_outputs/runs/r/soup'}
    values.update(changes)
    return SoupSettings(**values)


class SoupRowTests(unittest.TestCase):
    def test_keeps_audio_path_and_text(self):
        self.assertEqual(soup_row(record()),
                         {'audio': 'private_outputs/data/c1.wav', 'text': 'naan office ku poren'})

    def test_windows_separators_become_posix(self):
        row = soup_row(record(audio_path='private_outputs\\Indic Voices\\c1.wav'))
        self.assertEqual(row['audio'], 'private_outputs/Indic Voices/c1.wav')

    def test_strip_prefix_makes_the_path_relative_to_that_folder(self):
        row = soup_row(record(audio_path='private_outputs/Indic Voices/c1.wav'), 'private_outputs/')
        self.assertEqual(row['audio'], 'Indic Voices/c1.wav')

    def test_strip_prefix_refuses_paths_outside_it(self):
        with self.assertRaises(ValueError):
            soup_row(record(audio_path='other/c1.wav'), 'private_outputs/')

    def test_refuses_absolute_and_escaping_paths(self):
        for bad in ('/etc/c1.wav', 'C:/data/c1.wav', 'private_outputs/../c1.wav'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                soup_row(record(audio_path=bad))

    def test_refuses_missing_audio_or_text(self):
        for field in ('audio_path', 'text'):
            for value in (None, '', '   '):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    soup_row(record(**{field: value}))


class WriteSplitTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.source = self.dir / 'train.jsonl'
        rows = [record(clip_id=f'c{i}', audio_path=f'private_outputs/data/c{i}.wav', text=f'text {i}')
                for i in range(5)]
        self.source.write_text(''.join(json.dumps(r) + '\n' for r in rows) + '\n', encoding='utf-8')

    def tearDown(self):
        self._tmp.cleanup()

    def read(self, path):
        return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]

    def test_writes_only_audio_and_text(self):
        destination = self.dir / 'out' / 'train.jsonl'
        self.assertEqual(write_soup_split(self.source, destination), 5)
        rows = self.read(destination)
        self.assertEqual(rows[0], {'audio': 'private_outputs/data/c0.wav', 'text': 'text 0'})
        self.assertEqual([sorted(row) for row in rows], [['audio', 'text']] * 5)

    def test_limit_keeps_the_first_rows(self):
        destination = self.dir / 'smoke.jsonl'
        self.assertEqual(write_soup_split(self.source, destination, limit=2), 2)
        self.assertEqual([row['text'] for row in self.read(destination)], ['text 0', 'text 1'])

    def test_empty_source_is_an_error(self):
        empty = self.dir / 'empty.jsonl'
        empty.write_text('\n', encoding='utf-8')
        with self.assertRaises(ValueError):
            write_soup_split(empty, self.dir / 'out.jsonl')

    def test_non_ascii_text_is_written_as_is(self):
        self.source.write_text(json.dumps(record(text='வணக்கம்')) + '\n', encoding='utf-8')
        destination = self.dir / 'tamil.jsonl'
        write_soup_split(self.source, destination)
        self.assertIn('வணக்கம்', destination.read_text(encoding='utf-8'))


class ConfigTests(unittest.TestCase):
    def test_config_selects_the_asr_lora_path(self):
        config = build_config(settings())
        training = config['training']
        self.assertEqual((config['task'], config['backend'], config['data']['format']),
                         ('asr', 'transformers', 'asr'))
        self.assertIs(training['asr_lora'], True)
        self.assertEqual((training['asr_language'], training['asr_task']), ('ta', 'transcribe'))
        self.assertEqual(training['quantization'], 'none')  # Soup refuses 4bit and 8bit for asr
        self.assertEqual(training['lora']['target_modules'], list(LORA_TARGETS))

    def test_validation_is_not_carved_from_train(self):
        self.assertEqual(build_config(settings())['data']['val_split'], 0)

    def test_effective_batch_matches_the_small_runs(self):
        training = build_config(settings())['training']
        self.assertEqual(training['batch_size'] * training['gradient_accumulation_steps'], 16)

    def test_checkpoint_interval_uses_save_steps_not_save_strategy(self):
        # Soup 0.78.1 refuses `save_strategy` ("unknown config key"); only its main branch has it.
        training = build_config(settings(save_steps=37))['training']
        self.assertEqual(training['save_steps'], 37)
        self.assertNotIn('save_strategy', training)

    def test_steps_per_epoch_matches_trainer_counting(self):
        self.assertEqual(steps_per_epoch(160, 4, 4), 10)
        self.assertEqual(steps_per_epoch(161, 4, 4), 10)   # 41 batches // 4
        self.assertEqual(steps_per_epoch(3, 4, 4), 1)       # never zero
        for bad in ((0, 4, 4), (10, 0, 4), (10, 4, 0)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                steps_per_epoch(*bad)

    def test_bad_settings_are_refused(self):
        for changes in ({'save_steps': 0}, {'epochs': 0}, {'learning_rate': 0}, {'learning_rate': 1.5}, {'batch_size': 0},
                        {'grad_accum': 0}, {'lora_r': 0}, {'lora_dropout': 1}, {'warmup_ratio': -0.1},
                        {'targets': ()}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                build_config(settings(**changes))

    def test_yaml_layout(self):
        text = render_yaml(build_config(settings()))
        self.assertIn('task: "asr"\n', text)
        self.assertIn('data:\n  train: "private_outputs/runs/r/soup_data/train.jsonl"\n', text)
        self.assertIn('    target_modules: ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]\n', text)
        self.assertIn('  asr_lora: true\n', text)

    @unittest.skipIf(yaml is None, 'pyyaml not installed')
    def test_yaml_parses_back_to_the_same_config(self):
        config = build_config(settings(gradient_checkpointing=True, learning_rate=1e-4))
        self.assertEqual(yaml.safe_load(render_yaml(config)), config)

    def test_write_config_creates_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'run' / 'soup.yaml'
            config = write_config(settings(), path)
            self.assertEqual(path.read_text(encoding='utf-8'), render_yaml(config) + '\n')


class AdapterDirTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.out = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def adapter(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'adapter_config.json').write_text('{}', encoding='utf-8')

    def test_checkpoints_sort_by_step_not_by_name(self):
        for step in (100, 20, 3):
            self.adapter(self.out / f'checkpoint-{step}')
        self.adapter(self.out)  # the final adapter equals the last checkpoint, so it is left out
        self.assertEqual([p.name for p in adapter_dirs(self.out)],
                         ['checkpoint-3', 'checkpoint-20', 'checkpoint-100'])

    def test_final_adapter_is_used_when_there_are_no_checkpoints(self):
        self.adapter(self.out)
        self.assertEqual(adapter_dirs(self.out), [self.out])

    def test_folders_without_an_adapter_are_skipped(self):
        (self.out / 'checkpoint-5').mkdir()
        self.adapter(self.out / 'checkpoint-9')
        self.assertEqual([p.name for p in adapter_dirs(self.out)], ['checkpoint-9'])

    def test_nothing_found_is_an_error(self):
        with self.assertRaises(FileNotFoundError):
            adapter_dirs(self.out)
        with self.assertRaises(FileNotFoundError):
            adapter_dirs(self.out / 'missing')


class KeepEveryCheckpointTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.source = Path(self._tmp.name) / 'asr.py'

    def tearDown(self):
        self._tmp.cleanup()

    def test_limit_is_removed_and_a_second_call_changes_nothing(self):
        self.source.write_text('args(save_steps=5,\n     save_total_limit=3,\n     fp16=True)\n', encoding='utf-8')
        for _ in range(2):
            keep_every_checkpoint(self.source)
            self.assertEqual(self.source.read_text(encoding='utf-8'),
                             'args(save_steps=5,\n     save_total_limit=None,\n     fp16=True)\n')

    def test_an_unexpected_source_is_refused(self):
        for text in ('args(save_steps=5)\n', 'save_total_limit=3,\nsave_total_limit=3,\n'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.source.write_text(text, encoding='utf-8')
                keep_every_checkpoint(self.source)


class PickBestTests(unittest.TestCase):
    def test_lowest_wer_wins(self):
        self.assertEqual(pick_best({'checkpoint-1': 0.5, 'checkpoint-2': 0.4, 'checkpoint-3': 0.45}),
                         'checkpoint-2')

    def test_earliest_wins_a_tie(self):
        self.assertEqual(pick_best({'checkpoint-1': 0.4, 'checkpoint-2': 0.4}), 'checkpoint-1')

    def test_empty_and_non_finite_are_refused(self):
        for bad in ({}, {'a': float('nan')}, {'a': 0.4, 'b': float('inf')}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pick_best(bad)


if __name__ == '__main__':
    unittest.main()
