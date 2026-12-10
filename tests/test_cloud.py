"""Offline tests for the Modal upload file list. Synthetic files only."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from tanglish_asr.cloud import chunked, files_to_upload, pending_uploads, remote_data_dir


class FilesToUploadTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.data_dir = self.root / 'private_outputs' / 'splits'
        self.data_dir.mkdir(parents=True)
        audio = self.root / 'private_outputs' / 'data'
        audio.mkdir(parents=True)
        for name in ('a.wav', 'b.wav', 'c.wav'):
            (audio / name).write_bytes(b'RIFF')
        (audio / 'candidates.csv').write_text('clip_id\n', encoding='utf-8')
        rows = [
            {'clip_id': 'a', 'audio_path': 'private_outputs/data/a.wav', 'text': 'one'},
            {'clip_id': 'b', 'audio_path': 'private_outputs/data/b.wav', 'text': 'two'},
        ]
        self._write_jsonl('train.jsonl', rows[:1])
        self._write_jsonl('val.jsonl', rows[1:])
        (self.data_dir / 'split_report.json').write_text('{}\n', encoding='utf-8')
        (self.data_dir / 'val_review.csv').write_text('clip_id\n', encoding='utf-8')

    def tearDown(self):
        self._tmp.cleanup()

    def _write_jsonl(self, name, rows):
        text = ''.join(json.dumps(row) + '\n' for row in rows)
        (self.data_dir / name).write_text(text, encoding='utf-8')

    def point_first_row_at(self, audio_path):
        rows = [json.loads(line) for line in
                (self.data_dir / 'train.jsonl').read_text(encoding='utf-8').splitlines()]
        rows[0]['audio_path'] = audio_path
        self._write_jsonl('train.jsonl', rows)

    def test_lists_only_split_files_and_referenced_audio(self):
        remote = sorted(r for _, r in files_to_upload(self.root, self.data_dir))
        self.assertEqual(remote, ['data/a.wav', 'data/b.wav', 'splits/split_report.json',
                                  'splits/train.jsonl', 'splits/val.jsonl'])

    def test_local_paths_point_at_the_real_files(self):
        pairs = dict((r, l) for l, r in files_to_upload(self.root, self.data_dir))
        self.assertEqual(pairs['data/a.wav'].resolve(),
                         (self.root / 'private_outputs/data/a.wav').resolve())
        self.assertEqual(pairs['splits/train.jsonl'].resolve(),
                         (self.data_dir / 'train.jsonl').resolve())

    def test_test_split_and_its_audio_are_added_when_present(self):
        self._write_jsonl('test.jsonl', [{'clip_id': 'c', 'audio_path': 'private_outputs/data/c.wav',
                                          'text': 'three'}])
        (self.data_dir / 'test_report.json').write_text('{}\n', encoding='utf-8')
        remotes = {remote for _, remote in files_to_upload(self.root, Path('private_outputs/splits'))}
        self.assertTrue({'splits/test.jsonl', 'splits/test_report.json', 'data/c.wav'} <= remotes)

    def test_missing_audio_stops_the_upload(self):
        (self.root / 'private_outputs/data/a.wav').unlink()
        with self.assertRaises(FileNotFoundError):
            files_to_upload(self.root, self.data_dir)

    def test_audio_outside_private_outputs_is_refused(self):
        self.point_first_row_at('private_outputs/../secret.wav')
        with self.assertRaises(ValueError):
            files_to_upload(self.root, self.data_dir)

    def test_audio_path_outside_private_outputs_prefix_is_refused(self):
        self.point_first_row_at('Data/a.wav')
        with self.assertRaises(ValueError):
            files_to_upload(self.root, self.data_dir)


class RemoteDataDirTests(unittest.TestCase):
    def test_backslashes_become_posix_and_dot_segments_are_dropped(self):
        self.assertEqual(remote_data_dir('private_outputs\\finetune_data_v1'),
                         'private_outputs/finetune_data_v1')
        self.assertEqual(remote_data_dir('./private_outputs/./splits/'),
                         'private_outputs/splits')

    def test_absolute_paths_are_refused(self):
        for bad in ('/etc/private_outputs/x', 'C:\\private_outputs\\x', '\\\\server\\share\\x'):
            with self.assertRaises(ValueError):
                remote_data_dir(bad)

    def test_parent_segments_are_refused(self):
        for bad in ('private_outputs/../Data', 'private_outputs\\..\\Data',
                    'private_outputs/splits/../../secret'):
            with self.assertRaises(ValueError):
                remote_data_dir(bad)

    def test_paths_outside_private_outputs_are_refused(self):
        for bad in ('Data/splits', 'private_outputs', 'private_outputs_old/splits', ''):
            with self.assertRaises(ValueError):
                remote_data_dir(bad)


class PendingUploadsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        folder = Path(self._tmp.name)
        self.pairs = []
        for name, size in (('a.wav', 4), ('b.wav', 6), ('c.wav', 8)):
            (folder / name).write_bytes(b'x' * size)
            self.pairs.append((folder / name, f'data/{name}'))

    def test_skips_remote_files_with_the_same_size(self):
        pending = pending_uploads(self.pairs, {'data/a.wav': 4, 'data/b.wav': 999})
        self.assertEqual([remote for _, remote in pending], ['data/b.wav', 'data/c.wav'])

    def test_split_and_report_files_are_resent_even_at_the_same_size(self):
        # A same-length transcript fix keeps test.jsonl's byte size; it must still be uploaded.
        folder = Path(self._tmp.name)
        pairs = []
        for name in ('test.jsonl', 'test_report.json', 'd.wav'):
            (folder / name).write_bytes(b'x' * 5)
            pairs.append((folder / name, f'splits/{name}'))
        pending = pending_uploads(pairs, {remote: 5 for _, remote in pairs})
        self.assertEqual([remote for _, remote in pending], ['splits/test.jsonl', 'splits/test_report.json'])

    def test_nothing_on_the_volume_means_everything_is_pending(self):
        self.assertEqual(pending_uploads(self.pairs, {}), self.pairs)


class ChunkedTests(unittest.TestCase):
    def test_splits_in_order_with_a_short_last_chunk(self):
        self.assertEqual(list(chunked(list(range(5)), 2)), [[0, 1], [2, 3], [4]])

    def test_empty_input_gives_no_chunks(self):
        self.assertEqual(list(chunked([], 3)), [])

    def test_size_below_one_is_refused(self):
        with self.assertRaises(ValueError):
            list(chunked([1], 0))


if __name__ == '__main__':
    unittest.main()
