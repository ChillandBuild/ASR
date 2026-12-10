"""Cloud upload helpers: which local files a Modal run needs, and where they land remotely."""
from __future__ import annotations

import json
from pathlib import Path

SPLIT_FILES = ('train.jsonl', 'val.jsonl', 'split_report.json')
TEST_FILES = ('test.jsonl', 'test_report.json')  # uploaded too once `--add_test` has written them
REMOTE_PREFIX = 'private_outputs/'


def remote_data_dir(data_dir: str) -> str:
    """Return a split folder as a POSIX path under private_outputs/, or raise ValueError.

    Windows separators are accepted. Absolute paths, '..' segments and paths outside
    private_outputs/ are refused before anything is uploaded or run.
    """
    text = data_dir.replace(chr(92), '/')
    if text.startswith('/') or text[1:2] == ':':
        raise ValueError(f'data_dir must be relative to the repo root, got {data_dir!r}')
    parts = [part for part in text.split('/') if part not in ('', '.')]
    if '..' in parts:
        raise ValueError(f'data_dir must not contain ".." segments, got {data_dir!r}')
    normalized = '/'.join(parts)
    if not normalized.startswith(REMOTE_PREFIX):
        raise ValueError(f'data_dir must be inside private_outputs/, got {data_dir!r}')
    return normalized


def files_to_upload(root: Path, data_dir: Path) -> list[tuple[Path, str]]:
    """Return (local_path, remote_path) pairs for a split folder and its referenced audio.

    Remote paths are POSIX paths relative to ``root/private_outputs``. Audio paths in the JSONL
    rows are relative to ``root``; each must stay inside ``root/private_outputs`` and exist.
    """
    root = Path(root).resolve()
    private = root / 'private_outputs'
    split_dir = (root / data_dir).resolve()
    pairs: dict[str, Path] = {}

    has_test = (split_dir / 'test.jsonl').is_file()
    for name in SPLIT_FILES + (TEST_FILES if has_test else ()):
        local = split_dir / name
        if not local.is_file():
            raise FileNotFoundError(f'missing split file: {local}')
        pairs[_remote(private, local)] = local

    for name in ('train.jsonl', 'val.jsonl') + (('test.jsonl',) if has_test else ()):
        for row in _rows(split_dir / name):
            audio = (root / row['audio_path']).resolve()
            if not audio.is_relative_to(private):
                raise ValueError(f'audio_path escapes private_outputs: {row["audio_path"]!r}')
            if not audio.is_file():
                raise FileNotFoundError(f'referenced audio is missing: {audio}')
            pairs[_remote(private, audio)] = audio

    return [(pairs[remote], remote) for remote in sorted(pairs)]


def pending_uploads(pairs: list[tuple[Path, str]], remote_sizes: dict[str, int]) -> list[tuple[Path, str]]:
    """Drop audio whose remote path already holds a file of the same size.

    Split and report files are always sent: they are small, and a corrected transcript of the
    same length keeps the file's size, so a size check would silently keep the old one.
    """
    always = set(SPLIT_FILES + TEST_FILES)
    return [(local, remote) for local, remote in pairs
            if Path(remote).name in always or remote_sizes.get(remote) != local.stat().st_size]


def chunked(items: list, size: int):
    """Yield consecutive slices of at most ``size`` items, so uploads can report progress."""
    if size < 1:
        raise ValueError(f'chunk size must be at least 1, got {size}')
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _remote(private: Path, local: Path) -> str:
    return local.relative_to(private).as_posix()


def _rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows
