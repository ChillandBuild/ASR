"""Run a non-Whisper baseline (Bodhan, IndicConformer) over a split and save its outputs.

The saved JSON has the same shape as `whisper_eval`'s (model, split, split_sha256, scores,
predictions), so `make_test_review.py` and `experiments/score_baselines.py` read both alike.
Outputs are saved as the model wrote them: no length cap here (the scorer applies the same word cap
to every model) and no script conversion.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

from .common import sha256
from .whisper_data import read_split
from .whisper_eval import check_output_path, score_split

OUTPUT_SCRIPTS = ('roman', 'tamil')


def transcribe_all(records: list[dict], root: Path, transcribe: Callable[[Path], str],
                   log: Callable[[str], None] = print) -> list[dict]:
    """Transcribe every clip; one clip's failure is recorded and does not stop the run.

    A failed clip gets an empty prediction (scored as all words deleted) and its error message.
    """
    predictions = []
    for number, record in enumerate(records, 1):
        start = time.monotonic()
        row = {'clip_id': record['clip_id'], 'prediction': '', 'capped': False}
        try:
            text = transcribe(Path(root) / record['audio_path'])
            if not isinstance(text, str):
                raise TypeError(f'model returned {type(text).__name__}, not text')
            row['prediction'] = text.strip()
        except Exception as error:  # noqa: BLE001 - any model failure is recorded per clip
            row['error'] = f'{type(error).__name__}: {error}'
        row['seconds'] = round(time.monotonic() - start, 3)
        predictions.append(row)
        log(json.dumps({'clip': number, 'of': len(records), 'clip_id': row['clip_id'],
                        'error': row.get('error'), 'seconds': row['seconds']}, ensure_ascii=False))
    return predictions


def run_baseline(*, model: str, revision: str, settings: dict, output_script: str, split: Path,
                 output_json: Path, root: Path, transcribe: Callable[[Path], str],
                 max_clips: int = 0) -> dict:
    """Transcribe a split with `transcribe` and write the result JSON. Returns its scores.

    `scores` compares outputs with the split's Roman references as `whisper_eval` does; for a
    Tamil-script model they are near 1.0 by design. The fair Tamil-script score comes from
    `score_baselines.py`, against IndicVoices' own Tamil transcripts.
    """
    if output_script not in OUTPUT_SCRIPTS:
        raise ValueError(f'output_script must be one of {OUTPUT_SCRIPTS}, got {output_script!r}')
    if max_clips < 0:
        raise ValueError(f'max_clips must be 0 (all) or more, got {max_clips}')
    root = Path(root).resolve()
    check_output_path(root, output_json)
    records = read_split(split)
    if max_clips:
        records = records[:max_clips]
    predictions = transcribe_all(records, root, transcribe)
    scores = score_split(records, [row['prediction'] for row in predictions])
    scores['failed_clips'] = sum('error' in row for row in predictions)
    payload = {'model': model, 'revision': revision, 'settings': settings,
               'output_script': output_script, 'max_clips': max_clips,
               'split': str(split), 'split_sha256': sha256(split),
               'scores': scores, 'predictions': predictions}
    output_json = Path(output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open('x', encoding='utf-8') as stream:  # 'x' refuses to overwrite an earlier run
        stream.write(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    return scores
