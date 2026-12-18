"""Build a listen-and-compare HTML page of every test clip, sorted best to worst.

Stdlib only. Each card shows the clip's audio, the draft reference, the new model's output and an old
model's output. The per-clip WER is the rough one used for the earlier small-model page: lowercase, hyphens
deleted, apostrophes and other punctuation turned into spaces, word-level edit distance over the reference
word count, rounded to 2 decimals. It will not match the official WER exactly. Cards under 0.20 are green and
over 0.60 red.

Run from the repo root. Audio paths in the test list are made relative to the page, so put the page in
`private_outputs/` next to `Indic Voices/` (or pass --audio_root) and open it from there:

    python experiments/make_test_review.py \
        --split private_outputs/finetune_data_v2/test.jsonl \
        --new private_outputs/eval/turbo_soup_v1b_test.json \
        --old private_outputs/eval/small_v2_specaug_test_cap.json \
        --out private_outputs/test_review_turbo.html
"""
from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path

GOOD_BELOW = 0.20
BAD_ABOVE = 0.60

HEAD = ('<!doctype html><meta charset="utf-8"><title>Test clips review</title><style>'
        'body{font:15px system-ui;max-width:1000px;margin:20px auto;padding:0 12px}'
        '.c{border:1px solid #ccc;border-radius:8px;padding:10px;margin:10px 0}'
        '.l{color:#666;font-size:12px;text-transform:uppercase;margin-top:6px}'
        '.bad{background:#fff3f3}.good{background:#f3fff3}audio{width:100%}</style>')
NOTE = ('Reference = machine draft transcript (not human-checked). Per-clip WER here is a rough lowercase, '
        'punctuation-free score, so it will not exactly match the official number.')


def words(text: str) -> list[str]:
    text = text.lower().replace('-', '')
    return re.sub(r"[^\w\s]", ' ', text.replace("'", ' ')).split()


def edit_distance(a: list[str], b: list[str]) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]


def clip_wer(reference: str, hypothesis: str) -> float:
    """Unrounded per-clip WER; cards are sorted by this and show it rounded to 2 decimals."""
    ref = words(reference)
    return edit_distance(ref, words(hypothesis)) / max(1, len(ref))


def read_predictions(path: Path) -> dict[str, str]:
    result = json.loads(path.read_text(encoding='utf-8'))
    return {row['clip_id']: row['prediction'] for row in result['predictions']}


def build_page(rows: list[dict], new: dict[str, str], old: dict[str, str], audio_root: str,
               extra_note: str = '') -> str:
    for name, preds in (('new', new), ('old', old)):
        missing = [row['clip_id'] for row in rows if row['clip_id'] not in preds]
        if missing:
            raise ValueError(f'{len(missing)} test clip(s) have no {name} prediction, e.g. {missing[0]}')
    scored = sorted(((clip_wer(row['text'], new[row['clip_id']]), row['clip_id'], row) for row in rows),
                    key=lambda item: (item[0], item[1]))
    note = NOTE + (' ' + extra_note if extra_note else '')
    parts = [HEAD, f'<h1>Test clips: {len(rows)} (sorted best to worst)</h1><p>{html.escape(note)}</p>\n']
    for exact, clip_id, row in scored:
        wer = round(exact, 2)
        css = 'good' if wer < GOOD_BELOW else 'bad' if wer > BAD_ABOVE else ''
        src = row['audio_path']
        if audio_root and src.startswith(audio_root):
            src = src[len(audio_root):]
        parts.append(
            f'<div class="c {css}"><b>{clip_id}</b> &middot; {row["duration_s"]:.1f}s &middot; clip WER {wer:.2f}'
            f'<audio controls preload="none" src="{html.escape(src)}"></audio>'
            f'<div class="l">Reference (draft)</div>{html.escape(row["text"])}'
            f'<div class="l">New model</div>{html.escape(new[clip_id])}'
            f'<div class="l">Old model</div>{html.escape(old[clip_id])}</div>\n')
    return ''.join(parts)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Build the test-clip review page.')
    parser.add_argument('--split', type=Path, required=True, help='test.jsonl (clip_id, audio_path, text, duration_s)')
    parser.add_argument('--new', type=Path, required=True, help='eval JSON of the model being reviewed')
    parser.add_argument('--old', type=Path, required=True, help='eval JSON of the model to compare against')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--audio_root', default='private_outputs/',
                        help='prefix removed from each audio_path so it is relative to the page')
    parser.add_argument('--note', default='', help='extra sentence under the heading (e.g. which model is which)')
    args = parser.parse_args(argv)
    rows = [json.loads(line) for line in args.split.read_text(encoding='utf-8').splitlines() if line.strip()]
    page = build_page(rows, read_predictions(args.new), read_predictions(args.old), args.audio_root, args.note)
    args.out.write_text(page, encoding='utf-8', newline='')
    print(f'wrote {args.out} ({len(rows)} clips)')


if __name__ == '__main__':
    main()
