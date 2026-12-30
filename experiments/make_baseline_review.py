"""Build a listen-and-compare HTML page for several models, with WER and CER per clip and overall.

Roman models are compared with the split's Roman references, Tamil-script models with IndicVoices' own
Tamil transcripts. Scores use the same word cap and cleaning as `tanglish_asr.score_baselines`, so the
table at the top matches the official one. Clips are sorted best to worst by the first model given.

Put the page in `private_outputs/` so the audio links work. It holds transcripts of real people: keep it local.

    python experiments/make_baseline_review.py \
        --split private_outputs/finetune_data_v2/test.jsonl \
        --candidates "private_outputs/Indic Voices/test_candidates.csv" \
        --roman bodhan_flex=private_outputs/eval/bodhan_flex_test.json \
        --tamil indic_conformer=private_outputs/eval/indic_conformer_test.json \
        --out private_outputs/baseline_review.html
"""
from __future__ import annotations

import argparse
import html
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tanglish_asr.evaluate import score_pairs
from tanglish_asr.normalize import cleanup
from tanglish_asr.score_baselines import HEADLINE, load_candidates, parse_result_argument
from tanglish_asr.tolerant import cap_words, score_tolerant
from tanglish_asr.whisper_data import read_split

HEAD = ('<!doctype html><meta charset="utf-8"><title>Model comparison review</title><style>'
        'body{font:15px system-ui;max-width:1000px;margin:20px auto;padding:0 12px}'
        'table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:5px 9px;text-align:left}'
        '.c{border:1px solid #ccc;border-radius:8px;padding:10px;margin:10px 0}'
        '.l{color:#666;font-size:12px;margin-top:8px}'
        '.bad{background:#fff3f3}.good{background:#f3fff3}audio{width:100%}</style>')


def score_model(job: tuple) -> dict:
    """Score one model, each clip once (the character distance is the slow part).

    The totals are summed from the per-clip edit counts, so they equal `score_baselines`' numbers.
    """
    name, view, result, split_records, candidates, allow_partial = job
    predictions = {row['clip_id']: row for row in result['predictions']}
    missing = [r['clip_id'] for r in split_records if r['clip_id'] not in predictions]
    if missing and not allow_partial:
        raise ValueError(f'{name}: {len(missing)} split clips have no prediction (use --allow_partial)')
    pairs, clips = [], {}
    totals = {'word_errors': [0, 0], 'character_errors': [0, 0]}
    for record in split_records:
        clip_id = record['clip_id']
        if clip_id not in predictions:
            continue
        output = predictions[clip_id]
        reference = record['text'] if view == 'roman' else candidates[clip_id]['tamil_reference']
        text, _ = cap_words(output['prediction'], record['duration_s'])
        pair = (cleanup(reference), cleanup(text))
        scores = score_pairs([pair])
        for key, total in totals.items():
            counts = scores[key]
            total[0] += counts['substitutions'] + counts['deletions'] + counts['insertions']
            total[1] += counts['reference_units']
        pairs.append(pair)
        clips[clip_id] = {'wer': scores['wer'], 'cer': scores['cer'], 'reference': reference,
                          'shown': f"FAILED: {output['error']}" if 'error' in output else output['prediction']}
    tolerant = score_tolerant(pairs)['tolerant'][HEADLINE]['wer']
    words, characters = totals['word_errors'], totals['character_errors']
    return {'name': name, 'view': view, 'clips': clips, 'wer': words[0] / words[1],
            'cer': characters[0] / characters[1], 'tolerant_wer': tolerant,
            'failed': sum('error' in predictions[clip_id] for clip_id in clips)}


def build_page(split_records: list[dict], scored: list[dict], audio_root: str) -> str:
    """The page for models scored by `score_model`, showing the clips every model covers."""
    records = [r for r in split_records if all(r['clip_id'] in model['clips'] for model in scored)]
    cards = []
    for record in records:
        clip_id, blocks = record['clip_id'], []
        for model in scored:
            clip, name = model['clips'][clip_id], html.escape(model['name'])
            blocks.append(f'<div class="l">{name} &middot; WER {clip["wer"]:.2f} &middot; CER {clip["cer"]:.2f}</div>'
                          f'{html.escape(clip["shown"])}'
                          f'<div class="l">Reference for {name}</div>{html.escape(clip["reference"])}')
        source = record['audio_path']
        if audio_root and source.startswith(audio_root):
            source = source[len(audio_root):]
        first_wer = scored[0]['clips'][clip_id]['wer']
        css = 'good' if first_wer < 0.20 else 'bad' if first_wer > 0.60 else ''
        cards.append((first_wer, clip_id,
                      f'<div class="c {css}"><b>{clip_id}</b> &middot; {record["duration_s"]:.1f}s'
                      f'<audio controls preload="none" src="{html.escape(source)}"></audio>{"".join(blocks)}</div>\n'))
    table = ''.join(f'<tr><td>{html.escape(m["name"])}</td><td>{m["view"]}</td><td>{len(m["clips"])}</td>'
                    f'<td>{m["wer"]:.3f}</td><td>{m["tolerant_wer"]:.3f}</td><td>{m["cer"]:.3f}</td>'
                    f'<td>{m["failed"]}</td></tr>' for m in scored)
    note = ('Lower is better. Roman references are machine drafts, not human-checked. Roman and Tamil rows are '
            'scored against different references, so compare scores only within the same view.')
    return (f'{HEAD}<h1>Model comparison: {len(records)} clips</h1><p>{note}</p>'
            '<table><tr><th>Model</th><th>View</th><th>Clips</th><th>WER</th><th>Spelling-tolerant WER</th>'
            f'<th>CER</th><th>Failed clips</th></tr>{table}</table>\n'
            + ''.join(card for _, _, card in sorted(cards, key=lambda c: (c[0], c[1]))))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Build the multi-model review page.')
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--roman', action='append', default=[], metavar='NAME=PATH')
    parser.add_argument('--tamil', action='append', default=[], metavar='NAME=PATH')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--audio_root', default='private_outputs/')
    parser.add_argument('--allow_partial', action='store_true', help='accept smoke runs covering some clips')
    args = parser.parse_args(argv)
    split_records, candidates = read_split(args.split), load_candidates(args.candidates)
    jobs = []
    for view, items in (('roman', args.roman), ('tamil', args.tamil)):
        for item in items:
            name, path = parse_result_argument(item)
            result = json.loads(path.read_text(encoding='utf-8'))
            jobs.append((name, view, result, split_records, candidates, args.allow_partial))
    if not jobs:
        parser.error('give at least one --roman or --tamil result')
    with ProcessPoolExecutor(max_workers=min(4, len(jobs))) as pool:
        scored = list(pool.map(score_model, jobs))
    args.out.write_text(build_page(split_records, scored, args.audio_root), encoding='utf-8')
    for model in scored:
        print(f"{model['name']}: clips {len(model['clips'])}  WER {model['wer']:.4f}  "
              f"tolerant WER {model['tolerant_wer']:.4f}  CER {model['cer']:.4f}")
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
