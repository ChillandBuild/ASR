"""Build the targeted suffix audit (PRD Phase 1, step 3), separate from the 300-clip sample.

Flagged pairs follow the rule of docs/paper_handoff.md A3: the draft word is longer than 3 letters and
ends in -la, the system word ends in -il, and the first three letters match. Controls are unflagged
substitutions from both systems. The listener sees two word forms in random order and picks the one
heard. The sheet names no system and does not say which form is the draft; the key does.
This is an enriched sample: never mix it into estimates for the 833 clips.

Usage (from the repo root): python experiments/make_suffix_audit.py --out DIR
"""
import argparse
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from tanglish_asr.listening import write_sheet  # noqa: E402
from tanglish_asr.normalize import cleanup  # noqa: E402
from tanglish_asr.study import prediction_rows  # noqa: E402
from tanglish_asr.tolerant import align  # noqa: E402

SPLIT = Path('private_outputs/finetune_data_v4/test.jsonl')
RESULTS = {'flex': Path('private_outputs/eval/bodhan_flex_test.json'),
           'turbo_v1b': Path('private_outputs/eval/turbo_soup_v1b_test.json')}
CONTROLS_PER_SYSTEM, SEED = 62, 42


def flagged(reference: str, output: str) -> bool:
    return (len(reference) > 3 and reference.endswith('la') and output.endswith('il')
            and reference[:3] == output[:3])


def substitutions(split, result, system):
    """Every substituted word pair, with the two draft words on each side to help find it."""
    for record, row in zip(split, prediction_rows(result, split, system, 'split')):
        words, position = cleanup(record['text']).split(), 0
        for operation, reference, output in align(words, row['cleaned_text'].split()):
            if operation == 'substitute':
                yield {'clip_id': record['clip_id'], 'source_audio': record['audio_path'], 'system': system,
                       'position': position, 'draft_word': reference, 'system_word': output,
                       'before': ' '.join(words[max(0, position - 2):position]),
                       'after': ' '.join(words[position + 1:position + 3])}
            position += operation != 'insert'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out
    if out.exists():
        raise SystemExit(f'{out} already exists; not overwriting it')
    split = [json.loads(line) for line in SPLIT.read_text(encoding='utf-8').splitlines() if line.strip()]
    rng, chosen, counts = random.Random(SEED), [], {}
    for system, path in RESULTS.items():
        pairs = list(substitutions(split, json.loads(path.read_text(encoding='utf-8')), system))
        hits = [pair for pair in pairs if flagged(pair['draft_word'], pair['system_word'])]
        rest = [pair for pair in pairs if not flagged(pair['draft_word'], pair['system_word'])]
        counts[system] = {'substitutions': len(pairs), 'flagged': len(hits)}
        if system == 'flex':
            top = Counter((p['draft_word'], p['system_word']) for p in hits).most_common(5)
        chosen += [{**p, 'kind': 'flagged'} for p in hits]
        chosen += [{**p, 'kind': 'control'} for p in rng.sample(rest, CONTROLS_PER_SYSTEM)]
    rng.shuffle(chosen)

    (out / 'listener/audio').mkdir(parents=True)
    clips = {clip: f'clip_{n:03d}' for n, clip in enumerate(dict.fromkeys(p['clip_id'] for p in chosen), 1)}
    sheet, key = [], []
    for number, pair in enumerate(chosen, 1):
        audio = f"audio/{clips[pair['clip_id']]}.wav"
        if not (out / 'listener' / audio).exists():
            shutil.copyfile(pair['source_audio'], out / 'listener' / audio)
        draft_first = rng.random() < 0.5
        forms = (pair['draft_word'], pair['system_word'])
        sheet.append({'item': f'word_{number:03d}', 'audio': audio, 'words_before': pair['before'],
                      'form_1': forms[not draft_first], 'form_2': forms[draft_first],
                      'words_after': pair['after'], 'heard': '', 'same_meaning': '', 'actual_word': '', 'notes': ''})
        key.append({'item': f'word_{number:03d}', 'draft_is': 'form_1' if draft_first else 'form_2', **pair})
    write_sheet(out / 'listener/words.csv', sheet)
    write_sheet(out / 'key.csv', key)
    (out / 'listener/README.md').write_text(
        '# Word check\n\nPlay the clip and find the word between "words_before" and "words_after". Those neighbouring '
        'words are a guide and may themselves be wrong.\n\n'
        '- `heard`: write `1`, `2`, `both` (only the spelling differs), `neither` or `unclear`.\n'
        '- `same_meaning`: `yes`, `no` or `unsure`. Would the two forms mean the same thing here?\n'
        '- `actual_word`: fill this in when you chose `neither`.\n\n'
        'Write what was said, not what would be correct in writing. Work alone and keep the recordings private.\n',
        encoding='utf-8')
    summary = {'counts': counts, 'items': len(sheet), 'unique_clips': len(clips),
               'controls_per_system': CONTROLS_PER_SYSTEM, 'seed': SEED, 'top_flagged_pairs': top}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
