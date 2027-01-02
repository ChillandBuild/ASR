"""Build the offline listening pack for the 300-clip audit (PRD Phase 1, step 2).

Each listener gets a practice folder and a main folder: one HTML page plus renamed audio, with no
draft, model output or clip id. Practice clips come from the validation split, one per speaker, so
they cannot overlap the audit. The practice key stays in manifests/. Refuses to overwrite a pack.

Usage (from the repo root): python experiments/make_listener_pack.py
"""
import csv
import json
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from tanglish_asr.listening import read_sheet  # noqa: E402

STUDY = Path('private_outputs/faithful_asr/pilot_v1')
VAL = Path('private_outputs/finetune_data_v4/val.jsonl')
TEMPLATE = Path(__file__).with_name('listener_page.html')
PRACTICE_CLIPS, SEED = 30, 42


def pick_practice(rows: list[dict], count: int, seed: int) -> list[dict]:
    """A third short, a third medium, a third long, never two clips from one speaker."""
    rows = random.Random(seed).sample(rows, len(rows))
    bands = [[r for r in rows if low <= r['duration_s'] < high] for low, high in ((0, 5), (5, 10), (10, 1e9))]
    chosen, speakers = [], set()
    for band in bands:
        fresh = []
        for row in band:
            if row['speaker_id'] not in speakers and len(fresh) < count // 3:
                fresh.append(row)
                speakers.add(row['speaker_id'])
        chosen += fresh
    if len(chosen) != count:
        raise ValueError(f'only {len(chosen)} practice clips available')
    return random.Random(seed + 1).sample(chosen, count)


def write_task(folder: Path, name: str, title: str, audio: dict[str, Path]) -> None:
    (folder / 'audio').mkdir(parents=True)
    for item, source in audio.items():
        shutil.copyfile(source, folder / 'audio' / f'{item}.wav')
    task = json.dumps({'name': name, 'title': title, 'items': list(audio)})
    page = TEMPLATE.read_text(encoding='utf-8').replace('/*TASK*/null', task)
    (folder / 'START_HERE.html').write_text(page, encoding='utf-8')


def main() -> None:
    pack, key_path = STUDY / 'review/listener_pack', STUDY / 'manifests/practice30_key.csv'
    if pack.exists() or key_path.exists():
        raise SystemExit(f'{pack} or {key_path} already exists; not overwriting it')
    val = [json.loads(line) for line in VAL.read_text(encoding='utf-8').splitlines() if line.strip()]
    practice = {f'practice_{n:02d}': row for n, row in enumerate(pick_practice(val, PRACTICE_CLIPS, SEED), 1)}
    main_audio = {row['item']: STUDY / 'review' / row['audio'] for row in read_sheet(STUDY / 'review/annotator_A.csv')}
    for who in 'AB':
        write_task(pack / f'listener_{who}/1_practice', f'listener_{who}_practice', 'Practice: 30 clips',
                   {item: Path(row['audio_path']) for item, row in practice.items()})
        write_task(pack / f'listener_{who}/2_main', f'listener_{who}_main', 'Main task: 300 clips', main_audio)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    with key_path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['item', 'clip_id', 'speaker_id', 'duration_s'])
        writer.writerows([item, r['clip_id'], r['speaker_id'], r['duration_s']] for item, r in practice.items())
    print(f"wrote {pack}; practice {sum(r['duration_s'] for r in practice.values()) / 60:.1f} min")


if __name__ == '__main__':
    main()
