"""Transcribe a split with Parakeet Tamil Kili [S02] on Modal. Output is mixed script (Tamil + English).

The model file is downloaded and checksum-verified while the image is built. The job itself has no
network access and sees the speech volume read-only; transcripts return to this computer. Decoding is
the model card's default: greedy, no language model, local attention [256, 256].

Usage (from the repo root; smoke-test 20 clips first):
    modal run experiments/modal_kili.py --out private_outputs/eval/kili_smoke20.json --max-clips 20
    modal run experiments/modal_kili.py --out private_outputs/eval/kili_test.json
"""
import hashlib
import json
import random
from pathlib import Path

import modal

MODEL, REVISION = 'shrirajh/parakeet-tamil-kili', '9601f5f6d330745ba308f77eb7021d65ae4a9ca9'
FILE, FILE_SHA256 = 'parakeet-tamil-kili.nemo', 'db5d94cd206d225ed90b25cdef5088172cb25ddffbcfc5e920dd990ea2845332'
REMOTE_ROOT, BATCH = Path('/root/asr'), 16

app = modal.App('tanglish-kili')
volume = modal.Volume.from_name('tanglish-asr')
image = (
    modal.Image.debian_slim(python_version='3.12')
    .apt_install('libsndfile1', 'ffmpeg')
    .pip_install('nemo_toolkit[asr]>=3.0', 'torch==2.11.0', 'torchaudio==2.11.0', 'soundfile>=0.12')
    .run_commands(
        f"python -c \"from huggingface_hub import hf_hub_download as d; d('{MODEL}', '{FILE}', revision='{REVISION}', local_dir='/model')\"",
        f"echo '{FILE_SHA256}  /model/{FILE}' | sha256sum -c -")
)


@app.function(image=image, gpu='T4', cpu=4, memory=16384, timeout=3600, block_network=True,
              volumes={str(REMOTE_ROOT / 'private_outputs'): volume.read_only()})
def transcribe(audio_paths: list[str]) -> dict:
    import importlib.metadata as metadata
    import time

    import nemo.collections.asr as nemo_asr
    import torch

    model = nemo_asr.models.ASRModel.restore_from(f'/model/{FILE}', map_location='cuda').eval()
    model.change_attention_model('rel_pos_local_attn', [256, 256])
    start = time.monotonic()
    with torch.inference_mode():
        outputs = model.transcribe([str(REMOTE_ROOT / path) for path in audio_paths], batch_size=BATCH)
    return {'texts': [output.text for output in outputs], 'seconds': round(time.monotonic() - start, 1),
            'peak_gpu_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2), 'gpu': torch.cuda.get_device_name(),
            'versions': {name: metadata.version(name) for name in ('nemo_toolkit', 'torch')}}


@app.local_entrypoint()
def main(out: str, split: str = 'private_outputs/finetune_data_v4/test.jsonl', max_clips: int = 0) -> None:
    target = Path(out)
    if target.exists():
        raise SystemExit(f'{target} already exists; not overwriting it')
    raw = Path(split).read_bytes()
    rows = [json.loads(line) for line in raw.decode('utf-8').splitlines() if line.strip()]
    if max_clips:
        rows = random.Random(42).sample(rows, max_clips)
    result = transcribe.remote([row['audio_path'] for row in rows])
    texts = result.pop('texts')
    if len(texts) != len(rows):
        raise SystemExit(f'got {len(texts)} transcripts for {len(rows)} clips')
    audio = sum(row['duration_s'] for row in rows)
    payload = {'model': MODEL, 'revision': REVISION, 'output_script': 'mixed',
               'settings': {'decoding': 'greedy', 'language_model': None, 'attention': [256, 256], 'batch': BATCH},
               'split': split, 'split_sha256': hashlib.sha256(raw).hexdigest(), 'max_clips': max_clips,
               'run': {**result, 'audio_seconds': round(audio, 1), 'real_time_factor': round(result['seconds'] / audio, 4)},
               'predictions': [{'clip_id': row['clip_id'], 'prediction': text.strip(), 'capped': False}
                               for row, text in zip(rows, texts)]}
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
    print(json.dumps({**payload['run'], 'clips': len(rows), 'empty': sum(not text.strip() for text in texts)}))
