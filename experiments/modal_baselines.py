"""Score two non-Whisper baselines on Modal: Bodhan Flex (Roman output) and IndicConformer (Tamil script).

Results go to private_outputs/eval/<name>.json on the `tanglish-asr` volume, in the same shape as
modal_finetune.py::evaluate. Both models are gated on Hugging Face: accept each model's terms with
the account whose token is stored in the Modal secret `huggingface-secret` (key HF_TOKEN).

Usage (run from the repo root; smoke-test 20 clips first, then the full split under a new name):
    modal run experiments/modal_baselines.py::bodhan --name bodhan_flex_smoke --max-clips 20
    modal run experiments/modal_baselines.py::bodhan --name bodhan_flex_test
    modal run experiments/modal_baselines.py::conformer --name indic_conformer_smoke --max-clips 20
    modal run experiments/modal_baselines.py::conformer --name indic_conformer_test
"""
import json
import re
from pathlib import Path

import modal

from tanglish_asr.cloud import remote_data_dir

REMOTE_ROOT = Path('/root/asr')
NAME_PATTERN = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]*')
DEFAULT_SPLIT = 'private_outputs/finetune_data_v2/test.jsonl'

# Bodhan Flex: the same commit and call as the October 2026 pilot run
# (ASR_archive/experiments/indic_flex_check.py): lang 'ta', mode 'romanized', greedy, 512 new tokens.
BODHAN_MODEL = 'bodhan-ai/indic-transcribe-flex'
BODHAN_REVISION = 'ecba9bac9013c0340fe814b336897ee51ed80be9'
BODHAN_SETTINGS = {'lang': 'ta', 'mode': 'romanized', 'max_new_tokens': 512, 'dtype': 'float32'}

# IndicConformer: commit current on 2026-12-18. Its model card is gated and was not readable when this
# was written, so the call below (model(waveform, language, decoder)) is unverified until the smoke run.
CONFORMER_MODEL = 'ai4bharat/indic-conformer-600m-multilingual'
CONFORMER_REVISION = '2a77d305038dfc502fd9464e7d028b90381976cb'
CONFORMER_DECODERS = ('rnnt', 'ctc')

app = modal.App('tanglish-baselines')
volume = modal.Volume.from_name('tanglish-asr')
hf_secret = modal.Secret.from_name('huggingface-secret')

# Package versions of the October Bodhan run (its environment.json), which ran this model successfully.
bodhan_image = (
    modal.Image.debian_slim(python_version='3.11')
    .apt_install('libsndfile1')
    .pip_install('torch==2.11.0', 'torchaudio==2.11.0', 'transformers==5.19.0', 'sentencepiece==0.2.1',
                 'soundfile==0.14.0', 'safetensors==0.8.0', 'numpy==2.4.6', 'tokenizers==0.23.3',
                 'huggingface_hub==2.2.0')
    .add_local_python_source('tanglish_asr')
)
conformer_image = (
    modal.Image.debian_slim(python_version='3.11')
    .apt_install('libsndfile1')
    .pip_install('torch==2.11.0', 'torchaudio==2.11.0', 'transformers==5.19.0', 'onnxruntime==1.32.0',
                 'soundfile==0.14.0', 'safetensors==0.8.0', 'numpy==2.4.6', 'tokenizers==0.23.3',
                 'huggingface_hub==2.2.0')
    .add_local_python_source('tanglish_asr')
)
VOLUMES = {str(REMOTE_ROOT / 'private_outputs'): volume}


@app.function(image=bodhan_image, gpu='T4', cpu=4, timeout=4 * 3600, secrets=[hf_secret], volumes=VOLUMES)
def bodhan_remote(split: str, output_json: str, max_clips: int) -> dict:
    import sys

    import torch
    from huggingface_hub import snapshot_download

    from tanglish_asr.baseline_eval import run_baseline

    folder = snapshot_download(BODHAN_MODEL, revision=BODHAN_REVISION,
                               ignore_patterns=['nemo/*', '*.png'])  # the HF wrapper only, as in October
    sys.path.insert(0, folder)
    from indic_transcribe import IndicTranscribe  # the model repo's own wrapper

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    asr = IndicTranscribe.from_pretrained(folder, device=device, dtype=torch.float32)

    def transcribe(audio: Path) -> str:
        return asr(str(audio), lang=BODHAN_SETTINGS['lang'], mode=BODHAN_SETTINGS['mode'],
                   max_new_tokens=BODHAN_SETTINGS['max_new_tokens'])

    return _run(BODHAN_MODEL, BODHAN_REVISION, {**BODHAN_SETTINGS, 'device': device}, 'roman',
                split, output_json, transcribe, max_clips, run_baseline)


@app.function(image=conformer_image, cpu=8, memory=16384, timeout=4 * 3600, secrets=[hf_secret],
              volumes=VOLUMES)
def conformer_remote(split: str, output_json: str, decoder: str, max_clips: int) -> dict:
    import torch
    from transformers import AutoModel

    from tanglish_asr.baseline_eval import run_baseline
    from tanglish_asr.whisper_data import load_wav

    model = AutoModel.from_pretrained(CONFORMER_MODEL, revision=CONFORMER_REVISION, trust_remote_code=True)

    def transcribe(audio: Path) -> str:
        waveform = torch.from_numpy(load_wav(audio)).unsqueeze(0)  # (1, samples), 16 kHz mono
        return model(waveform, 'ta', decoder)

    return _run(CONFORMER_MODEL, CONFORMER_REVISION, {'language': 'ta', 'decoder': decoder, 'device': 'cpu'},
                'tamil', split, output_json, transcribe, max_clips, run_baseline)


def _run(model, revision, settings, output_script, split, output_json, transcribe, max_clips, run_baseline):
    try:
        scores = run_baseline(model=model, revision=revision, settings=settings, output_script=output_script,
                              split=REMOTE_ROOT / split, output_json=REMOTE_ROOT / output_json,
                              root=REMOTE_ROOT, transcribe=transcribe, max_clips=max_clips)
    except (ValueError, OSError) as error:
        return {'error': f'{type(error).__name__}: {error}'}
    volume.commit()
    return scores


def _checked(name: str, split: str, max_clips: int) -> tuple[str, str]:
    if not NAME_PATTERN.fullmatch(name):
        raise SystemExit(f'name must match [A-Za-z0-9][A-Za-z0-9_-]*, got {name!r}')
    if max_clips < 0:
        raise SystemExit(f'max_clips must be 0 (all) or more, got {max_clips}')
    try:
        return remote_data_dir(split), f'private_outputs/eval/{name}.json'
    except ValueError as error:
        raise SystemExit(str(error)) from error


def _report(scores: dict) -> None:
    if 'error' in scores:
        print(scores['error'])
        raise SystemExit(1)
    print(json.dumps(scores, indent=2, allow_nan=False))
    if scores.get('failed_clips'):
        print(f"WARNING: {scores['failed_clips']} clips failed; their errors are in the result JSON")


@app.local_entrypoint()
def bodhan(name: str, split: str = DEFAULT_SPLIT, max_clips: int = 0) -> None:
    """Bodhan Flex in romanized mode. max_clips: score only the first N clips (0 = all)."""
    split, output = _checked(name, split, max_clips)
    _report(bodhan_remote.remote(split, output, max_clips))


@app.local_entrypoint()
def conformer(name: str, split: str = DEFAULT_SPLIT, decoder: str = 'rnnt', max_clips: int = 0) -> None:
    """IndicConformer, Tamil script. decoder: 'rnnt' (default) or 'ctc'."""
    if decoder not in CONFORMER_DECODERS:
        raise SystemExit(f'decoder must be one of {CONFORMER_DECODERS}, got {decoder!r}')
    split, output = _checked(name, split, max_clips)
    _report(conformer_remote.remote(split, output, decoder, max_clips))
