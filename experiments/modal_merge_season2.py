"""Merge the Season 2 podcast clips into the base train split, entirely on the `tanglish-asr` volume.

Nothing is uploaded or downloaded: the job reads the base split and the Season 2 folder that are
already on the volume and writes a NEW split folder next to them. The base split is not changed.

Usage (run from the repo root; paths are relative to the volume's `private_outputs/`):
    modal volume ls tanglish-asr /                     # find where the Season 2 folder is
    modal run experiments/modal_merge_season2.py::main --season-dir private_outputs/<season2 folder> --dry-run
    modal run experiments/modal_merge_season2.py::main --season-dir private_outputs/<season2 folder>
Then train with `--data-dir private_outputs/finetune_data_all`.
"""
import json
from pathlib import Path

import modal

from tanglish_asr.extra_data import build_merged_split

REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = Path('/root/asr')

app = modal.App('tanglish-merge-season2')
volume = modal.Volume.from_name('tanglish-asr')
image = modal.Image.debian_slim(python_version='3.11').add_local_python_source('tanglish_asr')


@app.function(image=image, timeout=3600, volumes={str(REMOTE_ROOT / 'private_outputs'): volume})
def merge_remote(season_dir: str, base_dir: str, output_dir: str, include_cut: bool,
                 dry_run: bool) -> dict:
    volume.reload()
    report = build_merged_split(REMOTE_ROOT / season_dir, REMOTE_ROOT / base_dir,
                                REMOTE_ROOT / output_dir, REMOTE_ROOT, include_cut, dry_run)
    if not dry_run:
        volume.commit()
    return report


@app.local_entrypoint()
def main(season_dir: str, base_dir: str = 'private_outputs/finetune_data_v2',
         output_dir: str = 'private_outputs/finetune_data_all', include_cut: bool = False,
         dry_run: bool = False) -> None:
    report = merge_remote.remote(season_dir, base_dir, output_dir, include_cut, dry_run)
    print(json.dumps(report, ensure_ascii=False, indent=2))
