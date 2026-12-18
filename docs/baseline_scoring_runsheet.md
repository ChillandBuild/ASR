# Run sheet: scoring 4 baselines on the 833 test clips

Who runs it: Yogesh, on the Windows machine with the Modal CLI. Written 2026-12-18.
Goal: one table comparing our turbo + LoRA and small run 2 with Bodhan Flex, untuned
whisper-large-v3-turbo, vasista22/whisper-tamil-large-v2 and IndicConformer, with plain WER and
spelling-tolerant WER (see `src/tanglish_asr/tolerant.py`).

Every model: run 20 clips first (`--max-clips 20`, name ending `_smoke`), check that the
outputs look like real transcripts, then run all 833 clips under a name ending `_test`. Result files
are never overwritten: a rerun needs a new name.

## 0. Before the first run (once)

1. On Hugging Face, with the account whose token Modal will use, open these two pages and accept
   their terms (both are gated):
   - https://huggingface.co/bodhan-ai/indic-transcribe-flex
   - https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual
2. Create a Hugging Face **read** token, then store it in Modal (type the token yourself):
   ```powershell
   .venv\Scripts\python.exe -m modal secret create huggingface HF_TOKEN=<your token>
   ```
3. Pull this branch, and set up the shell as for every Modal run:
   ```powershell
   $env:PYTHONUTF8 = "1"; $env:PYTHONIOENCODING = "utf-8"; $env:PYTHONPATH = "src"
   ```

## 1. Untuned whisper-large-v3-turbo (writes Tamil script)

```powershell
.venv\Scripts\python.exe -m modal run experiments/modal_finetune.py::evaluate --model openai/whisper-large-v3-turbo --revision 41f01f3fe87f28c78e2fbf8b568835947dd65ed9 --name turbo_untuned_smoke --max-clips 20 --batch-size 4
.venv\Scripts\python.exe -m modal run experiments/modal_finetune.py::evaluate --model openai/whisper-large-v3-turbo --revision 41f01f3fe87f28c78e2fbf8b568835947dd65ed9 --name turbo_untuned_test --batch-size 4
```
Its printed WER will be near 1.0: it is scored there against Roman references. That is expected; the
fair score comes in step 6.

## 2. vasista22/whisper-tamil-large-v2 (writes Tamil script)

It was saved by an old transformers version without Whisper's language table, so the table is
borrowed from OpenAI's large-v2 (same token numbers; the code refuses if they differ).
```powershell
.venv\Scripts\python.exe -m modal run experiments/modal_finetune.py::evaluate --model vasista22/whisper-tamil-large-v2 --revision 3a873037a83df3ef2f62cc40ea38f6568db194d9 --generation-config-from openai/whisper-large-v2 --name vasista22_large_v2_smoke --max-clips 20 --batch-size 4
.venv\Scripts\python.exe -m modal run experiments/modal_finetune.py::evaluate --model vasista22/whisper-tamil-large-v2 --revision 3a873037a83df3ef2f62cc40ea38f6568db194d9 --generation-config-from openai/whisper-large-v2 --name vasista22_large_v2_test --batch-size 4
```

## 3. Bodhan Flex, romanized mode (writes Roman)

Same model commit and settings as the October pilot run.
```powershell
.venv\Scripts\python.exe -m modal run experiments/modal_baselines.py::bodhan --name bodhan_flex_smoke --max-clips 20
.venv\Scripts\python.exe -m modal run experiments/modal_baselines.py::bodhan --name bodhan_flex_test
```
If the smoke run prints a `WARNING: N clips failed`, open the result JSON: each failed clip has an
`error` field. Send the error before running all 833.

## 4. IndicConformer (writes Tamil script)

**The loading code is unverified**: the model card was gated when it was written. If the smoke run
fails, stop and send the full error (it most likely needs a change in `conformer_remote`).
```powershell
.venv\Scripts\python.exe -m modal run experiments/modal_baselines.py::conformer --name indic_conformer_smoke --max-clips 20
.venv\Scripts\python.exe -m modal run experiments/modal_baselines.py::conformer --name indic_conformer_test
```

## 5. Download the result files

```powershell
foreach ($n in "turbo_soup_v1b_test","small_v2_specaug_test_cap","turbo_untuned_test","vasista22_large_v2_test","bodhan_flex_test","indic_conformer_test") {
  .venv\Scripts\python.exe -m modal volume get tanglish-asr "eval/$n.json" "private_outputs/eval/$n.json"
}
```
Also needed locally: `private_outputs/finetune_data_v2/test.jsonl` and
`private_outputs/Indic Voices/test_candidates.csv` (IndicVoices' own Tamil transcripts; copy it from
the project machine if it is missing).

## 6. Score everything in one table (runs locally, no GPU)

```powershell
.venv\Scripts\python.exe -m tanglish_asr.score_baselines --split private_outputs/finetune_data_v2/test.jsonl --candidates "private_outputs/Indic Voices/test_candidates.csv" --roman turbo_lora=private_outputs/eval/turbo_soup_v1b_test.json --roman small_run2=private_outputs/eval/small_v2_specaug_test_cap.json --roman bodhan_flex=private_outputs/eval/bodhan_flex_test.json --tamil turbo_untuned=private_outputs/eval/turbo_untuned_test.json --tamil vasista22_large_v2=private_outputs/eval/vasista22_large_v2_test.json --tamil indic_conformer=private_outputs/eval/indic_conformer_test.json --out private_outputs/eval/baseline_comparison
```
It writes `baseline_comparison.md` (the table) and `baseline_comparison.json` (every number).
To score smoke runs, add `--allow_partial`.

**Calibration check**: in the second table, `turbo_lora` under `difflib@0.8` should forgive about
1,657 substitutions (the figure in docs/whisper_finetune_results.md section 7). If it is far off, say so
before trusting the tolerant numbers. The headline column is `edit@0.8`, which is stricter.

## What the table means

- **roman** rows are scored against the Gemini Roman drafts; **tamil** rows against IndicVoices'
  own Tamil-script transcripts. Compare WER within a view, not across views.
- **IndicVoices-valid clips** are the test clips IndicVoices put in its own validation split (roughly
  100 of 833). The rest come from IndicVoices' train split, which baselines trained on IndicVoices may
  have heard. If a baseline does much better on all clips than on these, suspect that.
- **Capped (word / token)**: outputs cut at 6 words per second of audio plus 10 (every model), and
  outputs cut by Whisper's own token cap (Whisper models only).
