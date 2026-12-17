# Soup (LLM fine-tuning CLI): how it works and whether it helps this project

Written 2026-12-10. Sources: the Soup README and docs (models, training, PEFT, performance, data pages) and the
ASR trainer source `src/soup_cli/trainer/asr.py` in https://github.com/MakazhanAlpamys/Soup (v0.78.0 at the time).
Items marked *(unverified)* come from partly-read docs, not from code.

---

## 1. Short answer

| Question | Answer |
|---|---|
| What is Soup? | A command-line wrapper that runs Hugging Face training libraries from one YAML file. It is mainly for text LLMs (Llama, Qwen, Mistral...). |
| Can it fine-tune Whisper? | Yes. It has an `asr` task (added in v0.71.32) that trains any Whisper checkpoint, with full fine-tuning by default or LoRA as an option. |
| Will it beat our full fine-tune? | **Very likely not.** Soup uses the same libraries we already use (transformers, PEFT). It lacks three things that gave us our gains: SpecAugment, choosing the best epoch by WER, and capped, loop-blocked decoding. |
| Is LoRA better than full fine-tuning? | Not in general. LoRA saves memory and cost, and its accuracy is usually close to full fine-tuning, sometimes a bit lower. whisper-small (244M) already fits on our T4 for full fine-tuning, so we don't need LoRA's saving. |
| Where could Soup really help us? | (a) Fine-tuning a **small text LLM to correct Whisper's Tanglish output**, which is Soup's core strength. (b) Possibly LoRA on a **bigger Whisper** (medium / large-v3) that is too big to fully fine-tune on a T4. |

Analogy: Soup is a **universal TV remote**. It can drive many TVs (training methods) with the same buttons (one YAML
file). It does not improve the picture. Our hand-built trainer is a remote made for one TV, with extra buttons
(SpecAugment, WER-based best epoch, loop blocking) that the universal remote lacks.

---

## 2. What Soup is

- Python package `soup-cli` (Apache-2.0). Install `pip install "soup-cli[train]"`, plus extras such as `[audio]`, `[fast]` (Unsloth) and `[mlx]` (Apple Silicon).
- It covers the whole life cycle in one tool: build data, train, evaluate, chat or serve, merge adapters, export (GGUF / ONNX / AWQ / GPTQ), and push to the Hub.
- Its headline feature is **layer streaming**, which lets an 8B text model train with LoRA on a 4 GB laptop GPU (see section 5).
- It is young and changes fast: v0.71 to v0.78 in a short time. Its benchmarks are the author's own and have not been checked independently.

---

## 3. Architecture

```
            soup.yaml  (base, task, backend, modality, data, training, output)
                │
                ▼
   ┌──────────────────────────┐   config/schema.py = single source of truth.
   │ 1. Config + schema check │   Unknown keys are rejected. Invalid combos (e.g. asr + 4bit,
   └────────────┬─────────────┘   vision + unsloth) are refused with a named reason.
                ▼
   ┌──────────────────────────┐   `soup train --dry-run` estimates VRAM and refuses runs that
   │ 2. Pre-flight            │   won't fit; `--result-json` gives a machine-readable report.
   └────────────┬─────────────┘
                ▼
   ┌──────────────────────────┐   Formats: alpaca, sharegpt, chatml, plaintext, preference
   │ 3. Data loader           │   (prompt/chosen/rejected), kto, embedding, vision, audio,
   └────────────┬─────────────┘   asr ({"audio": path, "text": transcript}) ...
                ▼
   ┌──────────────────────────┐   task: sft | pretrain | distill | dpo | grpo | ppo | kto | orpo
   │ 4. Task dispatcher       │         | simpo | ipo | bco | reward_model | prm | embedding
   └────────────┬─────────────┘         | classifier | unlearn | asr | tts | raft ...
                ▼
   ┌──────────────────────────┐   transformers (default, uses HF Trainer / TRL trainers)
   │ 5. Backend               │   unsloth (2–5x faster kernels, text only)
   └────────────┬─────────────┘   mlx (Apple Silicon)
                ▼
   ┌──────────────────────────┐   PEFT: LoRA, DoRA, LoRA+, rsLoRA, VeRA, PiSSA, LoftQ ...
   │ 6. Model wrapping        │   Full fine-tune: lora.r = 0.  Also LISA, GaLore, Spectrum, freeze.
   └────────────┬─────────────┘   Quantisation: bitsandbytes 4/8-bit, GPTQ, AWQ, HQQ, FP8 ...
                ▼
   ┌──────────────────────────┐   Optional: layer streaming, Liger kernels, Cut Cross-Entropy,
   │ 7. Training loop         │   gradient checkpointing tiers, FP8 training.
   └────────────┬─────────────┘
                ▼
   ┌──────────────────────────┐   soup eval / infer / chat / serve (OpenAI-compatible)
   │ 8. After training        │   soup merge, soup export (GGUF...), soup push
   └──────────────────────────┘
```

Key point: **layers 5–7 are the same open libraries we already use** (Hugging Face `transformers`, `peft`). Soup's
value is in the plumbing (config checks, pre-flight, many methods behind one interface), not a new learning algorithm.

---

## 4. Working procedure (typical run)

1. `soup init --template audio` (or chat, code...) writes a starter `soup.yaml`.
2. Prepare data as JSONL. For ASR, one row per clip: `{"audio": "clips/x.wav", "text": "naan office ku poren"}`.
3. `soup data validate` / `soup data inspect` checks the format.
4. `soup train --config soup.yaml --dry-run` runs the pre-flight (VRAM estimate, config refusals).
5. `soup train --config soup.yaml` trains and saves checkpoints to `output/`.
6. `soup infer --task asr ...` transcribes and writes per-row WER/CER and a corpus WER. Its docs call this a "light normaliser", good for before/after comparisons, not absolute scores *(unverified)*.
7. For LoRA runs, `soup merge --adapter ...` folds the adapter into the base model.

Example ASR config (shape from the docs; key names partly unverified):

```yaml
base: openai/whisper-small
task: asr
backend: transformers
data:
  train: ./data/train.jsonl
  format: asr
training:
  epochs: 3
  lr: 1e-4
  batch_size: 2
  # asr_lora: true      # off = full fine-tune (the default for asr)
  # asr_language: ...   # sets Whisper's language/task prefix tokens
output: ./output
```

---

## 5. Layer streaming (the headline feature) and why it doesn't apply to us

**How it works, simply:** picture a 32-floor building (32 model layers) and a lift that holds 2 floors (the GPU).
Soup keeps the whole frozen model in normal RAM or on SSD. It moves **one layer at a time** onto the GPU, computes
it, and swaps in the next one while the current one is working (double buffering on a separate CUDA stream). Only the
small LoRA adapters and their optimizer state stay on the GPU the whole time. Backward needs each layer again, so
every layer is loaded twice per step.

| | Resident training (normal) | Layer streaming |
|---|---|---|
| GPU memory | whole model | ~1 layer + buffers + LoRA |
| Speed | baseline | slower (docs: ~1.43x slower at 0.5B; "buys capacity, not speed") |
| Example (author's numbers) | Llama-3.1-8B does not fit in 4 GB | Llama-3.1-8B NF4 LoRA: ~2.4–3.3 GB peak, ~120–210 tokens/s |

Limits: BETA; only dense **decoder-only text** models (Llama, Qwen, Mistral, Gemma, Phi, DeepSeek-V3); only SFT and
preference losses (no GRPO/PPO); single GPU process; no DoRA, no packing. The author disclosed and fixed a silent
wrong-gradient bug in v0.73.0.

**For us:** Whisper is an encoder-decoder speech model, so streaming does not cover it. We also don't need it:
whisper-small full fine-tuning already fits our T4 (≈244M params × 16 bytes for weights, gradients and Adam state ≈ 4 GB).

---

## 6. Soup's Whisper path vs our trainer (`src/tanglish_asr/finetune.py`)

From reading Soup's `trainer/asr.py`:

| Feature | Soup `task: asr` | Our trainer | Effect on our WER |
|---|---|---|---|
| Training engine | HF `Seq2SeqTrainer` | custom loop, same model class | none |
| Full fine-tune by default | yes (fp32 masters, fp16/bf16 autocast) | yes (fp16 autocast) | none |
| LoRA option | `asr_lora: true`, q_proj + v_proj by default | removed by choice | — |
| Strips duplicated `<|startoftranscript|>` label | yes | yes | none (both correct) |
| Language / task prefix tokens | optional `asr_language` | handled in our pipeline | — |
| **SpecAugment** | **no** | yes | gave 0.388 → **0.364** test WER |
| **Best epoch chosen by validation WER** | **no** (no WER metric in training; loss only unless set elsewhere) | yes | val loss and val WER bottomed at different epochs in our runs |
| **Length cap + repeat blocking at decode** | **no** generation limits set | yes | gave 0.409 → 0.388 test WER (cut looping insertions) |
| Cleaned WER (case/punctuation) | "light normaliser" | yes, matches our draft references | score comparability |
| Resume identity, split fingerprints, leakage checks | no | yes | trust in numbers |
| Runs on Modal | no (we would have to wrap it) | yes | — |
| Audio > 30 s | truncated with warning | same Whisper limit | none |

**Conclusion:** running whisper-small through Soup would give a **full fine-tune of the same model with fewer of our
fixes**. The likely result is a test WER near our older runs (roughly 0.39–0.41), not better than 0.364.
We have not run this, so it is an estimate.

---

## 7. Does LoRA (Soup's specialty) beat full fine-tuning?

What LoRA does: instead of changing all 244M weights, it freezes them and learns two small matrices per chosen layer
(rank r, e.g. 16). That is like **adding sticky notes to a textbook instead of rewriting it**: cheaper and easy to
undo, but there is less room to change the book.

| | Full fine-tune | LoRA |
|---|---|---|
| Weights trained | 100% | ~0.5–2% |
| GPU memory | high | low |
| Accuracy | best when data is big enough and the change is large | usually close; can lag when the model must learn a lot of new output behaviour |
| Overfitting risk | higher | lower (fewer free weights) |

Soup's own numbers (text LLMs, Alpaca data, 200 steps, H100, held-out loss, lower is better):

| Model | Full fine-tune | LISA | LoRA r=16 |
|---|---|---|---|
| Qwen2.5-3B | 1.2905 (57.6 GB) | 1.2463 (19.4 GB) | **1.2420** (15.9 GB) |
| Llama-3.1-8B | out of memory | 1.294 (52.1 GB) | **1.275** (34.6 GB) |

So on short text-LLM runs LoRA matched or slightly beat full fine-tuning on loss. **This does not carry over to our
case:** it measured loss, not WER; it used chat data, not speech; and it ran only 200 steps. Our task asks Whisper to
change its output writing system (Tamil script → Roman Tanglish). That is a big behaviour change, the kind where
full fine-tuning usually holds an edge. Our own decision (2026-12-07) was full fine-tune for whisper-small, and
nothing here argues against it.

---

## 8. Where Soup could genuinely help

| Idea | What it is | Why it might help | Cost / risk |
|---|---|---|---|
| **A. LLM error corrector** | Fine-tune a small text LLM (e.g. Qwen2.5-0.5B/1.5B) with Soup `task: sft` on pairs *(Whisper output → correct transcript)* | Most of our errors are substitutions (≈27 per 100 words). A language model that knows Tanglish spelling can fix some of them. This is Soup's core use case. | Needs a few thousand pairs (we can make them from train/val decoding). Our references are machine drafts, so the corrector may learn their mistakes. Adds a second model at inference. |
| **B. LoRA on a bigger Whisper** | `asr_lora: true` on whisper-medium or large-v3 | Bigger models helped every time so far (tiny 0.525 → base 0.450 → small 0.364). large-v3 (1.5B) cannot be fully fine-tuned on a T4 (~25 GB of states), but LoRA fits. | Soup marks large-v3 "parse-only (larger GPU)". It would also lack our SpecAugment and decoding fixes, so adding LoRA to **our** trainer is the cleaner way. A Modal run needs your OK. |
| **C. "Model soup" (different idea, same name)** | Average the weights of several fine-tuned checkpoints, e.g. epochs 5–8 of `small_v2_specaug` (Wortsman et al., 2022) | Often a small free gain in accuracy and robustness, with no extra training | Only works if those per-epoch checkpoints were saved. No Soup tool needed. |

---

## 9. Risks of adopting Soup

- Young, fast-moving project. Many features are BETA, and it has had a disclosed silent-gradient bug (fixed).
- Benchmarks are self-reported.
- Docs note slower runs on Windows (GPU memory spill into shared RAM). We train on Modal, so this matters only for local tests.
- No built-in Modal integration; we would build an image with `soup-cli[train,audio]` and call `soup train` inside it.
- Its ASR scoring normaliser is not ours, so its WER numbers can't be compared directly with ours.

## 10. Recommendation

1. **Keep our trainer for Whisper.** Soup would not add accuracy to whisper-small and would drop our three proven gains.
2. Cheapest next test: **checkpoint averaging (idea C)**, if the epoch checkpoints exist.
3. Bigger possible win: **LoRA on whisper-medium/large-v3 inside our trainer (idea B)**.
4. Use Soup only where it fits: a **text-side Tanglish corrector (idea A)**, once the references are cleaner.
