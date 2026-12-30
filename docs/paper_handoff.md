# Paper handoff: faithful Roman Tanglish ASR

Written 2026-12-19 for whoever writes the paper next (a person or another AI tool). It carries everything the working session knew that the repo does not already record. Read Part A first; Parts C and D are reference material.

Status words used here: **verified** = re-computed or read from files on 2026-12-19; **unverified** = reported or assumed, not checked.

## Part A. Where things stand

### A1. The paper's idea
Tamil-English speech is written by its speakers in Roman letters ("Tanglish"), with no agreed spelling. The paper (1) defines an audio-faithful Roman transcription standard, (2) proposes a faithfulness-aware evaluation that forgives spelling variants but counts formalisation, translation and hallucination, and (3) shows fine-tuned Whisper models beat existing systems on it.

### A2. Baseline comparison on the 833 test clips (verified)
Source: Yogesh's baseline_review.html (one card per clip). Every score below was re-computed from the per-clip outputs with the repo's scorer (src/tanglish_asr/tolerant.py and evaluate.py) and matches the page's table exactly.

| Model | Output script | Reference words | WER | Tolerant WER (edit, 0.8) | CER | Sub / Del / Ins | Failed clips |
|---|---|---|---|---|---|---|---|
| Turbo + LoRA (ours) | Roman | 19,125 | 0.308 | 0.247 | 0.117 | 4,390 / 528 / 977 | 0 |
| Bodhan Flex, romanised mode | Roman | 19,125 | 0.539 | 0.397 | 0.163 | 8,355 / 1,393 / 558 | 0 |
| IndicConformer 600M | Tamil | 17,927 | 0.525 | 0.338 | 0.146 | 8,522 / 417 / 467 | 0 |

- Roman rows are scored against the machine-drafted Roman references; the Tamil row against IndicVoices' own Tamil-script transcripts. **Rows in different scripts must not be compared with each other.**
- Turbo makes about 43% fewer word errors than Bodhan (plain WER) and about 38% fewer under tolerant WER.
- Turbo is 0.308 here, not the 0.311 in docs/whisper_finetune_results.md, because the word cap (6 words per second + 10) cut its one looping clip: 977 insertions instead of 1,022. Capped clips: turbo 1, Bodhan 0, IndicConformer 0.

Tolerant WER at every setting (near-miss substitutions forgiven in brackets):

| Model | edit 0.7 | edit 0.8 (headline) | edit 0.9 | difflib 0.7 | difflib 0.8 | difflib 0.9 |
|---|---|---|---|---|---|---|
| Turbo + LoRA | 0.217 (1,743) | 0.247 (1,180) | 0.288 (394) | 0.194 (2,176) | 0.222 (1,657) | 0.264 (844) |
| Bodhan Flex | 0.352 (3,583) | 0.397 (2,710) | 0.513 (488) | 0.307 (4,432) | 0.351 (3,594) | 0.449 (1,718) |
| IndicConformer | 0.224 (5,384) | 0.338 (3,354) | 0.483 (740) | 0.170 (6,352) | 0.217 (5,520) | 0.415 (1,964) |

Calibration: turbo's difflib 0.8 count of 1,657 equals the "near-miss" figure in the results doc, so the doc's "about 0.22" estimate is this method with the lenient measure.

Contamination check, 105 test clips that IndicVoices assigns to its own validation split:

| Model | WER (105 clips) | Tolerant WER (105 clips) | WER (all 833) |
|---|---|---|---|
| Turbo + LoRA | 0.309 | 0.245 | 0.308 |
| Bodhan Flex | 0.543 | 0.407 | 0.539 |
| IndicConformer | 0.540 | 0.349 | 0.525 |

No model does better on the full set than on this subset by a meaningful margin, so there is no sign that the external models memorised the test audio. 105 clips is a small sample.

### A3. Formalisation finding (verified counts, crude method)
Words longer than 3 letters ending in -la (spoken locative, e.g. veetla) versus -il (written form, e.g. veettil):

| | ends in -la | ends in -il |
|---|---|---|
| Reference | 563 | 25 |
| Bodhan Flex | 320 | 534 |
| Turbo + LoRA | 590 | 24 |

Aligned substitutions where the reference word ends in -la, the system word ends in -il and the first three letters match: **Bodhan 124, turbo 0**. Most frequent Bodhan pairs: adhula to adhil (21), veetla to veettil (16), nerla to neril (13), idhula to idhil (12), kaalaila to kaalaiyil (11). Bodhan also deletes 2.6 times as many words as turbo (1,393 vs 528), which fits a system that tidies speech. Method is an ending match only; a person should check a sample before the paper states it as a finding.

### A4. The spelling-tolerant rule (final, in the repo)
A substituted word pair is forgiven when similarity is at or above the threshold; deletions and insertions always count. Similarity = 1 - Levenshtein / longer word length. Headline threshold 0.8. Example scores: pandrom/panrom 0.857 (forgiven); ippo/ippa 0.75, apdinaa/appadinaa 0.778, veetla/veetil 0.667, schoolla/schoolil 0.75, laam/ellaam 0.667 (all counted). The rule is conservative: it can under-count spelling variants, not over-count them. The lenient difflib measure forgives veetla/veetil (0.833), a formalisation, which is why it is reported only as a sensitivity check.

### A5. Test set facts (verified)
833 clips, 1.98 hours, 315 speakers, 19,125 Roman reference words. 105 clips come from IndicVoices' validation split; the rest from its training split.

### A6. Caveats the paper must state or fix
1. **No clip is human-approved.** Every review_status is "pending". All Roman references are machine drafts.
2. **Test drafter not recorded.** Training drafts: Gemini 4 Hydrogen (Medium) via Antigravity for 4,950 of 5,250 rows. For the test batches, the pilot and train batches 001 and 002 the drafter and reviewer are blank or "TO_BE_FILLED".
3. **Home advantage.** Turbo trained on drafts made the same way as the test references, so part of its lead may be shared spelling habits. Tolerance lowers Bodhan's WER by 0.142 and turbo's by 0.061, which fits that worry. Only human-checked references settle it.
4. **Doc/code mismatch.** docs/whisper_finetune_results.md says decoding blocks repeats; the current whisper_eval code has no repeat blocking, only a token cap of min(440, 13 tokens per second + 10). Fix the doc before quoting it.
5. **Text leakage** was checked for exact matches only; near-duplicate sentences are not ruled out.
6. **Error categories (Section 5.2)** are not built. Only spelling tolerance exists.

### A7. Still to run or decide
- Untuned large-v3-turbo on the 833 clips (not run yet; commands in docs/baseline_scoring_runsheet.md). It should be scored in both views: Roman (expected near 1.0, it writes Tamil script) and Tamil.
- **vasista22/whisper-tamil-large-v2 is dropped** by decision of 2026-12-19. Remove it from Section 6.2 and 7.4 of the draft and skip its run-sheet step.
- Final table command (score_baselines) once untuned turbo exists; small + SpecAugment can join the Roman view from its existing output file.
- Whether Tamil-script models are also scored in Roman through a converter: undecided. Current choice is no converter.
- Human-verified subset: planned about 300 clips, starting with the 105 validation clips, about 50 double-reviewed.

### A8. Where things are
- Earlier fine-tune results and settings: docs/whisper_finetune_results.md
- Annotation policy (9 rules, no worked examples): docs/roman_tanglish_annotation_policy.md
- Scoring code: src/tanglish_asr/tolerant.py, score_baselines.py, baseline_eval.py; Modal jobs in experiments/modal_baselines.py and modal_finetune.py
- Per-clip model outputs: private_outputs/ (git-ignored) and the Modal volume tanglish-asr
- Base paper used for structure: Suhasini S. and Bharathi B., J. Audio, Speech, and Music Processing 2026:37, doi 10.1186/s13636-026-00477-y (notes in Part C)

## Part B. Draft sections 3 to 7

Written before the baseline results arrived, from the project's own files. **Corrections to apply:** (1) fill Section 7.4 and the Bodhan row of Table 4 from Part A2; (2) turbo is 0.308 / 0.117 / 977 insertions / 1 capped under the common word cap; (3) Section 7.2 can now use the edit-similarity numbers in A2; (4) the draft note in 5.1 about the rule being unwritten is obsolete, see A4; (5) drop vasista22; (6) Table 2 test row is 1.98 hours, 315 speakers; the validation-split subset is exactly 105 clips. Sections 1 (introduction), 2 (related work), abstract, conclusion and declarations are not drafted.

### 3 An audio-faithful Roman Tanglish transcription standard

Tamil–English speech is usually written by its speakers in Roman letters, yet there is no agreed spelling for Tamil words in Roman script. We therefore define what a correct transcript is before measuring any system against one. Our standard has one governing principle: **write what is audible**. The transcript keeps colloquial Tamil, spoken English, repetitions and meaningful hesitations, and it must not translate, summarise, formalise Tamil grammar, or add words to make a sentence read better.

The rules below operationalise that principle. They are applied by human reviewers who listen to the whole clip.

- **Colloquial forms are kept.** A speaker who says *veetla* (at home, spoken form) is transcribed *veetla*, not the written form *veetil*. Turning one into the other is a formalisation error, not a spelling choice.
- **English stays English.** Ordinary English words keep their conventional English spelling (*doctor*, *juice*, *office*), and audible Tamil suffixes attach to them consistently (*office-ku*, *meeting-oda*).
- **Consistent spelling within a batch.** The same audible Tamil word is spelled the same way throughout a reviewed batch; vowel length is preserved where it distinguishes words (*amma* vs *aama* are different words).
- **Meaning-bearing differences are never merged.** Negated and affirmative forms, and different grammatical endings, are distinct words even when they look alike in Roman letters.
- **Numbers, names and uncertainty.** Amounts and counts use Arabic digits when clearly identified; uncertain names or words are flagged in notes, and unintelligible clips stay unreviewed rather than guessed.
- **Boundaries.** A clip whose first or last word is cut is marked *cut_start* or *cut_end*; reviewers do not reconstruct missing speech.
Table 1 shows how the standard separates harmless variation from errors that change what was said. This distinction is the basis of the evaluation in Section 5.


| Reference (audio) | System output | Category | Counted as error? |
|---|---|---|---|
| pandrom | panrom | Spelling variant | No (forgiven) |
| veetla | veetil | Formalisation | Yes |
| doctor | maruththuvar | Translation | Yes |
| (nothing) | vice vice vice … | Hallucination / loop | Yes |
| ippo | appo | Mishearing | Yes |


**Table 1.** Error categories under the transcription standard. Only spelling variants are forgiven. **[TODO: The translation, loop and mishearing rows are illustrative; replace them with real pairs from the human-labelled sample.]**

> Draft note: the written policy (docs/roman_tanglish_annotation_policy.md) has 9 rules but no worked examples. Adding 2–3 audio-backed examples per rule will make this section reviewable.


### 4 Dataset

#### 4.1 Source and selection of code-mixed speech

All Tamil–English speech comes from the Tamil portion of IndicVoices **[CITE: IndicVoices dataset paper]**, pinned to a fixed dataset revision so that the selection can be reproduced. The Tamil portion contains 428,239 utterances across three recording scenarios: read speech (47,013), extempore speech (229,474) and conversation (151,752). Most of it is monolingual Tamil, so we first located utterances that contain English.

IndicVoices transcribes English loanwords in Tamil script. We screened the published transcripts with a list of 246 English words and phrases together with their common Tamil-script spellings (for example, *social media* written as சோஷியல் மீடியா), and kept utterances containing at least one clear switch. This produced 8,484 candidate clips (20.78 h), from which 8,149 clips (20.00 h) were selected, including a 100-clip pilot. In the test pool, 1,346 of 1,687 candidates contain a phrase or several English words, and 341 a single clear switch.

#### 4.2 Roman transcripts

IndicVoices’ own transcripts are in Tamil script and are not used as training targets. Roman Tanglish transcripts were drafted directly from the audio by a multimodal language model, following the standard of Section 3. For the training batches the drafter was Gemini 4 Hydrogen (Medium), which processed each audio file directly and had no access to the published transcripts. An automatic romanisation of the published Tamil text differs widely from these audio drafts (WER 0.59, CER 0.20 between the two), which illustrates how far a script conversion is from a faithful spoken transcript.

> Draft note — provenance gaps to close before submission: (1) the drafting model for the test batches is not recorded; (2) the drafting model and reviewer for the pilot and the first two training batches are recorded as "TO_BE_FILLED". (3) No clip has yet been approved by a human reviewer; Section 5.3 describes the planned human-verified test subset.

#### 4.3 Speaker-independent splits and leakage checks

Splits are speaker-disjoint: no speaker appears in more than one of train, validation and test. Table 2 summarises them. The test set consists of the first seven drafted test batches after filtering; it is never used for training or model selection.


| Split | Clips | Hours | Speakers | Use |
|---|---|---|---|---|
| Train (IndicVoices) | 4,343 | 10.90 | 1,183 | Training (tiny, base, small) |
| Train (extended) | 6,218 | 16.42 | 1,240 | Training (large-v3-turbo) |
| Validation | 853 | 2.16 | 277 | Epoch / checkpoint selection |
| Test | 833 | **[TODO: hours]** | **[TODO: speakers]** | Final evaluation only |


**Table 2.** Data splits. The extended training set adds 735 IndicVoices clips cut mid-sentence (1.66 h) and 1,140 clips from a Tamil–English podcast (3.86 h, one shared speaker label). **[TODO: Add test hours and speaker count from test_report.json on the Modal volume.]**

We checked the test set against train and validation for shared clip IDs, audio paths, speakers, recording sessions, exact transcript text and byte-identical audio (SHA-256); none were found. Text was compared for exact matches only, so near-duplicate sentences are not ruled out. 302 clips were excluded from the extended training set, each with a recorded reason (166 marked unclear, 90 missing audio, 22 cut clips with bracketed markers, 24 podcast clips with two conflicting drafts).

Because the test pool was drawn mostly from IndicVoices’ own training split (1,516 of 1,687 candidates), external systems trained on IndicVoices may have heard these recordings. We therefore also report results on the subset of test clips that IndicVoices assigns to its validation split (**[TODO: exact count; about 100 of 833]**).


### 5 Faithfulness-aware evaluation

Word error rate (WER) counts every differing word as an error. For Roman Tanglish this is misleading in two opposite ways: it punishes harmless spelling variation (*panrom* for *pandrom*), and it gives no special weight to the errors that change what the speaker said, such as formalising *veetla* to *veetil* or translating an English word into Tamil. We propose an evaluation that keeps these apart.

#### 5.1 Spelling-tolerant WER

Reference and hypothesis are lower-cased and stripped of punctuation, then aligned word by word with the same Levenshtein alignment used for WER. Each substituted pair (*r*, *h*) receives a character similarity s(r, h) = 1 − lev(r, h) / max(|r|, |h|). A substitution with s(r, h) ≥ τ is treated as a spelling variant and not counted; deletions and insertions are always counted. Spelling-tolerant WER is (S − Sₛₚ + D + I) / N, where Sₛₚ is the number of forgiven substitutions. We report τ = 0.8 as the headline value and τ ∈ {0.7, 0.9} to show sensitivity.

The choice of similarity matters. Under Python’s difflib ratio, *veetla*/*veetil* scores 0.83 and would be forgiven, although it is exactly the formalisation the standard prohibits; under the edit-distance similarity it scores 0.67 and is counted. We therefore use edit-distance similarity as the headline measure.

> Draft note: the final forgive-or-not rule (tolerant.py, is_spelling_variant) is still to be written. Known weakness: edit similarity at 0.8 also rejects some genuine variants (ippo/ippa 0.75, apdinaa/appadinaa 0.78).

#### 5.2 Error categories

Beyond spelling, each remaining substitution, deletion and insertion is assigned to one of the categories of Table 1: formalisation, translation, hallucination (including repetition loops) or mishearing. **[TODO: Describe the categorisation method once built: suffix lexicon for colloquial/formal pairs, script and language detection for translation, length and repetition checks for hallucination.]**

#### 5.3 Human verification

**[TODO: Planned: a human-verified subset of the test set (target about 300 clips, starting with the IndicVoices-validation clips), double-reviewed on an overlap of about 50 clips to report inter-annotator agreement; in the same pass, reviewers label about 200 disputed word pairs by category to validate Sections 5.1–5.2.]**

#### 5.4 Length cap

All systems are scored with the same length cap so that runaway outputs do not dominate the comparison: an output is cut at 6 words per second of audio plus 10 words. The fastest reference among 8,087 drafted clips runs at 5.55 words per second, so the cap never cuts real speech. Whisper models are additionally decoded with a token cap of min(440, 13 tokens/s + 10).


### 6 Experimental setup

#### 6.1 Models and fine-tuning

We fine-tune Whisper **[CITE: Whisper paper]** tiny (39M parameters), base (74M) and small (244M) with full fine-tuning, and large-v3-turbo (809M) with LoRA **[CITE: LoRA paper]**. The decoder prompt is fixed to Tamil transcription without timestamps; in full fine-tuning the convolutional front-end is frozen. Table 3 lists the settings.


|  | Tiny | Base | Small | Small + SpecAug | Turbo + LoRA |
|---|---|---|---|---|---|
| Method | Full FT | Full FT | Full FT | Full FT | LoRA r=32, α=64 |
| Training clips | 4,343 | 4,343 | 4,343 | 4,343 | 6,218 |
| Batch × accumulation | 16 × 1 | 16 × 1 | 4 × 4 | 4 × 4 | 4 × 4 |
| Learning rate | 3.75e-5 | 2.5e-5 | 1e-5 | 1e-5 | 3e-4 |
| Epochs (planned / run) | 20 / 13 | 20 / 12 | 4 / 4 | 8 / 8 | 8 / 8 |
| SpecAugment | No | No | No | Yes | Yes |
| GPU, train time | T4, 0.73 h | T4, 1.24 h | T4, 1.02 h | T4, 2.17 h | A100, 1.60 h |


**Table 3.** Training configurations. All runs use seed 42, weight decay 0.01 and 10% warm-up. LoRA is applied to the attention projections and feed-forward layers (dropout 0.05). The best epoch is chosen by validation WER.

Dropout 0.1 was found to hurt Whisper, which was pre-trained without it, so the SpecAugment run uses dropout 0. Tiny and base stopped early when validation WER stopped improving.

#### 6.2 Baselines

We compare against systems that a practitioner could use today: **[TODO: results pending]**

- **Bodhan Indic-Transcribe Flex** in its romanised mode, the only open-weight recogniser we found with a dedicated romanised output mode **[CITE: Bodhan model card]**.
- **Whisper large-v3-turbo without fine-tuning**, which isolates the effect of our fine-tuning.
- **vasista22/whisper-tamil-large-v2**, a Whisper model fine-tuned for Tamil (Tamil-script output) **[CITE: vasista22 model card]**.
- **IndicConformer 600M** (AI4Bharat), a multilingual Indian-language recogniser (Tamil-script output) **[CITE: IndicConformer]**.
Tamil-script systems are scored against IndicVoices’ own Tamil-script transcripts, which are independent of our Roman drafts. **[TODO: Decide whether they are also scored in Roman through a converter.]**


### 7 Results

> Draft note: every number in this section is measured against machine-drafted Roman references, not human-verified ones. They show the ranking of our models; absolute values will change once the human-verified subset exists. Baseline rows are pending.

#### 7.1 Effect of model size and fine-tuning

Table 4 reports test results on the 833 held-out clips (19,125 reference words). The untuned Whisper-small scores a WER of 1.007 because it writes Tamil script, so every Roman word counts as missing. Fine-tuning is therefore essential. WER falls steadily with model size, from 0.525 (tiny) to 0.450 (base) and 0.388 (small); SpecAugment brings small to 0.364, and large-v3-turbo with LoRA reaches 0.311, about 15% fewer word errors than the best small model.


| Model | WER | CER | Subs. | Del. | Ins. | Capped |
|---|---|---|---|---|---|---|
| Whisper-small, untuned | 1.007 | 0.938 | 12,588 | 6,461 | 212 | 576 |
| Tiny (full FT) | 0.525 | 0.251 | 7,557 | 743 | 1,732 | 6 |
| Base (full FT) | 0.450 | 0.199 | 6,572 | 842 | 1,184 | 2 |
| Small (full FT) | 0.388 | 0.160 | 5,576 | 612 | 1,236 | 2 |
| Small + SpecAugment | 0.364 | 0.145 | 5,258 | 551 | 1,150 | 1 |
| **Turbo + LoRA** | **0.311** | **0.119** | 4,390 | 528 | 1,022 | 2 |
| Bodhan Flex (romanised) | **[TODO: pending]** | **[TODO: pending]** |  |  |  |  |


**Table 4.** Test results (cleaned scores, length-capped decoding). Lower is better.

#### 7.2 How much of the error is spelling?

Of turbo’s 4,390 substitutions, 1,657 (38%) are near-miss spellings with character similarity of at least 0.8 (for example *ippo*/*ippa*, *apdinaa*/*appadinaa*, *pandrom*/*panrom*), 1,332 (30%) are partly similar and 1,401 (32%) are clearly different words. If the near-miss spellings were not counted, test WER would be about 0.22 rather than 0.31. **[TODO: Recompute with the spelling-tolerant WER of Section 5.1 (edit similarity); the 38% figure used a more lenient similarity measure.]**

#### 7.3 Per-clip quality

Turbo improves both ends of the distribution relative to small + SpecAugment: clips with a clip-level error rate of 0.2 or less rise from 131 to 198, and clips above 0.6 fall from 96 to 44. Clip by clip, turbo has the lower error on 502 clips, a higher one on 148, and ties on 183. One clip triggers a repetition loop (*vice* written 101 times), which alone accounts for 96 insertions and about 0.5 points of WER.

#### 7.4 Comparison with existing systems

**[TODO: Pending baseline runs: Bodhan Flex, untuned turbo, vasista22 large-v2 and IndicConformer on the same 833 clips, with plain and spelling-tolerant WER, and results on the IndicVoices-validation subset.]**


## Part C. Notes on the base paper (structure, style, content)

Written by a reading agent from the PDF; not re-checked line by line.

### BASE PAPER (Parameter.pdf) - Parts 1-3

Paper: Suhasini S. and Bharathi B., "Parameter-efficient ASR for Tamil-English code-mixed speech using LoRA and QLoRA techniques", J. Audio, Speech, and Music Processing (2026) 2026:37, doi 10.1186/s13636-026-00477-y. Article type label on p1: "EMPIRICAL RESEARCH", Open Access, CC BY-NC-ND 4.0. Received 29 Oct 2025, Accepted 25 Aug 2026. 18 pages. Text read via pypdf; figures 3, 7, 8, 9 viewed as rendered page images.

#### 1. STRUCTURE

##### 1.1 Headings in order (page ranges = where the text sits; approx length)
- Title, authors (2, two affiliations), Abstract, Keywords: p1
- 1 Introduction: p1-2 (about 1.3 pages; ends with a 4-bullet contributions list, labelled "threefold" but listing four bullets, then a roadmap paragraph "Sect. 2 ... Sect. 7")
- 2 Related works: p2-4 (about 1.7 pages; no subsections; 3-4 long paragraphs)
- 3 Proposed work: p4-7 (about 2.5 pages incl. Fig 1, Fig 2, Algorithm 1 box; no subsections)
- 4 Experimental setup: p8-10 (about 2.2 pages incl. Tables 1-3, Fig 3)
  - 4.1 Speech corpus
    - 4.1.1 Custom Tamil conversational speech corpus
    - 4.1.2 MCV 6, MUCS, and OpenSLR Tamil datasets
  - 4.2 Training configuration and hyperparameters
  - 4.3 Decoding configuration
  - 4.4 Transcription and normalization protocol
    - 4.4.1 Transcription format
    - 4.4.2 Named entities and acronyms
    - 4.4.3 Numerals and punctuation
    - 4.4.4 Text normalization for evaluation
- 5 Performance analysis: p10-16 (about 5.5 pages; opening text un-numbered, then subsections)
  - 5.1 Statistical evaluation (p13)
  - 5.2 Token-level error rates at code-switch boundaries (p14-15)
  - 5.3 Qualitative error analysis (p15)
  - 5.4 Error patterns and insights (p16)
- 6 Ablation study: p16-17 (about 1.3 pages; no subsections)
- 7 Conclusions: p17 (one paragraph, about 190 words)
- Unnumbered back matter: Acknowledgements, Authors' contributions, Funding, Data availability, Declarations (Competing interests), Publisher's Note, References (p17-18)
- There is NO separate "Limitations" or "Future work" section and no "Background/Methods" split. The intro roadmap says Sect. 5 shows results "together with the limitations identified" but no explicit limitations paragraph exists (see 3.7).

##### 1.2 Abstract
- Plain single paragraph, NO Background/Methods/Results/Conclusions labels. About 190 words.
- Order: problem (CS-ASR hard, esp. Tamil-English) -> aim (build corpus + PEFT ASR) -> method (Whisper + LoRA/QLoRA) -> baseline number (zero-shot WER 32.4%, CER 22.1%) -> headline (Whisper-Medium + LoRA r=16, targets q_proj,k_proj,v_proj,out_proj, speaker-disjoint test: WER 25.9%, CER 18.4%) -> QLoRA (WER 26.2%, CER 18.6%) -> memory (peak VRAM 14.9 to 9.6 GB).
- Keywords (5, one line): Automatic speech recognition (ASR), Whisper model, LoRA, QLoRA, Fine-tuning (FT).

##### 1.3 Tables (17) - caption gist
1. Training hyperparameters for Full FT / LoRA / QLoRA (AdamW, LR 1e-5 vs 2e-4, eff. batch 16, epochs 20/15/15, warmup 1000/500/500, FP16 / NF4, early stopping on WER)
2. Compute environment (RTX 3090 24 GB, CUDA 11.8, PyTorch 2.x, HF Transformers, Ubuntu)
3. Whisper decoding config (beam 5, temp 0.0, logprob thr -1.0, no-speech thr 0.6, language token Automatic)
4. WER/CER/peak VRAM for fine-tuned Whisper small/medium/large (28.382/19.684/22 GB; 25.718/18.569/38 GB; 23.749/17.327/72 GB)
5. Whisper-medium LoRA, ranks 2-32: WER 35.417 -> 28.913; VRAM 7.2 -> 13.0 GB
6. Whisper-medium QLoRA, ranks 2-32: WER 36.481 -> 29.911; VRAM 5.5 -> 9.3 GB
7. Gender-wise WER (female/male/transgender) for small, medium, large, full FT
8. WER by accent / age group / code-switch frequency (zero-shot vs LoRA r16 vs QLoRA r16; N per subgroup)
9. LoRA r=16 across small/medium/large (WER 30.204/27.488/25.859; CER 20.643/19.255/18.659; VRAM 9.5/16.5/26)
10. QLoRA r=16 across sizes (WER 31.012/28.372/26.619; CER 21.193/19.877/19.059; VRAM 7.2/10.4/16)
11. Train vs validation WER: full FT 8.5/14.2 (gap High), LoRA 10.1/11.3, QLoRA 10.4/11.6
12. Paired bootstrap significance (1,000 utterance-level resamples, 95% CI, p-values)
13. Token-level error rates at switch vs non-switch points (Subst/Del/Ins/TER)
14. Ablation: progressive training data (32.4/22.1 -> 28.9/20.1 -> 26.4/18.8 -> 25.9/18.4)
15. Ablation: LoRA target modules (q only 27.8/19.6 ... q+k+v+out 25.9/18.4)
16. Ablation: LoRA rank 4/8/16 with trainable % (0.6/0.9/1.4) and WER/CER
17. LoRA vs QLoRA (r=16): VRAM 14.9 vs 9.6 GB; WER 25.9 vs 26.2; CER 18.4 vs 18.6

##### 1.4 Figures (9) and Algorithm
1. Architecture of proposed Whisper model of code-switching ASR system (two-stage adaptation)
2. System flow of parameter-efficient fine-tuning with LoRA and QLoRA
3. Reference sentence for Tamil-English code-switched speech. Content seen in page image: "நான் office-க்கு late ஆயிட்டேன்" (Tamil script with Latin English words, Tamil suffix attached with hyphen)
4. Gender-based performance analysis (WER) across Whisper models
5. LoRA WER and CER across Whisper model sizes
6. QLoRA WER and CER across Whisper model sizes
7. Qualitative error analysis: table of 4 error categories with counts (Language Boundary 45, Named Entity 35, Morphological 38, Acoustic 25) and Tamil+English reference vs hypothesis examples
8. Qualitative comparison of baseline and proposed outputs on noisy utterances (3 examples; see 3.6)
9. Error predictions from ASR test data (reference vs predicted Tamil-script sentences, errors in red)
- Algorithm 1 "Whisper Adaptation for Tamil-English Code-Mixed ASR" (p7, box; body is an image, text not extractable).

##### 1.5 Declarations at the end (exact headings, p17-18)
- Acknowledgements: thanks Sri Sivasubramaniya Nadar College of Engineering for computational resources.
- Authors' contributions: authors designed setup, fine-tuned Whisper, used LoRA/QLoRA, evaluated with CER/WER collaboratively; all wrote/reviewed.
- Funding: "This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors."
- Data availability: OpenSLR Tamil, MCV v6 Tamil, MUCS 2021 public; custom corpus NOT released (privacy), controlled access via (i) institutional affiliation, (ii) research description, (iii) no speaker re-identification, (iv) Data Usage Agreement. Also states consent from participants, bystander speech/PII excluded, audio anonymized, demographics self-reported and used only for subgroup/fairness analysis. (Ethics/consent statements are folded into Data availability.)
- Declarations > Competing interests: "The authors declare that no competing interests."
- NOT present as headings: Ethics approval and consent to participate, Consent for publication, Abbreviations, Supplementary information, Code availability. Not stated: any ethics committee approval number.
- Publisher's Note (Springer Nature boilerplate).

#### 2. STYLE

- Person/voice: mixed. "We" is used ("we started collecting", "we employ the Whisper ASR model", "we performed paired bootstrap resampling") alongside impersonal "this work/this study/the proposed approach" and passive ("The data was split", "were collected"). Tone: formal, promotional ("robust", "significantly", "thorough assessment").
- Tense: present for claims, descriptions of the method and results ("Table 5 shows", "the system records"); past for procedures and data collection ("were collected", "was employed", "were validated").
- Results reporting: percent WER/CER, written "WER of 25.9% and CER of 18.4%" in prose; tables use "(in %)" columns with 3 decimals (28.382) in Tables 4-10 but 1 decimal in Tables 8, 11-17. Also reports memory in GB, p-values, 95% CI. Mixed decimal precision is a visible inconsistency; we should pick one.
- Citation style: numbered, square brackets, in order of first appearance [1], [2]; reference list numbered; usually trailing the sentence; sometimes odd constructions like "Aditya et al. [20] have suggested" and "The investigated ways ... [7]". Multiple citations written "[28, 29]". Reference format is IEEE-like, inconsistent (some "Proc. ...", some with year at end).
- Paragraph length: Intro/related-work paragraphs are long, 100-200 words (8-15 lines in two-column layout); results paragraphs 150-250 words, often restating table numbers in prose; section 5 has a long run of unbroken paragraphs. Related work is organized as a chain of "X investigated ... [n]. Whisper, on the other hand, ..." sentences tying each prior study to Whisper.
- Section-opening habit: each results paragraph states the table number first, then the trend, then a one-clause interpretation ("a rank of 16 offers a fair compromise").
- Example sentences (copyright rule allows one quote only): "The zero-shot Whisper model is used as the initial starting point." (p4). Second example, paraphrased: a one-line imperative-style protocol sentence stating that numerals are normalized to Arabic digits (p10, 4.4.3).

#### 3. CONTENT

##### 3.1 Datasets (p8, 4.1)
- Custom Tamil-English conversational corpus: 10 h, 16 kHz wav, 1,034 labelled audio-transcript pairs (519 male, 393 female, 122 transgender utterances), recorded in public places (market, bank, shop, transport, hospital) with role-play style prompts (open bank account, ask way in hospital, bus route, vegetable prices). Not public.
- Common Voice (MCV v6) Tamil: "25 h" (p8, gender split 72% male / 17% female / 1% other); OpenSLR65 Tamil (SLR65) crowdsourced multi-speaker.
- Monolingual Tamil adaptation set: OpenSLR + MCV v6 combined = 4,300 utterances, "43 h"; split train 3,440 (34.4 h) / val 430 (4.3 h) / test 430 (4.3 h).
- MUCS 2021 Tamil-English: described as "25 h" "2500 utterances", spontaneous conversational Tamil-English (p8).
- Code-switched adaptation set: custom 1,034 (10 h) + MUCS 2,500 (25 h) = 3,534 utterances (35 h); train 2,827 (28 h) / val 353 (3.5 h) / test 354 (3.5 h). Stated 80/10/10 and speaker-disjoint.
- Staged training (p4): zero-shot Whisper -> fine-tune on Tamil mono (MCV6 + OpenSLR) -> fine-tune on code-switched mix (custom + MUCS).
- Script of transcripts (p9, 4.4.1): "Tamil speech segments are transcribed in Tamil script, while embedded English words are written in standard English orthography." So mixed: Tamil script + Latin English. Named entities/acronyms (Google, Chennai, SBI, ATM, SMS, OTP) kept in English uppercase (4.4.2). Fig 3 confirms. Romanized Tamil is NOT a target format.
- Arithmetic note: 10 h / 1,034 utterances is about 35 s per utterance, and MUCS 25 h / 2,500 is 36 s, yet max audio length is 30 s (Table 1). Not explained in the paper; treat the hour figures with caution.

##### 3.2 Models (p2, p4, Tables 4, 9, 10)
- Whisper small (244 M), medium (769 M), large (1550 M). Intro (p2) says the corpus is used to fine-tune "Whisper small", but headline results use Whisper-Medium (abstract, Tables 5-6, 14-17). Inconsistent.
- Pipeline: encoder-decoder transformer, log-mel input; special tokens SOT/task/language (p4, Fig 2).

##### 3.3 LoRA/QLoRA settings (p9, p10, Tables 1, 5, 6, 15, 16)
- LoRA ranks r in {2,4,8,16,32}, alpha = 2r, dropout 0.05, AdamW, LR 2e-4, eff. batch 16, 15 epochs, 500 warmup steps, weight decay 0.01, linear decay, FP16; QLoRA 4-bit NF4 base + FP16 adapters; target modules q_proj, k_proj, v_proj, out_proj (Table 15 ablates q only up to all four). Full FT: LR 1e-5, 20 epochs, 1000 warmup, grad. accumulation 2.
- Trainable params for LoRA r=16: 1.4% (Table 16); text says typically 0.5-5%.
- Hardware: single RTX 3090 24 GB. The "72 GB for Whisper-Large full FT" is an estimate, not run (p9).
- Decoding: beam 5, temp 0.0 (Table 3), identical across all models.
- No data augmentation / SpecAugment is described anywhere in the base paper.

##### 3.4 Metrics (p10, 5, 5.1, 5.2)
- WER, CER (standard), plus Total Token Error Rate (TER) at switch vs non-switch points (5.2), peak VRAM, paired bootstrap (1,000 samples, utterance level, 95% CI). Subgroup WER by gender, accent (urban/rural Tamil English), age, CS frequency (% English tokens).
- Normalization before scoring (4.4.4): remove punctuation, case-normalize English, standardize numerals, whitespace, remove non-speech tokens. NO transliteration/romanization equivalence, no spelling-variant mapping, no Tamil Unicode normalization mentioned, no Tanglish-aware scoring.
- Switch detection (5.2, p14): rule-based LID using Tamil Unicode block vs Latin script, plus a bilingual lexicon (18,450 Tamil entries, 52,300 English words) for "frequently transliterated Tamil tokens"; 12,500 tokens manually validated by two annotators, LID accuracy 98.2%.

##### 3.5 Headline numbers and conditions
- Abstract/Table 14/15/16/17 (Whisper-medium, LoRA r=16, all four projection modules, speaker-disjoint 354-utterance test): WER 25.9%, CER 18.4%. QLoRA r=16: WER 26.2%, CER 18.6%. Zero-shot baseline WER 32.4%, CER 22.1%.
- Peak VRAM: LoRA 14.9 GB, QLoRA 9.6 GB (Table 17; about 36% lower, p17). The abstract's phrase "from 14.9 to 9.6 GB" is LoRA vs QLoRA but reads like full-FT vs QLoRA ("compared with full fine-tuning").
- Data ablation (Table 14): +OpenSLR/MCV 28.9/20.1; +MUCS 26.4/18.8; +custom 25.9/18.4.
- Model size (Tables 9, 10): LoRA large 25.859 WER; QLoRA large 26.619.
- Token-level (Table 13): zero-shot switch-point TER 40.4 vs non-switch 22.1; LoRA 29.6 vs 17.9; QLoRA 31.0 vs 18.8.
- Significance (Table 12): baseline->LoRA mean WER delta -2.9 [-3.8,-2.0], p<0.01; full FT vs LoRA 0.3 (p=0.18); LoRA vs QLoRA 0.2 (p=0.31).
- Internal inconsistencies to avoid copying: (a) LoRA r=16 medium WER is 29.551 in Table 5, 27.488 in Table 9, and 25.9 in Tables 14-17/abstract; (b) Table 4 "fine-tuned" small/medium/large has no stated method (probably full FT) and medium 25.718 differs from LoRA 25.9; (c) Table 12 deltas (about 3 points) do not match the 32.4 -> 25.9 (6.5 points) in Table 14; (d) conclusion says full FT achieved lowest WER but no full-FT medium number is given beyond Tables 4/7; (e) p7 says "LoRA-8 ... Whisper-small ... 9.5 GB" but Table 5 gives 9.5 GB for medium r=8.

##### 3.6 Qualitative results and Roman-script handling (p14-16, Figs 7-9)
- p15: baseline "normalizes mixed utterances into a single dominant language (typically English)"; proposed model "retains Tamil tokens even in the presence of disfluencies (e.g., uh, na) and colloquial transliterations (e.g., morning la)".
- Fig 8 (viewed): ground truth "I am going to [Tamil script palli] uh morning la"; baseline output "I am going to palli in the morning" (Tamil word romanized, bold = shown as baseline failure); proposed keeps Tamil script. Same for puttakam, nalai. So the base paper counts Roman output of a Tamil word as an error and Tamil script as correct.
- Fig 7 (viewed): reference "naan office-க்கு late ஆயிட்டேன்" (a Roman "naan" inside a reference, contradicting 4.4.1) and hypothesis "call panittu வரேன்" with the Roman word marked as error.
- p14: romanized Tamil words (saptiya, vandhuten, enga) and English stems with Tamil suffixes (bus-la, bank-ku, office-ukku, meeting-oda) are called "ambiguous cases" resolved by lexical lookup, suffix rules and manual checks.
- p16 (5.4): "spelling variances, especially for transliterated words, where users frequently write the same word in different ways, confusing models that are trained on normal spellings" is listed as one of several error causes; not measured or addressed.
- p2: "the existing ASR Tamil will transcribe the Tamil and English mixed utterance in single language, i.e., Tamil sentence" (paraphrase) - motivates their English-words-in-Latin output, still Tamil-script for Tamil.

##### 3.7 Limitations and future work (as stated)
- Limitations: not in a dedicated section. Closest: 5.4 (error patterns: single-word English like ATM, language ambiguity, short context, imbalanced data, morphology, domain terms); transgender speakers show higher WER than male (p12) and call for "more inclusive and balanced training datasets"; full-FT large not run for memory reasons (p9); custom corpus not released.
- Future work (Conclusions, p17): "future work on larger datasets, improved linguistic modeling, and inference-time optimization". Related-work text (p3) also floats external LM fusion/rescoring, language-aware adapters, conditional decoding, vocabulary trimming as possible directions.

##### 3.8 Does it address Roman script / spelling variation / normalization?
- Roman-script output: No. Output target is Tamil script + English Latin words (4.4.1, Fig 3). Roman Tamil appears only as an error in figures and as LID ambiguity.
- Spelling variation: mentioned once as a cause of errors (p16) and via transliterated tokens in LID (p14); no metric or mitigation.
- Normalization: yes but only formatting-level (4.4.4); no script/transliteration or spelling-variant normalization.
- Faithfulness-aware metric: none; WER/CER/TER only.


### Parts 4 and 6: the other two papers, and what our follow-up must distinguish itself from

Page numbers: base paper = Parameter.pdf; SG = 2506.14177v1.pdf (5 pages); GEN = Generative_AI-powered... (16 pages).

#### 4A. Nguyen and Tran (A*STAR I2R), "Can we train ASR systems on Code-switch without real code-switch data? Case study for Singapore's languages", arXiv 2506.14177v1 [cs.CL], 17 Jun 2025 (Interspeech-style 4-page format, p1-4 + references p4-5)

- What it does: builds synthetic code-switched (CS) training speech by a "phrase-mixed" method: translate monolingual sentences (Google Translate for BM-EN and TA-EN), align with FastAlign, replace 10-30% of tokens per sentence (consecutive-word constraint), then splice audio using HMM-DNN forced alignment with NeMo amplitude normalization (p2, Fig 1; builds on Speech Collage). Fine-tunes Whisper-Large-v3-Turbo, MMS-1B-All, SeamlessM4T-v2-Large on MONO (monolingual) vs MONO+CS data.
- Data: MONO = 3,775 h over EN/ZH/BM/TA (Tamil 775 h: IISc-MILE 77 h, Common Voice 19 82 h, Shrutilipi 410 h, internal 206 h; Table 2, p3). Synthetic CS = 1,000 h per pair (BM-EN, ZH-BM, TA-EN) = 3,000 h. TA-EN test set = "Sentence-Mixed" 13.73 h built by inter-sentential splicing of MUCS (TA) and IMDA3 (EN) with NeMo scripts, CMI 19.93, I-Index 6.50 (Table 3, p3). The authors say Singaporean-spoken transcribed TA-EN data was unavailable, so the TA-EN test is synthetic and inter-sentential, "may be less challenging" (p4). BM-EN and ZH-BM tests are real (ChatGPT-generated text read by Singaporeans).
- Metric: WER for all pairs except ZH and ZH-BM (CER and Mixed Error Rate); CS characterised with CMI, I-Index, M-Index (Table 3, p3). Audio over 30 s split with pyannote VAD. No transliteration-aware scoring.
- Key results (Table 1, p3; WER %): Whisper-Turbo-V3 baseline TA-EN 114.6 (over 100% from insertion errors) -> MONO FT 188.9 -> MONO+CS FT 51.37 (relative improvement "123"). MMS-1B-All with BPE full fine-tune: TA-EN 35.40 (best TA-EN number in the table). SeamlessM4T-v2: TA-EN 63.42 -> 38.58 (64.4%). Tamil monolingual: Whisper-Turbo 58.31 baseline -> 23.40 with CS FT. BM-EN has the largest gain (about 83% rel., Whisper) and TA-EN second. Abstract/intro say fine-tuned SeamlessM4T-v2-Large "outperforms competitors" overall, but on TA-EN the MMS BPE row is lower (35.40 vs 38.58), so cite with care.
- Training setup: 3 epochs, LR 1e-5, 20% warmup, cosine decay, AdamW, 20% speed perturbation, MUSAN noise 10-30 dB; SpecAugment applied except for SeamlessM4T "due to minimal gains" (p3). SpecAugment is named but has no reference entry.
- Relevance to us: (1) a second, independent Tamil-English benchmark showing off-the-shelf Whisper behaves badly on TA-EN (WER above 100%), useful to motivate evaluation beyond WER. (2) Tamil text in their pipeline is Tamil script (Fig 1 shows "வணக்கம்"); script of the scored references is not explicitly stated; no Roman-script output, no spelling-variant handling, no metric critique. (3) Synthetic CS data as an augmentation lever for a possible future Roman Tanglish training set. (4) CMI/I-Index/M-Index are usable to describe our own corpus.

#### 4B. Dash, Babu, Singaravel, Balasubramanian (Sri Manakula Vinayagar Engineering College), "Generative AI-powered multilingual ASR for seamless language-mixing transcriptions", J. Electrical Systems and Information Technology (2025) 12:42, doi 10.1186/s43067-025-00204-1 (16 pages)

- What it does: proposes a "bilingual ASR" pipeline of speech-to-text (MFCC features, unspecified transformer ASR) -> LSTM context module -> GPT-style generator that returns a Tanglish text response; frames the task as "translating Tanglish to Tamil or English" (abstract p1, Proposed system p5, Modules 1-3 p8-9). Includes a user-interface demo (account creation, login; Figs 7-8). Architecture is described generically; no named pretrained ASR model, no Whisper, no training hyperparameters.
- Data: "only 50 CS data questions pertaining to agriculture and their accompanying responses" (p9), participants read about five questions each; also CS text gathered from websites; 90/10 train/test split (p10). Not released ("Availability of data and materials: Not applicable", p15).
- Metric: WER is defined (Eq. 1, p10) but no WER value is reported. Reported numbers are "accuracy" 84.37% (short sentences) and 73.98% (long sentences) (abstract p1; Table 2 p11: accuracy 84.37, precision 84.28, recall 83.12, F1 82.23). The confusion matrix (Fig 5, p11) is worked from a single example sentence. Table 3 (p12) compares with other system types using unreferenced accuracy ranges (70-80%, 65-75%, etc.).
- Relationship to Roman Tanglish: it is the only one of the three PDFs whose examples are in Roman Tanglish (Table 1, p10: "Indoor plants ah epdi maintain pannanum?" and Roman Tanglish responses; the paper says users speak Tanglish and "receive the Tanglish text back", p5). But this is question-answer text generation, not audio-faithful transcription: reference and output are Roman only as text, no audio-aligned reference with spelling normalization, no spelling-variant metric. Roman Tanglish spellings are stated but variation is not analysed.
- Reliability caution: the abstract promises LSTM + GPT but results do not isolate either; WER never reported; reference list has 24 entries with duplicates ([15] and [16] are identical) and several unrelated entries ([22]-[24] on appliance anomaly detection, mental disorders, COVID tweet sentiment); most entries lack DOIs and page numbers. If cited, use it only as "a prior small-scale Tanglish (Roman) system" and do not borrow its numbers as comparable WER.
- Related-work content that may be reused (as a pointer, not a source of facts): defines code switching vs code mixing citing Abushariah et al. (p2); lists Yu et al. (TTS-based CS text injection) and Du et al. (data augmentation) (p3).

#### 6. WHAT OUR FOLLOW-UP MUST DISTINGUISH ITSELF FROM, AND WHERE THE BASE PAPER CONTRADICTS OR SUPPORTS OUR FRAMING

Supports our framing:
1. Base paper targets Tamil script for Tamil and Latin script only for English words (4.4.1 p9, Fig 3), and describes existing Tamil ASR as outputting an all-Tamil sentence (p2). Its Fig 8 and Fig 7 treat Roman Tamil output ("palli", "puttakam", "nalai", "panittu") as errors. So the claim "existing Tamil-English ASR work outputs Tamil script, and Roman rendering counts as an error" is directly supported (cite p2, p9, p15, Figs 3, 7, 8).
2. Its normalization (4.4.4) is formatting-level only; no transliteration or spelling-variant equivalence. WER/CER/TER with a Roman-script reference would punish every legitimate spelling variant (e.g., vandhuten vs vanthuten), which is the gap a faithfulness-aware metric fills.
3. Its own LID step relies on Tamil Unicode block vs Latin script (p14) plus a patch lexicon for "transliterated Tamil tokens"; a pure script-based CS analysis breaks for Roman Tanglish, supporting the need for a different switch/faithfulness analysis.

Contradicts or complicates our framing (must be stated carefully, not hidden):
4. It does mention romanized Tamil: p14 ambiguous tokens (saptiya, vandhuten, enga; bus-la, bank-ku, office-ukku, meeting-oda), p15 "colloquial transliterations (e.g., morning la)", p16 "spelling variances, especially for transliterated words". So do NOT write "the base paper ignores Roman Tamil or spelling variation". Write instead that it mentions them as error causes or LID ambiguities but neither targets Roman output nor quantifies or normalizes spelling variation.
5. Fig 7 contains a reference with a Roman word ("naan office-க்கு late ஆயிட்டேன்"), while 4.4.1 says Tamil is in Tamil script. The base paper is itself inconsistent about script; avoid claiming its references are uniformly Tamil script without the caveat "per 4.4.1 and Fig 3".
6. Dash et al. (GEN) show Roman Tanglish input/output (Table 1 p10), so the sentence "no existing Tamil-English work uses Roman Tanglish" is false as stated. Safe wording: prior Roman-Tanglish work (Dash et al.) is a small text/chatbot-style system on 50 agricultural questions without audio-faithful ASR evaluation or an ASR metric; no prior work among the three evaluates faithful colloquial Roman Tanglish ASR with standard ASR models. Whether "no tested model produces faithful colloquial Roman Tanglish" holds is our own empirical finding; nothing in the three PDFs tests that, so it must be argued from our experiments, not from these citations.
7. The base paper claims novelty as "one of the first to comprehensively examine parameter-efficient adaptation strategies for Indian code-switched speech, with an emphasis on Tamil-English" (p2, 2nd contribution bullet). We should position as complementary: they study efficiency (LoRA/QLoRA), we study output script faithfulness and evaluation.
8. Their headline comparison set-up (staged Tamil-then-CS fine-tuning, Whisper small/medium/large, LoRA r in {2..32}) overlaps with typical baselines; if we reuse LoRA/QLoRA or the MUCS 2021 corpus we must state differences: (a) target script, (b) reference transcription convention, (c) metric, (d) evaluation of zero-shot models against Roman references.
9. Their numbers are not safely comparable to ours (different test sets: 354-utterance mixed custom+MUCS set; private custom corpus; Tamil-script references) and are internally inconsistent (medium LoRA r=16 WER is 29.551, 27.488 and 25.9 in different tables; Table 12 deltas do not match Table 14). Cite headline numbers (32.4 -> 25.9 WER; QLoRA 26.2; 14.9 vs 9.6 GB) only with the stated conditions, and avoid reusing the secondary numbers.
10. SG (Nguyen and Tran) shows zero-shot Whisper-Turbo-V3 TA-EN WER 114.6% (insertion-dominated) on a synthetic inter-sentential test; helpful, but their references are Tamil-script/standard orthography and their TA-EN test is synthetic, so it neither supports nor contradicts the Roman-script claim.
11. Items the PDFs do not contain (so no support is available from them): any WER critique, alternative metric for code-switched ASR (aside from MER/CMI in SG), transliteration or romanization-aware scoring, IndicVoices/Vistaar/IndicWhisper citations, SpecAugment citation. These must come from outside literature (see base_citations.md note).


## Part D. Candidate citations

Copied from three reference lists as printed. **Every entry is unverified**: check each against the real publication before citing. Entries marked VERIFY looked wrong as printed.

### Part 5: Citations from the three reference lists (35 entries)

Key: source tag = [P n] base paper Parameter.pdf ref n; [S n] 2506.14177v1.pdf ref n; [G n] Generative_AI... ref n. Topic letters: (a) Whisper / large-scale ASR; (b) code-switching ASR; (c) Indic / Tamil datasets and models; (d) LoRA / QLoRA / PEFT; (e) transliteration, normalization, WER critiques; (f) SpecAugment / data augmentation.

Copying note: entries are as printed. The only edits are PDF-extraction artifacts (stray spaces such as "P ." for "P.", "arXiv: 2107. 01573" spacing kept as printed where it is the paper's own spacing, line-break hyphens joined). Several of the base paper's entries are incomplete or probably inaccurate as printed (flagged "VERIFY"); check each against the real publication before it goes into our reference list.

Gaps (nothing in any of the three reference lists): (e) there is NO entry on transliteration, romanization, text normalization for ASR scoring, WER critiques, or alternative metrics; (c) there is NO entry for IndicVoices, Vistaar/IndicWhisper, AI4Bharat models (only Shrutilipi, an AI4Bharat dataset, via S[2]); (f) there is NO SpecAugment entry (SG p3 uses SpecAugment without a reference). These must be sourced elsewhere.

#### (a) Whisper and large-scale ASR
1. [P 16] A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, I. Sutskever, "Robust speech recognition via large-scale weak supervision," in Proceedings of the 40th International Conference on Machine Learning (ICML), 202, 28492-28518, PMLR, (2023). (Same work as [S 21] "A. Radford, J. W. Kim, T. Xu et al., 'Robust speech recognition via large-scale weak supervision,' 2022.")
2. [P 4] A. Ali et al., Exploration of Whisper fine-tuning strategies for low-resource ASR. EURASIP Journal on Audio, Speech, and Music Processing, Springer Nature (2024). VERIFY: printed with "et al." only and no volume/pages/DOI; confirm author list and title in the journal.
3. [P 22] J. Zhao, S. Hao, C. Chenrui, T. Wang, L. Hexin, N. Zhao-heng, Y. Lingxuan, Wang L. "Adapting whisper for code-switching through encoding refining and language-aware decoding." In ICASSP 2025-2025 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP) 1-5. IEEE (2025). VERIFY: author names look garbled.
4. [S 12] Y. Yang, Y. Peng, H. Huang et al., "Adapting openai's whisper for speech recognition on code-switch mandarin-english seame and asru2019 datasets," in 2024 Asia Pacific Signal and Information Processing Association Annual Summit and Conference (APSIPA ASC), 2024, accessed: 2024-12-24.
5. [S 22] V. Pratap, A. Tjandra, B. Shi et al., "Scaling speech technology to 1,000+ languages," 2023. (MMS)
6. [S 23] S. Communication, L. Barrault, Y.-A. Chung et al., "Seamless: Multilingual expressive and streaming speech translation," 2023. (SeamlessM4T; "S. Communication" is how SG printed the "Seamless Communication" team name.)
7. [S 24] J. Shi, S.-H. Wang, W. Chen et al., "Ml-superb 2.0: Benchmarking multilingual speech models across modeling constraints, languages, and datasets," in Interspeech 2024, 2024, pp. 1230-1234.

#### (b) Code-switching / code-mixed ASR
8. [P 1] M. B. Mustafa, M. A Yusoof, H. K. Khalaf, A. A. R. M. Abushariah, M. L. M Kiah, H. N. Ting, S. Muthaiyah. Code-switching in automatic speech recognition: the issues and future directions. Applied Sciences, 12(19), 9541, MDPI, (2022).
9. [P 6] A. Diwan, R. Vaideeswaran, S. Shah, A. Singh, S. Raghavan, S. Khare, V. Unni et al., "Multilingual and code-switching ASR challenges for low resource Indian languages," arXiv preprint arXiv: 2104.00235, (2021). (MUCS 2021; same work as entry 10 and [S 32].)
10. [P 33] A. Diwan, R. Vaideeswaran, S. Shah, A. Singh, S. Raghavan, S. Khare, V. Unni, S. Vyas, A. Rajpuria, C. Yarra, A. Mittal, P. K. Ghosh, P. Jyothi, K. Bali, V. Seshadri, S. Sitaram, S. Bharadwaj, J. Nanavati, R. Nanavati, and K. Sankaranarayanan, "MUCS 2021: Multilingual and Code-Switching ASR Challenges for Low Resource Indian Languages," in Proceedings of Interspeech 2021, Brno, Czechia, 2021, pp. 2446-2450. https://doi.org/10.21437/Interspeech.2021-1339. (Cite this one, not entry 9.)
11. [P 7] N. J., M. S. Mary, V. M. Shetty, and U. Srinivasan, "Investigation of methods to improve the recognition performance of Tamil-English code-switched data in transformer framework," in ICASSP 2020-2020 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), 2020. VERIFY: author names abbreviated oddly ("N. J.").
12. [P 8] K. Dhawan, G. Sreeram, K. Priyadarshi, and R. Sinha, "Investigating target set reduction for end-to-end speech recognition of Hindi-English code-switching data," in 2020 National Conference on Communications (NCC), pp. 1-5, IEEE, 2020.
13. [P 9] G. Sreeram, R. Sinha, Exploration of end-to-end framework for code-switching speech recognition task: challenges and enhancements. IEEE Access 8, 68146-68157 (2020)
14. [P 3] H. Liu, L. P. Garcia, X. Zhang, A. W. H. Khong, S. Khudanpur, "Enhancing code-switching speech recognition with interactive language biases," in Proc. IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), 10886-10890, IEEE, (2024). (Same as [S 10], pp. 10 886-10 890.)
15. [P 19] C. Chen, Y. Hu, C.-H. H. Yang, H. Liu, S. M. Siniscalchi, and E. S. Chng, "Generative error correction for code-switching speech recognition using large language models," arXiv preprint arXiv:2310.13013 (2023).
16. [P 20] B. Aditya, M. Rohmatillah, L. H. Tai, J. T. Chien, "Attention-guided adaptation for code-switching speech recognition," in Proc. IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), 0256-10260, IEEE (2024). VERIFY: page range "0256-10260" is truncated.
17. [P 21] H. Wang, X. Wan, N. Zheng, K. Liu, H. Zhou, G. Li, L. Xie, "CAMEL: Cross-attention enhanced mixture-of-experts and language bias for code-switching speech recognition," in Proc. IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), 1-5, IEEE (2025). (SG [9] lists the arXiv version: "H. Wang, X. Wan, N. Zheng et al., 'Camel: Cross-attention enhanced mixture-of-experts and language bias for code-switching speech recognition,' 2024. [Online]. Available: https://arxiv.org/abs/2412.12760")
18. [P 23] Y. Yang, et al., "Soft prompt tuning for code-switched speech recognition," in Proceedings of Interspeech, (2025). VERIFY: no full author list or pages.
19. [S 14] A. Ali, S. Chowdhury, L. Ondel et al., "Multilingual and code-switching speech recognition," 2022 Eighth Frederick Jelinek Memorial Summer Workshop, Johns Hopkins University, Tech. Rep., August 2023. [Online]. Available: https://www.clsp.jhu.edu/wp-content/uploads/2023/08/JSALT2022_CS_Report.pdf
20. [G 3] Abushariah AAM, Ting H-N, Mustafa MBP, Khairuddin ASM, Tans T-P (2022) Bilingual automatic speech recognition a review taxonomy and open challenges (IEEE 01 November 2022) (GEN's list is incomplete: no venue name, volume, or DOI; the base paper's entry 8 is a better source for the same topic.)

#### (c) Indic ASR datasets and models
21. [P 31] R. Ardila et al., Common voice: a massively multilingual speech corpus. Proceedings of the Language Resources and Evaluation Conference (LREC), European Language Resources Association (ELRA) (2020). (SG [31] is the same work: "R. Ardila, M. Branson, K. Davis et al., 'Common voice: A massively-multilingual speech corpus,' 2020.")
22. [P 32] OpenSLR, SLR65: Tamil Speech Dataset. OpenSLR Project, https://www.openslr.org/65 (2020).
23. [S 2] K. S. Bhogale, A. Raman, T. Javed et al., "Effectiveness of mining audio and text pairs from public data for improving asr systems for low-resource languages," 2022. [Online]. Available: https://arxiv.org/abs/2208.12666 (Shrutilipi, AI4Bharat)
24. [S 30] M. A, B. Pilar, and R. A. G, "Subword dictionary learning and segmentation techniques for automatic speech recognition in tamil and kannada," 2022. (IISc-MILE Tamil; VERIFY author names, printed as initials only.)
25. [S 35] F. He, S.-H. C. Chu, O. Kjartansson et al., "Open-source Multi-speaker Speech Corpora for Building Gujarati, Kannada, Malayalam, Marathi, Tamil and Telugu Speech Synthesis Systems," in Proceedings of The 12th Language Resources and Evaluation Conference (LREC). Marseille, France: European Language Resources Association (ELRA), May 2020, pp. 6494-6503. (OpenSLR Tamil corpus paper)
26. [P 24] B. Bharathi, S. Saranya, P. Vijayalakshmi, T. Nagarajan, Multi-dialect speech corpus creation for enhancing Tamil automatic speech recognition, Circuits, Systems, and Signal Processing, 1-19, (2025). Springer.

#### (d) LoRA / QLoRA / PEFT
27. [P 25] E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, and W. Chen, "LoRA: low-rank adaptation of large language models," in Proceedings of the International Conference on Learning Representations (ICLR), (2022).
28. [P 26] T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer. QLoRA: efficient finetuning of quantized large language models. Advances in Neural Information Processing Systems (NeurIPS), Curran Associates Inc., (2023).
29. [P 27] Z. Song, H. Chen, M. Zhang. LoRA-Whisper: parameter-efficient and extensible multilingual automatic speech recognition. arXiv preprint arXiv: 2406.06619, (2024). VERIFY: confirm the author list against arXiv 2406.06619 before citing (not checked here).
30. [P 28] W. Liu, Y. Qin, Z. Peng, T. Lee, "Sparsely shared LoRA on Whisper for child speech recognition," in Proc. IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), 11751-11755, IEEE (2024).
31. [P 30] G. Kim, B. Lee, D. Kim, H. Ko, "Gated low-rank adaptation for personalized code-switching automatic speech recognition on low-spec devices," in Proc. IEEE Int. Conf. Acoust., Speech Signal Process. Workshops (ICASSPW), 760-764 (2024).
32. [P 5] R. Bagat, I. Illina, E. Vincent, "Mixture of LoRA experts for low-resourced multi-accent automatic speech recognition," arXiv preprint (2025). VERIFY: no arXiv number or venue is printed; confirm the author spelling and identifier before citing.

#### (e) Transliteration / romanization / normalization / WER critiques
None in any of the three reference lists (see Gaps above).

#### (f) SpecAugment and data augmentation
33. [P 18] C. Du, H. Li, Y. Lu, L. Wang, Y. Qian, "Data augmentation for end-to-end code-switching speech recognition," in Proc. IEEE Spoken Language Technology Workshop (SLT), 194-200, IEEE, (2021). (GEN [6] cites the same work with fewer details.)
34. [S 16] A. Hussein, D. Zeinali, O. Klejch et al., "Speech collage: Code-switched audio generation by collaging monolingual corpora," in ICASSP 2024 - 2024 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), 2024, pp. 12 006-12 010.
35. [G 5] Yu Y, Hu Y, Qian Y, Jin M, Liu L, Liu S, Shi Y, Qian Y, Lin, Zeng M (2023) Code-switching text generation and injection in Mandarin-English ASR (IEEE Xplore 05 May 2023) (incomplete as printed; venue not named)

Not included (relevant but lower priority): [P 2] Ali et al., Arabic code-switching speech recognition using monolingual data, arXiv 2107.01573 (2021); [P 11] Shan et al. ICASSP 2019 Mandarin-English CS; [P 13] Zhou et al., Multi-encoder-decoder transformer for CS, arXiv 2006.10414; [P 15] Wang et al., Token-level language diarization, Interspeech 2022; [S 4] Liu et al., ICASSP 2023 token-level language diarization; [S 33] Lyu et al., SEAME, Interspeech 2010; [S 15] Chi et al., unsupervised CS text generation, Interspeech 2023; [S 20] Dyer et al., fast_align, NAACL 2013; [S 37] Chowdhury et al., Interspeech 2020 dialectal CS effects; [G 2] Deng et al., bilingual E2E ASR with byte-level subwords (2022).
