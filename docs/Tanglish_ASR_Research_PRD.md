# Research PRD | Beyond Romanisation

**Working paper title**  
*Beyond Romanisation: Learning and Evaluating Faithful Transcription of Colloquial Tamil–English Code-Switched Speech*

**Version 1.0 · 27 December 2026 · Research plan and pilot evidence**  
**Primary system** · Approach B, direct speech to Roman Tanglish  
**Proposed duration** · 9–12 months to a submission-ready manuscript  
**Current decision** · Begin independent validation. Defer large-scale training until the pilot identifies which errors are real.

## Executive decision

Keep Approach B. Train Whisper to write spoken Tamil in Roman letters while preserving English words, Tamil endings, conversational particles and the speaker's meaning. The key experiment asks **whether the model benefits from generating Roman text directly, from the quality of its training transcripts, or from both**.

The existing model scored 30.8% word error rate against 53.9% for Bodhan Flex on 833 clips. Those references were machine-drafted. The same transcription conventions may have helped our model. We will use those recordings for development and build a new, independently transcribed test set for final claims.

The most valuable outcome is a reliable answer about how to prepare training transcripts for conversational speech. If a well-designed two-stage system performs equally well, publish that result with its uncertainty and cost. No priority claim or predetermined winner is required.

**Start here** · [Pilot evidence](#1-current-evidence) · [Scientific contribution](#2-research-questions-and-novelty) · [Experiments](#4-experiment-design) · [Implementation](#7-phase-by-phase-implementation) · [Papers](#11-citation-library)

## Implementation status

Updated 30 December 2026. The plan below is unchanged from version 1.0. Details: [Phase 0 report](phase0_report.md), [experiment tracker](../output/handover/Experiment_tracker.csv).

| Phase | Status | Actual result | Pending |
|---|---|---|---|
| 0 · Recover the pilot | Mostly done | All pilot counts reproduce. Untuned Turbo 100.5% WER. Kili + converter 41.1%, against 30.1% for Turbo v4 and 53.9% for Flex. | Owner's permission, approved protocol, refreshed literature matrix, Flex mixed-script run |
| 1 · Listening audit | Ready, not started | None. 300-clip and suffix packs are built. | Two listeners, an adjudicator, permission to share audio |
| 2 · Paired corpus and locked tests | Not started | None | Everything |
| 3 · Matched baselines | Not started | None. External baselines above are development runs. | Five arms, three seeds. Needs Phase 2 labels |
| 4 · Training objective | Not started | Loss formula only, no trainer | B0-B3 and ablations |
| 5 · Independent evaluation | Not started | None | Cross-validation, explainability, transfer, final listening |
| 6 · Publication | Not started | Pilot draft only | Everything |

**Changes to how the study should be argued**

- Flex alone is too weak a comparator. Kili + converter beats it by 12.8 points.
- The same suffix rule that flags 124 formalisations for Flex flags none for Kili + converter. Do not attribute formalisation to two-stage systems.
- All scores so far use machine-drafted references. None supports a final claim.

## 1. Current evidence

### 1.1 Completed work

“Recorded” means the project reports the result. This PRD did not rerun GPU experiments or independently listen to the audio. The current checkout contains a mixture of tracked and untracked research documents. Archive them with the exact training code before reproduction.

| Work | What exists | Evidence and qualification |
|---|---|---|
| Literature review | Reviewed the Tamil–English LoRA base paper, Dash et al., Singapore code-switching study and several ASR systems. | [Original paper inventory](../references/README.md) and [research handoff](paper_handoff.md). The curated references in §11 supersede unverified candidate citations. |
| Corpus screening | IndicVoices Tamil revision `c96f9088f138cf89d419da7e8e643e1f05c00a87`. Screened 428,239 utterances. Identified 8,484 candidates totalling 20.78 h. | Private selection summary and handoff §4.1. These are candidates. English keywords can identify borrowed words as well as genuine switches. |
| Transcription policy | Roman Tamil, normal English spelling, audible suffixes and speech repairs. Review fields and draft import exist. | [Annotation policy](roman_tanglish_annotation_policy.md), [importer](../src/tanglish_asr/indicvoices.py). A policy does not certify earlier drafts. |
| Earlier experiments | Whisper Tiny, Base and Small trained on 4,343 clips, 10.90 h. Small run 2 used SpecAugment. | [Run history](whisper_finetune_results.md). Original test WER was 52.5%, 45.0% and 36.4% respectively for Tiny, Base and Small run 2. Training data differed from Turbo. |
| Approach B pilot | Whisper large-v3-turbo, LoRA via Soup 0.78.1, 6,218 clips, 16.42 h. Validation used 853 clips, 2.16 h. | [Training report](whisper_finetune_results.md), [config builder](../src/tanglish_asr/soup_finetune.py), [decoder](../src/tanglish_asr/whisper_eval.py). Audio goes directly to Roman text. |
| Baselines | Bodhan Flex in Romanised mode and IndicConformer in Tamil script have recorded scores. | [Baseline runner](../experiments/modal_baselines.py), [comparison](paper_handoff.md). IndicConformer's Tamil-script score uses different references and cannot enter a Roman leaderboard directly. |
| Scoring | WER, character error rate (CER), word alignment, length caps and spelling similarity. | [Shared scorer](../src/tanglish_asr/score_baselines.py), [tolerance rules](../src/tanglish_asr/tolerant.py). Human validity remains open. |
| Initial error analysis | A suffix rule found 124 possible spoken-to-written substitutions for Flex and 0 for Turbo. | [Handoff §A3](paper_handoff.md). This concerns one narrow pattern. It cannot establish zero formalisation or the presence of a transliteration stage. |

**Pilot training recipe.** The completed run `turbo_soup_v1b` used 4,343 original clips, 735 additional boundary-cut IndicVoices clips and 1,140 podcast clips. LoRA rank 32, alpha 64, dropout 0.05, attention q/k/v/out and fc1/fc2 projections, effective batch 16, learning rate 0.0003, cosine schedule, 10% warm-up, SpecAugment, seed 42. Eight epochs ran on an A100 40 GB. Epoch 7 had the lowest validation WER, 27.04%. Recorded training time was 1.60 GPU-hours. Confirm the exact adapter used in each score file before replication. The podcast has one shared speaker label, so the reported training IDs cannot certify distinct human identities.

### 1.2 Matched pilot comparison

833 IndicVoices clips · 1.98 h · 315 speaker IDs · 19,125 Roman reference words. Both rows use the same scoring view. Lower error rates are better.

| System | WER | Tolerant WER at 0.8 | CER | Substitutions | Deletions | Insertions |
|---|---:|---:|---:|---:|---:|---:|
| Approach B, Turbo + LoRA | 30.8% | 24.7% | 11.7% | 4,390 | 528 | 977 |
| Bodhan Flex, Romanised | 53.9% | 39.7% | 16.3% | 8,355 | 1,393 | 558 |

Source — [matched comparison and caveats](paper_handoff.md). The WER difference is **23.1 percentage points**, about **42.9% relative** using the rounded rates. Turbo also inserted **419 more words**. Examine extra words, repetitions and hallucinations alongside the reduction in deletions.

- The original training report gave Turbo 31.1% WER and 11.9% CER. A shared post-decoding word cap of `ceil(6 × audio seconds) + 10` removed 45 insertions from one looping Turbo clip. Keep both protocols identifiable. Preserve raw output in future runs.
- On 105 clips from IndicVoices' own validation split, recorded WER was 30.9% versus 54.3%. This subset cannot rule out pretraining overlap. Most of the 833 originate from IndicVoices' training split.
- No human-approved references are documented for these 833. The exact test drafting model is unknown. Do not fill missing provenance by guessing. The older 122-clip pilot is also exposed.
- The current reference generator and our training process may share spelling preferences. A 42.9% reduction against these drafts is a pilot observation. Neither colloquial superiority nor a causal advantage of direct generation follows from this table.

### 1.3 Pending work in priority order

| Priority | Open item | Completion evidence |
|---|---|---|
| P0 | Recover run artifacts and reconcile older documents | One manifest of checkpoint IDs, data fingerprints, raw predictions, decoder settings, exclusions, caps and scorer versions. Mark unrecoverable fields explicitly. |
| P0 | Audit the existing results against speech | Two independent transcripts per pilot clip, adjudication, blinded system comparison and agreement report. |
| P0 | Repair evaluation weaknesses | Validated variant lists and tests that preserve meaning-changing errors. Account for missed errors as well as flagged errors. |
| P0 | Register study and lock new sets | Dated protocol, independent data custodian, rights register and speaker/session/source separation report. |
| P1 | Complete competing systems | Untuned Turbo, Kili, direct and converted Flex, controlled Whisper models and conversion-only controls on a common Roman view. |
| P1 | Finish matched training and evaluation | Repeated seeds, identical audio, independent references, confidence intervals and domain breakdowns. |
| P2 | Test new objectives and broader transfer | Run only after baseline parity and annotation checks. Keep negative results. |
| P2 | Prepare paper and reproducible release | Manuscript, data statement, model documentation, scripts, licensed artifacts and independent table regeneration. |

## 2. Research questions and novelty

### 2.1 Target behaviour

An illustrative speaker says **“nee enna da pantu irukka, meeting-ku vara maatiya?”** A faithful transcript preserves the spoken wording, the English switch, the Tamil suffix, the particle and the negative question. Different Roman spellings may be equally acceptable. A change from `veetla` to `veettil` can preserve the broad meaning while changing how someone spoke. Changing `venum` to `venam` can reverse the meaning. The audio and context decide each label.

| Question | Decisive comparison | What would change the conclusion? |
|---|---|---|
| RQ1 · Does direct generation help? | B-auto versus A-spoken with identical training audio and the same conversion rule, applied during label preparation or after ASR. | Equivalent performance within a prespecified margin would weaken the case for direct generation alone. |
| RQ2 · Does direct audio-based supervision help? | B-faithful versus B-auto. Both decode Roman text. Compare human-prepared and converted labels on the same audio. | A gain disappearing against independent references would suggest spelling or annotation effects. |
| RQ3 · Can targeted training improve faithfulness? | B-faithful versus variants, contrastive training and their combination. | More incorrect negations, insertions or damaged English words can outweigh lower WER. |
| RQ4 · What does a valid score reward? | Compare automatic measures with unseen human error judgements and blinded preferences. | A score that forgives dangerous changes or disagrees with people cannot support the main claim. |
| RQ5 · Where does the result hold? | New speakers, independent domains, regional groups, different data volumes and a second architecture where feasible. | Report the precise populations and conditions where performance changes or reverses. |

### 2.2 Candidate contributions and limits

1. **Paired training targets.** Release a documented way to create matched spoken, formal and Roman transcripts from the same audio. Measure how much each choice changes the model. The contribution depends on controlling vocabulary and content.
2. **A controlled explanation of performance.** Separate direct decoding, transcription style, target preparation and converter quality. A head-to-head comparison against Flex alone cannot isolate these causes.
3. **A candidate training improvement.** Teach acceptable alternatives while discouraging documented linguistic changes. Multiple references and preference training have precedents. The proposed contribution is the tested design for this task and its measured trade-offs.
4. **An independently judged evaluation.** Measure spelling, register, English retention and meaning separately. Demonstrate where automated scoring agrees or disagrees with listeners.
5. **Reproducible evidence.** Provide split recipes, blind evaluation instructions, uncertainty estimates, training costs and rights-cleared artifacts.

**Positioning.** Suhasini and Bharathi already adapt Whisper to Tamil–English [P01]. Flex already generates Roman output directly [S01]. Kili already analyses spoken-to-written Tamil changes [S02]. Spelling-aware and script-normalised scoring have substantial prior work [P10–P13]. Soup is the training tool. Avoid claims of being first, broad superiority, universal language transfer or guaranteed journal acceptance.

## 3. Data and human annotation

### 3.1 Proposed scale

These are capacity-planning targets. Phase 1 determines the required number of independent speakers and examples from a pilot-based power analysis. Use independent speaker counts and eligible linguistic events alongside hours.

| Partition | Proposed scale | Role |
|---|---:|---|
| Existing exposed development benchmark | 833 clips, including 300 for blind re-annotation | Debugging and pilot estimates only. |
| Extended training pool | 80–150 usable hours | Expand in stages. Retain data provenance and distinguish machine drafts from corrected labels. |
| Matched training core | 20–30 hours **within** that pool | Human-checked parallel representations for the controlled study. |
| Validation | About 5 h | Checkpoints, decoding, loss weights, variant rules and converter selection. |
| New in-domain test | 8–10 h | Unseen speakers and sessions from the training population. |
| New external test | 8–10 h | Separately sourced, consented spontaneous speech. Keep whole shows, households and conversation groups together where relevant. |

Recruit across Chennai, Kongu/Coimbatore, Madurai, Tirunelveli and Delta varieties as a proposed coverage plan. Record self-reported speech background when permitted. District alone cannot establish dialect. Cover phone and microphone audio, quiet and noisy speech, short and long switches, different English proportions and informal dialogue. Include monolingual Tamil and borrowed-word controls. Audit a random sample of keyword-screen failures to measure what the current selection process misses.

### 3.2 Rights, privacy and split integrity

- Before collection, document applicable institutional review, participant consent, recording rights, retention, withdrawal and access rules. Track training, third-party processing, evaluation, derived text, audio redistribution and model release as separate permissions. Hold uncertain material outside the affected use.
- Keep identities, audio and sensitive free text in access-controlled storage. Use pseudonymous IDs in manifests. Do not send restricted audio to external APIs. Record removal requests and invalidate affected manifests.
- Group clips by connected speaker, recording, session and overlapping source segments **before** splitting. Resolve podcast speaker identities or isolate the entire source. Check audio hashes, near-duplicate audio, shared excerpts and repeated prompts across partitions. Review candidate matches manually.
- Log dataset version, exact split, source family and likely exposure for every baseline. Distinguish our own split isolation from unknown external pretraining exposure.
- A custodian seals the new test manifests and references. No tuning, prompt selection, glossary building or threshold changes on those sets. If a test set guides development, reclassify it as development and reserve fresh data.

### 3.3 Make parallel labels without confounding the experiment

For one illustrative audio clip, the following variants keep the same English word, person, tense and particle. The formal example changes only the selected locative form.

| ID | Label | Example or construction |
|---|---|---|
| S | Spoken Tamil script with English retained | `நான் இன்னிக்கு வீட்ல இருந்து work பண்றேன் டா` |
| F | Controlled written-form counterpart | `நான் இன்னிக்கு வீட்டில் இருந்து work பண்றேன் டா` |
| C(S) | Automatic Roman conversion of S | Produce with the pinned converter. Never hand-edit this experimental condition. |
| C(F) | Automatic Roman conversion of F | Same converter and parameters. |
| H | Independently written Roman transcript from audio | `naan inniku veetla irundhu work panren da` |
| H-alt | Additional acceptable Roman references | Attach only listener-approved alternatives that preserve the audible wording. |

Record each S→F change with its span and reason. Keep full translation, deletion of particles and summarisation outside this manipulation. If an equivalent controlled rewrite is impossible, flag it and exclude that example from the relevant paired contrast, with counts. Preserve untouched clips as controls. Compare matched subsets only. H versus C(S) tests a **label preparation pipeline**, which can include style and spelling choices.

### 3.4 Annotation procedure

1. Train reviewers on 30–50 calibration clips outside the final sets. Use the [existing policy](roman_tanglish_annotation_policy.md) as a starting point and publish a versioned supplement.
2. Two Tamil–English listeners independently transcribe each final test clip from audio. Hide system outputs, machine drafts, filenames revealing a method and each other's text. Pay for difficult and disputed cases too.
3. Mark unclear speech, overlap, cut boundaries, switches, borrowings, particles, negation, tense/person, names, quantities and audible suffixes. Keep an uncertainty flag. Do not silently repair incomplete speech.
4. A third reviewer resolves disagreements while preserving both originals, decisions and justified alternatives. Lock references before showing model predictions. Compare independent reference disagreement using WER/CER and categorical agreement using percent agreement plus Krippendorff's alpha or an appropriate equivalent. Report per-class counts and confidence intervals.
5. In a separate task, blind listeners to system identity. Randomise presentation order and allow ties, both wrong and unclear. Ask which transcript matches the audio, then separately assess meaning, wording, formality and editing effort. Use fresh judges where possible and record conflicts.
6. Proposed calibration gate for common categorical labels is alpha ≥0.80. If below target, review disagreements and retrain on development clips. For sparse categories, report raw counts and uncertainty. Do not remove difficult cases to raise agreement.

### 3.5 Minimum data contract

| Record | Required fields |
|---|---|
| Audio | `clip_id, source_id, source_revision, recording_id, session_id, speaker_ids, start_ms, end_ms, audio_hash, duration_s, domain, consent_id, split, split_version` |
| Annotation | `clip_id, representation, transcript, annotator_id, origin, draft_model_version, policy_version, status, uncertainty, spans, created_at` |
| Adjudication | `clip_id, source_annotation_ids, accepted_forms, rejected_forms, reason, adjudicator_id, locked_at` |
| Run | `run_id, git_revision, config_hash, checkpoint_revision, train_manifest_hash, split_hash, seed, converter_version, decoding_settings, compute_time` |
| Prediction and score | `run_id, clip_id, raw_text, converted_text, cleaned_text, failure, caps, scorer_version, reference_version, error_counts` |

Use explicit unknown values for unrecoverable metadata. Allow no draft-only reference in a final score. Fail on missing or duplicate keys, unauthorised use, disconnected provenance or cross-split identity conflicts. Keep all versions immutable.

## 4. Experiment design

### 4.1 Core comparison

Approach A recognises Tamil and then converts the text to Roman letters. Approach B writes Roman text directly. `C` is one frozen Tamil-to-Roman converter that preserves existing English spans. Validate its direction, punctuation, numbers and attached suffixes before use. A Roman-to-Tamil model alone is insufficient.

| ID | Training target | Inference path | What it tests |
|---|---|---|---|
| A-formal | F | speech → mixed script → C | Effect of selected written forms in the cascade |
| A-spoken | S | speech → mixed script → C | Strong spoken-language cascade |
| B-formal | C(F) | speech → Roman | Same written-form intervention with direct output |
| B-auto | C(S) | speech → Roman | Conversion at training time instead of after recognition |
| **B-faithful** | H | speech → Roman | Proposed direct, audio-based supervision |
| Oracle converter | No ASR training | human S → C | Conversion error with a human source transcript. This is a diagnostic, not a guaranteed error floor. |

**Primary comparison** · B-faithful versus A-spoken on the new external test, using the human measure in §6. This tests total pipeline utility. **Explanatory comparisons** · B-auto versus A-spoken isolates where conversion occurs under a shared rule. B-faithful versus B-auto examines label preparation. A-formal versus A-spoken and B-formal versus B-auto estimate the effect of written forms within each pipeline. Compare these two changes to test whether the effect depends on the pipeline.

Run a second converter on the identical stored A outputs. If the ranking changes, report converter dependence. For a strict matched sensitivity check, regenerate B-auto labels with the second converter and retrain. Inspect native outputs before conversion to locate which stage introduced an error.

### 4.2 Fair training and external baselines

- Start all five controlled arms from the same pinned Whisper large-v3-turbo weights. Use identical eligible clip IDs, speaker order, audio hours, augmentations, optimiser, trainable modules, update budget, validation schedule and search budget. Match the number of audio presentations. Log target token counts, truncations and GPU-hours because writing systems have different token costs.
- Freeze three shared seeds for key runs, for example 17, 42 and 73. Select each run's checkpoint by the same validation-only rule after conversion to a common Roman view. Report each seed and the mean. Keep a fixed-step sensitivity comparison. Use one predesignated seed for listening if rating all seeds is infeasible, and limit the resulting claim accordingly.
- Log model prompts, temperature, beams, timestamps, segmentation, domains, cap triggers, retries, empty output, latency, memory and real-time factor. Match decoding within the Whisper family. Use supported decoding for competitors. Publish both native and converted strings where allowed.
- Before scaling, run 20 development clips per pipeline including long utterances, heavy mixing, background noise, frequent suffixes, numbers and negation. Investigate every failure. Unresolved failures remain in the denominator as empty transcripts and get an explicit failure rate.
- Keep **untuned Turbo**, **Bodhan Flex Romanised**, **Flex mixed → C** and **Parakeet Tamil Kili → C** as priority comparators [S01–S03]. Flex within-model comparison changes the requested mode and conversion step while holding weights fixed. Retain IndicConformer and optionally Core → C, Large V3 and a permission-compatible commercial recogniser. Document coverage gaps. Do not treat a Tamil native-script score as a Roman score.
- Use [the run sheet](baseline_scoring_runsheet.md) for historical commands only. It predates the Flex and IndicConformer results. Check the [handoff](paper_handoff.md) first. The dropped Tamil Large V2 baseline is outside the core study.

### 4.3 Scale and robustness

1. Build nested, speaker-balanced training subsets at 1, 5, 10 and 20 h, then 50 and 100 h if available. Keep held-out sets fixed. Report actual hours and annotation cost. Reserve matched claims for sizes with all required labels.
2. On a fixed subset compare automatic conversion, machine transcription from audio, human correction of a machine draft and independent human transcription. Keep machine version, prompt, glossary and exposure to native transcripts on record. Use separate annotators to avoid anchoring.
3. Train on one source and evaluate on a held-out domain. Report naturally occurring noise and phone speech separately from synthetic corruption. Evaluate by regional group and switch density. Add leave-one-region-out retraining only with sufficient speakers.
4. Replicate the key contrast on Whisper Small under matched settings. A second model family provides stronger architectural evidence. Treat a second language as an optional future replication requiring its own speakers, linguist and annotation guide.

## 5. Proposed training method

**Status** · Experimental. The existing Soup run is a standard single-reference LoRA baseline. It has not demonstrated the following objectives.

| Arm | Change from B-faithful | Minimum check |
|---|---|---|
| B0 | Ordinary supervised token loss on H | Reproduce baseline behaviour in the experimental trainer before modifying the loss. |
| B1 | Sample one approved H or H-alt per clip per epoch | Same number of audio presentations as B0. No extra weight for clips with more variants. |
| B2 | Add a pairwise preference loss for a faithful and an incorrect transcription | Same eligible audio. Record error type and listener justification for each negative. |
| B3 | Combine B1 and B2 | Compare against each individual component under the same tuning budget. |

**Build preference pairs from training audio only.** Use realistic model errors and controlled edits for formalisation, unwanted translation, deletion, person, negation and numbers. A reviewer checks the audio and rejects ambiguous negatives. Preserve legitimate dialect forms. A formal word is correct when the speaker actually used it. Include reverse examples where a formal utterance must stay formal. Match lengths where possible and audit whether the model simply prefers shorter sentences or frequent spellings.

For B2, a first implementable objective is

```text
s(y | x) = mean log probability of transcript tokens given audio x
gap      = s(preferred | x) - s(rejected | x)
loss     = supervised_token_loss + lambda * mean(softplus(margin - gap))
```

For examples without a validated pair, use supervised loss only. Exclude padding and decoder prompt tokens. Record the fraction of examples carrying each loss. Tune the nonnegative weight and margin on development data only, with a zero-weight baseline. This is a proposed pairwise ranking experiment. Direct preference optimisation [P17] uses a distinct objective and would need its own reference-model control.

**Implementation checks** · With zero preference weight, the same minibatch must match the B0 loss and gradients within declared numerical tolerance. Duplicating an accepted reference must not increase its weight. Correctly scored preferred pairs must lower the ranking loss. Hold out word families and speakers to test memorisation. Match extra compute with an additional ordinary-training control where material. Drop the added complexity from the recommended system if gains fail to reproduce or meaning errors increase.

## 6. Evaluation and statistical protocol

### 6.1 Primary outcome

Measure **blind listener preference for fidelity to the audio** on an independently sampled external test panel. Each judge hears the recording and sees two randomly ordered Roman transcripts. They choose A, B, equally faithful, both unfaithful or unjudgeable. Ask about what was actually said before collecting readability preferences.

For each comparison, score a B-faithful preference as 1, an A-spoken preference as 0 and either tie category as 0.5. Report both tie categories separately. Exclude unjudgeable responses under the frozen rule and report their rate by condition. Average over judges per clip, then clips per independent speaker or connected conversation group, then groups. Preserve the full pair and all ratings during resampling. If strata are oversampled, publish sampling weights and the estimand. Report absolute correctness alongside preferences so two poor outputs cannot look like success.

**Proposed decision rule.** Before opening the new test, freeze the smallest worthwhile improvement and acceptable meaning-error margin with the linguist and intended users. Claim preference superiority only if the paired 95% interval lies above 0.50, the point gain meets the practical threshold, and the upper confidence bound on added meaning errors stays below the registered margin. A nonsignificant difference does not establish equality. Use a prespecified equivalence test to support a similarity claim.

### 6.2 Measures and denominators

| Measure | Definition and reporting rule |
|---|---|
| Strict WER and CER | Sum substitutions, deletions and insertions over the corpus, divide by reference words or characters. Publish raw and frozen-normalised scores. Show counts and cap effects. |
| Variant-aware WER | Allow adjudicated alternatives for the same spoken span, including valid segmentation such as `office-ku` and `office ku`. Compute minimum edit cost over coherent accepted paths, with a fixed canonical reference denominator. Never create impossible combinations across linked spans. Compare with strict WER, the legacy 0.8 rule and applicable published methods [P09–P12]. Label local adaptations explicitly. |
| Formalisation | Confirmed spoken→written rewrites divided by all eligible spoken spans established from the audio. Report the reverse error on eligible formal spans. Keep deletions and unrelated substitutions separate. |
| English and switch retention | Correctly preserved English spans over eligible English spans. Report precision and recall for language switches, with a stated boundary rule. Report borrowings separately. |
| Attached grammar | Correct Tamil suffixes over eligible suffix-bearing words. Separately label tense, number, person and negation. |
| Meaning errors | Clips with at least one confirmed changed proposition over judgeable clips. Also give counts per eligible negative, name, quantity or person marker. One error may have several tags. |
| Missing and invented speech | Report deletions, insertions, repetition loops and listener-confirmed unsupported spans separately. An insertion is not automatically a hallucination. |
| Usability and efficiency | Roman-script compliance, editing time per audio minute, failed clips, median and 95th percentile latency, peak memory and real-time factor on specified hardware. |

### 6.3 Why the current tolerance rule needs validation

The existing [edit-similarity implementation](../src/tanglish_asr/tolerant.py) accepts a pair when similarity is at least 0.8. The following are reproducible word-level probes, **not observed frequencies in our dataset**.

| Pair | Similarity | Current action | Desired review |
|---|---:|---|---|
| pandrom / panrom | 0.857 | Forgive | May be legitimate spelling variants. |
| venum / venam | 0.800 | Forgive | Can reverse desire or refusal. |
| varuven / varuvan | 0.857 | Forgive | Can change first person to third person. |
| office / officer | 0.857 | Forgive | Different English words. |
| ippo / ippa | 0.750 | Count | Ask whether either spelling fits the audio in context. |

Create a development challenge set with acceptable alternatives, minimal meaning-changing pairs and naturally occurring errors. Separately sample ordinary, unflagged spans to measure missed errors. Build variant rules on development data, then test on disjoint speakers and word families. Report false forgiveness, false rejection, per-class precision/recall and agreement with listener rankings. Preserve numbers, negatives and suffixes through normalisation. Do not tune a similarity threshold to maximise our model's lead.

### 6.4 Uncertainty and reporting

- Use the pilot to estimate paired differences, ties, reviewer disagreement, speaker clustering and rare-event counts. Simulate the proposed sampling design to target at least 80% power for the agreed effect, preferably 90% where feasible. Increase independent speakers before adding many clips per speaker.
- Freeze the primary comparison, seed handling, exclusions, sample size, endpoints, effect margins and analysis code in a dated plan. Keep a change log. The development pilot cannot be retrospectively declared confirmatory.
- Use 10,000 paired cluster bootstrap replicates over independent speakers or connected conversation groups [P18]. Recompute ratios on each draw. Show 95% intervals, paired absolute differences, relative changes and seed variation. Treat uncertainty over raters separately when claiming generalisation to new listeners.
- Use one primary test. Group secondary confirmatory comparisons in advance and apply Holm correction within each family. Mark exploratory slices and publish their sample sizes. Give bounds for zero counts. Report underpowered slices descriptively.
- Publish a flow diagram of included and excluded data, failure rates, missingness, region and domain coverage, and sensitivity to spelling rules, converter choice, caps and unresolved items.

## 7. Phase-by-phase implementation

Timings and roles are proposed. Phases overlap where dependencies permit. Each phase ends with a named artifact and a decision.

### Phase 0 · Recover the pilot and register the plan | Weeks 1–2

**Owners** · Research lead, ML engineer, statistician.

1. Archive the local handoff, training records and private model outputs. Record code revision and uncommitted experiment diffs, versions, split hashes and checkpoint lineage. Retrieve missing per-clip files from the project machine or Modal volume before claiming independent reproduction.
2. Rebuild the two Roman rows in §1.2. Verify all 833 IDs align exactly, including 19,125 reference words and the different insertion totals. Inspect actual generation code where older notes mention repeat blocking.
3. Build a literature matrix with language, spoken style, output script, label source, inference path, data, validation and limitations. Refresh papers and competing model versions at protocol freeze and submission.
4. Draft the rights register, interview guide, reviewer training pack and pilot sampling plan.

**Exit** · Versioned evidence inventory, discrepancy report, signed-off data permissions for pilot use and a dated pilot protocol. Unreproduced results stay explicitly historical.

### Phase 1 · Independent 300-clip audit | Months 1–2

**Owners** · Tamil linguist, two independent annotators, adjudicator and evaluation engineer.

1. Sample 300 unique clips from the 833. A practical design includes all 105 original validation clips plus 195 sampled from the remaining 728, stratified by speaker, duration, switching and available region. Freeze IDs and sampling probabilities before rating. Weight estimates for the 833 accordingly.
2. Collect 600 independent first-pass transcripts. Adjudicate disagreements. Run blinded comparison of the existing Turbo adapter, Flex and Kili with the documented converter. Do not reveal draft scores.
3. Review **all 124 flagged word pairs** as a separate diagnostic, deduplicating clips already reviewed. Include random unflagged examples from both models and false-positive probes from §6.3. Do not mix this enriched sample into population estimates.
4. Report reference changes, agreement, per-category accuracy, insertion trade-offs, native versus converted errors, confidence intervals and time per task. Use the results to size the new study.

**Exit** · Pilot report and go/revise decision. If the lead vanishes, investigate label conventions and conversion before scaling. If listeners disagree, revise definitions and recalibrate. Continue only with a measurable discrimination task, even if A and B tie.

### Phase 2 · Build the paired corpus and lock tests | Months 2–5

**Owners** · Data custodian, linguist and annotation coordinator.

1. Collect the proposed sources in §3. Register rights and separate identities. Run source, speaker and near-duplicate checks before making targets.
2. Produce S, F, H and approved alternatives. Pin C and generate C(S) and C(F). Run a first 1-hour batch through every arm. Fix alignment, script and segmentation problems before authorising the next batch.
3. Measure disagreement and drift by batch. Re-review a random 10% of training labels plus all flagged inconsistencies. Double-transcribe every final test clip independently.
4. Register the confirmatory sample size, practical margins, evaluation panel and primary analysis after the pilot and before opening final outputs. Seal new tests with the custodian.

**Exit** · Manifest and permissions pass, no unresolved split collisions, adjudicated final references and a dataset card with coverage and exclusions. If resources fall short, preserve independent tests and shrink the training grid.

### Phase 3 · Establish controlled baselines | Months 4–6

**Owners** · ML and evaluation engineers.

1. Reproduce B0 with the existing training workflow. Smoke-test the five controlled arms and external systems. Verify the converter on human S before using it on predictions.
2. Run a small paired development comparison, then the full matched core with shared seeds. Store raw, converted and normalised transcripts separately.
3. Audit token limits, failure handling, scoring denominators and validation selection. Diagnose errors before and after conversion. Compare compute and annotation time.
4. Produce development tables without inspecting new test outcomes.

**Exit** · Every primary comparison has matched clip lists, logged budgets and complete predictions. An independent reviewer can regenerate the development table.

### Phase 4 · Test the proposed training objective | Months 5–8

**Owners** · ML engineer and linguist.

1. Implement B0–B3 behind separate configuration options. Validate zero-weight parity, variant sampling and ranking behaviour using small deterministic fixtures.
2. Curate positive variants and negative pairs from training data. Audit a balanced sample covering all categories. Version the pair list and rejection reasons.
3. Tune on validation under the frozen search budget. Record unsuccessful runs, runtime and adverse errors.
4. Choose one proposed system before the final evaluation. Preserve the original B-faithful comparison whether the extension succeeds or fails.

**Exit** · Component-by-component development study, frozen model revisions and one decision on whether the new loss merits a confirmatory comparison.

### Phase 5 · Generalisation and independent evaluation | Months 7–10

**Owners** · Custodian, independent listeners and statistician.

1. Complete scale and architecture studies on development data. Lock the analysis package and run it on dummy data with known counts.
2. Generate one frozen prediction set per registered run on new tests. Keep the blinded panel separate from model developers. Archive display orders, judge IDs and ties.
3. Run the registered analysis once. Report confidence intervals, domain shifts, errors by source, subgroup sizes and failed clips. Log deviations, contamination discoveries or invalid runs.
4. Conduct a qualitative audit of gains and losses using predeclared sampling rather than selected success stories. Include counterexamples where the cascade wins.

**Exit** · Read-only result bundle, analysis log and claim-by-claim evidence table. Any subsequent tuning requires new evidence and an exploratory label.

### Phase 6 · Publication and reproducibility | Months 10–12

**Owners** · Research lead, all contributing investigators and independent reproducer.

1. Recreate all main tables from manifests and stored predictions on a second machine. Re-run at least one representative training configuration from scratch with the published recipe.
2. Write the article around the controlled comparisons, listener study and limitations. Report null results and components that failed. Document contributions, ethics, compensation, funding, conflicts and tool use.
3. Release permitted code, scorers, annotation instructions, non-sensitive fixtures and split reconstruction logic. Publish derived labels, adapters or audio only where permissions allow. Supply a restricted-access or data-reconstruction route for everything else.
4. Obtain independent speech-science, statistical and reproducibility reviews. Resolve substantive issues and refresh the literature, system revisions and journal requirements.

**Exit** · Submission-ready manuscript and supplement, verified citations, reproducible tables and a rights-cleared artifact list. Journal acceptance remains an editorial decision.

## 8. Engineering work packages

No proposed module below is implied to exist. Reuse the current implementation before extending it. Keep private records outside version control.

| Work package | Existing starting point | Proposed deliverable and test |
|---|---|---|
| Data identity and split audit | [IndicVoices](../src/tanglish_asr/indicvoices.py), [extra data](../src/tanglish_asr/extra_data.py) | Versioned paired manifest builder. Fixture with an overlapping session or missing counterpart must fail. |
| Review and adjudication | [Review import](../src/tanglish_asr/review.py), [review preparation](../experiments/make_test_review.py) | Separate blind transcription and comparison queues. Verify no hypothesis, draft or model ID leaks into the first task. |
| Text conversion | [Normalisation](../src/tanglish_asr/normalize.py) | Versioned Tamil-to-Roman adapter with English-span protection. Check suffixes, codes, scripts, numbers, names and source immutability. |
| Training | [Soup setup](../src/tanglish_asr/soup_finetune.py), [Modal entry point](../experiments/modal_soup_finetune.py) | Shared experiment config, baseline parity checks, loss controls and training-pair validator. |
| Inference | [Whisper evaluation](../src/tanglish_asr/whisper_eval.py), [external runner](../experiments/modal_baselines.py) | Common prediction schema, explicit errors and raw outputs. Force a timeout or empty mock response and ensure the clip remains counted. |
| Metrics | [Alignment](../src/tanglish_asr/tolerant.py), [baseline scorer](../src/tanglish_asr/score_baselines.py) | Variant-path scoring, per-category counts, strict and capped views. Check against manually computed toy alignments and the §6.3 probes. |
| Statistics and release | [Existing tests](../tests/) | Paired group resampling, sampling weights, seed reports and one-command table regeneration. Identical systems must yield a zero paired difference. Reject unmatched IDs. |

**Proposed private artifact layout**

```text
private_outputs/faithful_asr/<study_version>/
  governance/       permissions, redacted reviewer assignments, exclusions
  manifests/        sources, clips, split groups, hashes, representations
  review/           independent transcriptions, decisions, locked alternatives
  configs/          models, converters, seeds, scoring and analysis rules
  runs/<run_id>/    training logs, checkpoint links, raw and converted predictions
  analysis/         per-clip counts, resampling outputs, tables, figures, deviations
  release_audit/    file-level sharing decisions and independent reproduction log
```

Keep sealed tests and the identity key in separately permissioned storage. The directory convention alone is not an access control.

## 9. People, workload and budget

| Responsibility | Suggested capacity | Independence requirement |
|---|---|---|
| Research lead and ML engineering | One lead and one engineer, possibly the same person | Sign off matched configs and log changes. |
| Tamil linguistics | One lead familiar with spoken regional varieties | Own the guide and resolve disagreements using audio. |
| Annotation and listening | At least two independent annotators plus adjudication capacity. Add listeners for preference tasks. | No access to system identity, prior scores or each other's first pass. |
| Statistics and custody | One statistical reviewer and a designated custodian | Review sample size and keep the new tests sealed. |
| Reproduction | One person outside the implementation work | Rebuild results without manual corrections from the original author. |

**Budget model.** Populate with measured pilot throughput and current local rates. These are planning calculations, not vendor quotes or authorisation to spend.

- Annotation labour hours = audio hours × listening passes × measured labour hours per audio hour. Add calibration, adjudication, alternative spellings, comparison ratings and quality checks separately.
- Example planning scenario. A 20-hour final test, two passes and six labour hours per audio hour require 240 labour hours before adjudication. A 25-hour paired training core at the same rate for two independently authored representations requires 300 hours before controlled edits. Generated variants, QA and comparison tasks still need their own budgets.
- Preference study hours = clips × system pairs × judges × median seconds per rating ÷ 3,600. Use balanced assignments to avoid every judge rating every possible pair.
- Five training arms × three seeds give 15 core fits. Three extra objective variants × three seeds add nine fits if B0 is reused. The historical 1.60 GPU-hours per fit gives a **38.4 GPU-hour illustration for 24 pilot-sized fits only**. Reprofile different hours, target lengths and ranking losses. Add inference, tuning and failed runs separately.
- Total cost = labour by role × agreed rates + GPU-hours by hardware × current rates + storage, recruitment, participant compensation, permitted API usage and publication costs. Track actuals by phase.
- Under constraints, protect independent test annotation, the five matched arms and statistical reliability. Reduce extra architectures, language replication and broad hyperparameter search first.

## 10. Publication strategy and acceptance checklist

**Primary venue to evaluate** · [IEEE Transactions on Audio, Speech and Language Processing](https://signalprocessingsociety.org/publications-resources/ieee-transactions-audio-speech-and-language-processing). Check [author instructions](https://signalprocessingsociety.org/publications-resources/information-authors) and [editorial guidance](https://signalprocessingsociety.org/publications-resources/guidelines-editors-chief) again before submission. [Computer Speech & Language](https://www.sciencedirect.com/journal/computer-speech-and-language) is an alternative if the strongest contribution is linguistic evaluation. Verify the university's accepted index, exact journal title/ISSN, subject category and ranking year at submission. Historic quartiles are insufficient to establish current eligibility.

**Manuscript plan** · Introduction and failure example → prior work and gap → data and consent → controlled design → training objectives → human and automatic evaluation → results and uncertainty → error analysis and costs → limitations, ethics and release.

| Exhibit | Evidence it must contain |
|---|---|
| Figure 1 | Same audio through both pipelines. Annotate where scripts and labels change. |
| Figure 2 | Source selection, exclusions, split isolation and final counts. |
| Table 1 | Related work by script, target provenance, external domain and human evaluation. |
| Table 2 | Five matched arms, oracle converter and external baselines with clear scoring views. |
| Table 3 | Variant and preference-loss ablations, compute and seed variability. |
| Figure 3 | Listener preference, confidence intervals and agreement with automatic measures. |
| Figure 4 | Learning curves and domain transfer with speaker counts. |
| Table 4 | Formalisation, meaning errors, switches, deletions and insertions including counterexamples. |

**Submission checklist**

- [ ] Every numerical claim points to a frozen table, run manifest and reference version.
- [ ] The abstract distinguishes pilot findings from new confirmatory outcomes.
- [ ] The primary result has independent human evidence, comparable systems and uncertainty.
- [ ] The strongest alternative explanation is addressed by a controlled comparison.
- [ ] All relevant unfavourable results, null findings and coverage limitations are visible.
- [ ] Original papers, software, datasets and model cards are cited for the correct claims.
- [ ] Every released artifact has a rights decision. No private audio, identifiers or tokens enter the repository.
- [ ] An independent reader can reproduce the primary table and explain each denominator.

## 11. Citation library

The companion [BibTeX file](../references/Tanglish_ASR.bib) contains the 20 paper entries below. The IDs double as citation keys, for example `\cite{P01,P07,P15}`. This is a starting library for the manuscript. Read the relevant methods and limitations in full before using a paper to support a particular claim. Record the page, section or figure for each consequential claim. Use published versions when available and update preprints before submission.

| Key | Paper and publication | Purpose in this study |
|---|---|---|
| P01 | Suhasini S. & Bharathi B. (2026). [Parameter-efficient ASR for Tamil-English code-mixed speech using LoRA and QLoRA techniques](https://doi.org/10.1186/s13636-026-00477-y). *Journal on Audio, Speech, and Music Processing, 37*. | Base paper for Tamil–English Whisper adaptation. Compare label scripts, speakers, data budgets and decoding before discussing scores. |
| P02 | Dash et al. (2025). [Generative AI-powered multilingual ASR for seamless language-mixing transcriptions](https://doi.org/10.1186/s43067-025-00204-1). *Journal of Electrical Systems and Information Technology, 12, 42*. | Related Tanglish examples in an application setting. The examples alone cannot establish a one-pass decoder or comparable WER. |
| P03 | Nguyen & Tran (2025). [Can we train ASR systems on Code-switch without real code-switch data? Case study for Singapore's languages](https://doi.org/10.21437/Interspeech.2025-654). *Interspeech*, 753–757. | Singapore multilingual and synthetic code-switching experiments. Distinguish constructed switches from spontaneous intra-sentence mixing. |
| P04 | Javed et al. (2024). [IndicVoices: Towards building an Inclusive Multilingual Speech Dataset for Indian Languages](https://doi.org/10.18653/v1/2024.findings-acl.639). *Findings of ACL*, 10740–10782. | Corpus origin, collection and sampling. Report our filtered subset separately. |
| P05 | Diwan et al. (2021). [MUCS 2021: Multilingual and Code-Switching ASR Challenges for Low Resource Indian Languages](https://doi.org/10.21437/Interspeech.2021-1339). *Interspeech*, 2446–2450. | Indian multilingual and mixed-language benchmark context. Avoid treating its language pairs as our test. |
| P06 | Madhani et al. (2023). [Aksharantar: Open Indic-language Transliteration datasets and models for the Next Billion Users](https://doi.org/10.18653/v1/2023.findings-emnlp.4). *Findings of EMNLP*, 40–57. | Transliteration resource and spelling alternatives. Verify conversion direction before using any checkpoint. |
| P07 | Song et al. (2024). [LoRA-Whisper: Parameter-Efficient and Extensible Multilingual ASR](https://doi.org/10.21437/Interspeech.2024-892). *Interspeech*, 3934–3938. | Whisper adapter precedent. Compare trainable parameters and adaptation conditions. |
| P08 | Park et al. (2019). [SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition](https://doi.org/10.21437/Interspeech.2019-2680). *Interspeech*, 2613–2617. | Audio feature augmentation used by the pilot. |
| P09 | Manohar & Pillai (2024). [What is lost in Normalization? Exploring Pitfalls in Multilingual ASR Model Evaluations](https://doi.org/10.18653/v1/2024.emnlp-main.607). *EMNLP*, 10864–10869. | Motivation for auditing normalisation and releasing raw scores. |
| P10 | Bhogale et al. (2026). [Towards Orthographically-Informed Evaluation of Speech Recognition Systems for Indian Languages](https://doi.org/10.1109/ICASSP55912.2026.11464888). *ICASSP*, 17092–17096. | Orthography-aware scoring precedent. Check language and reference coverage before applying it to Roman Tanglish. |
| P11 | Pattnayak (2026). [SN-WER: Script-Normalized WER for Multi-Script Indic ASR Evaluation](https://doi.org/10.18653/v1/2026.mellm-1.24). *MeLLM at ACL*, 249–256. | Comparison across scripts. Audit whether conversion merges distinctions listeners hear. |
| P12 | Bhogale et al. (2026). [Vimarsha: Faithful ASR Evaluation for Indian Languages with Demographic Diversity, In-the-Wild Audio and Spelling Variations](https://doi.org/10.21437/Interspeech.2026-3348). *Interspeech*, 3273–3278. | Real-world speech and accepted spelling variation. Justifies independent domain and subgroup checks. |
| P13 | Bhogale et al. (2026). [Voice of India: A Large-Scale Benchmark for Real-World Speech Recognition in India](https://doi.org/10.21437/Interspeech.2026-3189). *Interspeech*, 4390–4395. | Benchmark design and realistic recording conditions. |
| P14 | Radford et al. (2023). [Robust Speech Recognition via Large-Scale Weak Supervision](https://proceedings.mlr.press/v202/radford23a.html). *ICML*, 28492–28518. | Whisper architecture and pretraining. Cite the Turbo card separately for the actual checkpoint. |
| P15 | Hu et al. (2022). [LoRA: Low-Rank Adaptation of Large Language Models](https://openreview.net/forum?id=nZeVKeeFYf9). *ICLR*. | Adapter mechanism. Cite the exact configuration from our run separately. |
| P16 | Nguyen Quang et al. (2026). [Direct Preference Optimization for English-Mandarin Code-Switching Speech Recognition in Audio LLMs](https://arxiv.org/abs/2605.23975). *arXiv preprint*. | Closely related preference training for code-switching. Different language pair and model family. Check publication status before submission. |
| P17 | Rafailov et al. (2023). [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html). *NeurIPS*. | Original DPO method. Distinguish its reference-model objective from the simpler ranking loss in §5. |
| P18 | Liu & Peng (2020). [Statistical Testing on ASR Performance via Blockwise Bootstrap](https://doi.org/10.21437/Interspeech.2020-1338). *Interspeech*, 596–600. | Paired block resampling for ASR uncertainty. |
| P19 | Liu & Peng (2023). [Modeling Dependent Structure for Utterances in ASR Evaluation](https://doi.org/10.21437/Interspeech.2023-137). *Interspeech*, 3237–3241. | Dependence between utterances and implications for evaluation. |
| P20 | Toyin et al. (2026). [What Counts as an Error? Dual-Reference Benchmarking for Atypical ASR](https://doi.org/10.21437/Interspeech.2026-750). *Interspeech*, 4848–4852. | Precedent for more than one reference style in a different speech population. |

### Model cards, software and datasets

These technical resources are separate from the 20 research papers. Cite the exact revision and access date used in each experiment. Treat numbers from a model card as developer reports unless independently reproduced.

| Key | Resource | How to use it |
|---|---|---|
| S01 | [Bodhan AI and AI4Bharat technical article](https://ai4bharat.iitm.ac.in/static-blogs/bodhan-asr/bodhan-asr.html) and [Indic-Transcribe Flex model card](https://huggingface.co/bodhan-ai/indic-transcribe-flex) | Direct single-decode mode selection. Pilot revision `ecba9bac9013c0340fe814b336897ee51ed80be9`, language `ta`, mode `romanized`, 512 new tokens. How all Roman training labels were produced remains unclear. |
| S02 | [Parakeet Tamil Kili](https://huggingface.co/shrirajh/parakeet-tamil-kili) | Prior spoken-to-written analysis and mixed-script comparator. Re-evaluate from audio. Do not copy its reported percentages into our matched results. |
| S03 | [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | Checkpoint architecture, model terms and limitations. Record the actual run revision. |
| S04 | [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) and [IndicConformer](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual) | Dataset and Tamil native-script baseline. Verify access and redistribution conditions for each version. |
| S05 | [Soup repository](https://github.com/MakazhanAlpamys/Soup) and [local recipe](../src/tanglish_asr/soup_finetune.py) | Training software and settings. Track modifications to augmentation, checkpoint selection and decoding. |
| S06 | [Vimarsha implementation](https://github.com/AI4Bharat/Vimarsha) | Review official scoring inputs, script coverage, expected licences and dependencies before adopting any published metric. |

**Citation workflow.** P01–P03 have local PDF filenames in the [existing inventory](../references/README.md). Keep publisher PDFs outside the public repository. For P04–P20 retain DOI or proceedings links, citation keys and reading notes. For every source distinguish what the authors demonstrate, what they report without a controlled comparison and what we infer. Search for newer Tamil–English ASR, Roman output, code-switch preferences and multi-reference evaluation work before freezing the manuscript.

## 12. First ten working days

| Days | Action | Evidence to bring to the next research meeting |
|---|---|---|
| 1–2 | Inventory artifacts, recover prediction files, reconcile caps and freeze a copy of the historical benchmark. | Signed-off result ledger with the two WER protocols. |
| 3–4 | Review rights, recruit independent listeners and calibrate on non-test recordings. | Consent checklist, agreement report and revised guide. |
| 5–6 | Select the 300-clip audit, lock sampling probabilities, set aside the separate suffix audit and prepare blind tasks. | Immutable IDs, reviewer assignments and a leakage check. |
| 7–8 | Test the converter on human mixed-script input and smoke-test Kili, Flex and our current adapter. | Twenty-clip failure report and stage-specific error examples. |
| 9–10 | Begin independent double transcription, measure actual throughput and cost, and simulate the final sample-size options. | Annotator schedule, revised budget, feasibility risks and next decision date. |

**First decision meeting** · Do the independent listeners agree on which changes matter? Does the pilot advantage persist when spelling preferences are removed? Which errors originate in recognition, training labels or conversion? Use those answers to approve, narrow or redesign the next stage.
