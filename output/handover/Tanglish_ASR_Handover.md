# Roman Tanglish speech recognition - full research handover

Working plan for Beyond Romanisation, PRD 1.0. The schedule is indicative and phases overlap.

## Roman Tanglish speech recognition

*  RESEARCH BRIEF*

> Can Whisper preserve colloquial Tamil and English more faithfully by writing Roman text directly? Test whether the difference comes from the decoding route, the training transcripts, or both.

### First decision for the research lead

Recover the exact pilot inputs and arrange independent listening before scaling training. The primary result will be bilingual listeners’ preference between two systems on new external audio. A tie or a win for the two-stage system is a valid outcome.

### What you inherit

| Evidence | How to use it |
|---|---|
| Pilot recogniser | Whisper large-v3-turbo adapted with LoRA on 6,218 clips (16.42 h). Validation used 853 clips (2.16 h). Recover the selected adapter and its run log. |
| Historical scores | On 833 clips, Turbo scored 30.82% word error rate (WER) and Flex 53.89% against machine drafts. Turbo also inserted 419 more words. Treat this set as development data. |
| Text study | On 853 development clips, text processing changed draft disagreement from 63.13% to 39.51%. Five-fold results concern the converter. They cannot answer which recogniser heard speech more accurately. |
| Existing code | Split checks, comparison tasks, scoring, statistics and a loss formula exist. Verify each in your checkout. The paired training study and independent listening still require evidence. |

### Who owns each decision

- Lead engineer. You own the data inventory, training, evaluation, version tracking and weekly results. Use the authorised GPU and API accounts within the agreed budget.

- Language team. Two independent bilingual transcribers produce first passes. A Tamil linguist resolves disputed cases. Separate blinded listeners judge outputs where feasible.

- Custodian and reviewer. A custodian holds the unseen tests. A statistical reviewer checks the plan. An independent reproducer rebuilds the main table on another machine.

> Start with the original PRD in the bundle. Use the phase numbers in that document. The earlier CPU-only agent prompt is outside this handover.

## Recover the pilot before training

*  PHASE 0     /     WEEKS 1-2*

> Return a dated record of the exact files, model versions, permissions and scores that can be reproduced on your machine.

### First ten working days

| Days | Work and evidence to return |
|---|---|
| 1-2 | Record your Git revision and compare it with feffb25. Recover the 833 clip IDs, reference version, per-clip predictions, training manifest, adapter and logs. Create a checksum inventory. Record unavailable items explicitly. |
| 3-4 | Confirm use, training, external processing and redistribution rights by source. Assign reviewers, agree compensation and calibrate on 30-50 separate recordings. Save agreement scores and revise the guide. |
| 5-6 | Lock the 300-clip selection and its inclusion probabilities. Set aside the suffix audit. Test reviewer isolation and hide every system or draft identifier. |
| 7-8 | Check both conversion approaches on human mixed-script input. Try 20 diverse development clips per available pipeline, including Turbo, Flex and Kili. Log failures, memory, latency and cost. |
| 9-10 | Begin double transcription. Measure minutes per clip, disagreement and review cost. Simulate sample sizes. Return the pilot inventory, risk list, budget estimate and the next decision date. |

### Where to look

In the ASR checkout, inspect private_outputs/finetune_data_v2/test.jsonl and private_outputs/merged_training/test.jsonl. Compare IDs and text even if audio paths differ. Check the authorised Modal volume tanglish-asr or equivalent local archive for the following records.

- eval/turbo_soup_v1b_test.json and eval/bodhan_flex_test.json

- eval/indic_conformer_test.json and runs/turbo_soup_v1b/best_model

- The training and validation manifests, epoch selection records and original baseline_review.html if available.

### Reproduction checks

Match all 833 IDs once each and 19,125 cleaned Roman words. Under the common word cap, Turbo has 4,390 substitutions, 528 deletions and 977 insertions. Flex has 8,355, 1,393 and 558 respectively. Before that cap Turbo had 1,022 insertions and 31.06% WER. Explain every difference, including the single looping output.

> If files are missing, keep the original scores labelled historical. Record fresh runs separately. Never infer the 833 IDs by taking the first rows of a larger list.

## Build trustworthy references

*  PHASES 1-2     /     MONTHS 1-5*

> Use the recordings to settle disputed words. Keep model outputs hidden until the independent transcripts and acceptable variants are locked.

### Phase 1  /  Run the pilot audit

- Sample. Include the 105 original IndicVoices validation clips plus 195 of the remaining 728. Stratify by speaker, duration, language mixing and available region. Weight estimates back to the 833 clips when reporting population results.

- Listen. Collect 600 independent first passes for the 300 clips. Preserve both originals, timestamps, uncertainty and adjudication reasons. Compare Turbo, Flex and Kili in randomised blind pairings. Keep ties, both-wrong and unclear responses distinct.

- Check the rule. Review all 124 flagged spoken-to-written pairs plus unflagged controls from both systems. Deduplicate overlapping clips. Keep this targeted audit separate from the representative sample. Check “venum / venam” and “office / officer” for false matches.

- Decide. Report reference changes, errors by type, agreement, cost and recording-group uncertainty. If labels are unreliable, refine the guide and recalibrate. If the apparent lead disappears, investigate spelling and conversion before expanding training.

### Phase 2  /  Build the corpus and reserve final tests

| Planning target | What must be verified |
|---|---|
| 80-150 h training pool | Record rights, provenance, recording conditions and exclusions. Stage expansion after the pilot. |
| 20-30 h matched core | A subset of the pool. Prepare paired labels for identical audio. Test one hour across every training path before scaling. |
| About 5 h validation | Select settings and checkpoints here. Recheck a random 10% of training labels and all flagged inconsistencies. |
| 8-10 h in-domain test | Reserve new speakers and sessions. Double-transcribe and adjudicate every test clip. |
| 8-10 h external test | Use a separate consented source of spontaneous speech. Keep complete conversation groups together. This is the primary evaluation. |

> These hours are planning targets. Use pilot power estimates to finalise sample sizes. Lock both tests, permissions, exclusions and reference versions with the custodian.

## Check data and build the pipeline

*  ENGINEERING     /     BEFORE MODEL FITTING*

> Keep a record for each clip from source to score. An API credential gives access to a service. The permissions for the recordings determine what can be processed there.

### Source and split audit

- For each source record consent, training, external processing, evaluation, derived text, audio sharing, model release, retention and withdrawal decisions separately. Isolate uncertain uses. Keep API keys, audio, identities, private links and raw transcripts outside Git.

- Reconcile the 428,239 screened Tamil records, 8,484 shortlisted candidates and actual usable files. Report missing, corrupt, unclear and clipped records. Keep pilot speech training (4,343 initial clips) separate from the 4,341 training pairs in the text study.

- Group connected speakers, sessions, recordings and overlapping excerpts. Check hashes, near-duplicate audio and repeated prompts. Review possible collisions. Resolve podcast identities or isolate the source. Check source-model exposure separately.

- Describe duration, speaking rate, audio quality, microphone type, vocabulary, English cues, switch density and region. Sample keyword misses and include Tamil-only and borrowed-word controls. District alone cannot establish dialect.

### Implementation and validation

| Component | Test before use |
|---|---|
| Manifest builder | Use PRD §3.5 fields. Reject missing pair members, duplicate IDs, unauthorised uses, draft-only final references and split conflicts. |
| Reviewer tools | Test independent audio-first entry, pause and resume, immutable originals, adjudication, hidden answer keys, balanced order and a second task for paired comparison. |
| Prediction pipeline | Simulate timeout, empty response and mismatched ID. Check the denominator, raw output, failure reason, rule version and exclusion log. |
| Scoring and statistics | Check hand-calculated alignments and approved alternatives, linked spans, identical systems, ties and zero counts. Test the meaning-changing examples in PRD §6.3. |

> Use pilot timings, variation, ties, reviewer disagreement and speaker clustering to simulate at least 80% power, preferably 90%. Agree the smallest useful gain and meaning-error margin with the language team before testing. Save the dated plan and deviations.

## Run five matched Whisper systems

*  PHASE 3     /     MONTHS 4-6*

> Use the same audio and change the transcript target or the point where conversion happens. That is how the study separates the two explanations for a gain.

### Prepare each training example

S is the spoken Tamil-script transcript with English preserved. F changes only an eligible spoken form into its written counterpart, with the changed span and reason logged. H is an independent Roman transcript from audio. H-alt contains listener-approved alternatives. C is a fixed mixed-script-to-Roman converter.

For example, “naan inniku veetla irundhu work panren da” includes a spoken locative, an English verb and a conversational particle. Changing “veetla” to “veettil” tests register. Dropping “da” also changes wording and would confound that example.

| Run | Training target | Inference and purpose |
|---|---|---|
| A-formal | F | Recognise written-form mixed script, then apply C. Compare with A-spoken. |
| A-spoken | S | Recognise spoken mixed script, then apply C. This is the main two-stage comparator. |
| B-formal | C(F) | Output Roman text directly. Compare with B-auto to measure the written-form effect. |
| B-auto | C(S) | Output Roman text directly. Compare with A-spoken to isolate when conversion happens. |
| B-faithful | H | Output Roman text directly. Compare with B-auto for label preparation and A-spoken for overall utility. |

### Keep the comparison fair

- Match training. Pin Turbo weights, eligible IDs, audio order, updates, augmentation, LoRA modules, optimiser, validation rule, decoding and tuning budget. Use three shared seeds, proposed as 17, 42 and 73. Save each run and a fixed-step comparison.

- Validate conversion. Run C on human S without recognition. Check English stems, names, numbers, suffixes and punctuation. Apply a second converter to the same A outputs. For a matched sensitivity run, regenerate B-auto labels and retrain using that converter.

- Preserve evidence. Keep native, converted and cleaned outputs, cap triggers, failures, reference version, hashes and cost. Select checkpoints on validation in a common Roman scoring view. Count failed utterances as empty hypotheses.

> Approve the development table only when another reviewer can regenerate every row from the matched clip list and saved predictions.

## Test the training method

*  PHASE 4     /     MONTHS 5-8*

> First establish a reproducible baseline. Change one component at a time, then test whether the combined method adds value.

| Variant | Run on the same eligible audio and validate the following |
|---|---|
| B0 | Ordinary supervised training against H. Reuse B-faithful only if the trainer, data, settings and checkpoint rule are identical. |
| B1 | Sample one approved H or H-alt per clip per epoch. Additional spellings must not increase how often the audio is seen. |
| B2 | Add a preference penalty when an incorrect transcript scores too close to the faithful one. Use human-checked pairs from training audio only. |
| B3 | Combine B1 and B2. Compare against both components and B0 with equal tuning budgets and a compute-matched control where needed. |

### Implement and test the trainer

Port the reference loss in training_objective.py to differentiable PyTorch operations. Exclude padding and decoder prompts. Use mean token log probabilities, the margin and weight in PRD §5. Check zero-weight loss and gradient parity, ranking direction, duplicate variants, missing pairs and extreme inputs on tiny fixtures.

Include confirmed errors in formalisation, translation, deletion, person, negation and quantities. Include formal speech that should remain formal. Hold out word families, check length bias and record rejected examples. Choose one extension on validation before final testing. Preserve the original B-faithful comparison.

### Additional Whisper ablations for the paper

- Compare LoRA with full fine-tuning on the same feasible checkpoint and data. If a smaller model is necessary, label its results separately. Untuned Turbo is a separate reference.

- Compare SpecAugment on and off while holding everything else fixed. Vary data quantity using nested speaker-balanced subsets at 1, 5, 10 and 20 hours, then 50 and 100 if available.

- Isolate data source at equal hours where possible. Contrast automatic conversion, machine audio drafts, human correction and independent human transcription on a fixed subset.

> Budget for 15 core fits plus 9 extension fits if B0 is reused. The resulting 24 exclude tuning, other ablations, cross-validation, sensitivity runs and inference. Price these after the one-hour trial. Record actual GPU hours, API charges, storage and reviewer time separately.

## Evaluate on unseen speech

*  PHASE 5     /     MONTHS 7-10*

> Freeze models, scoring, seed choice, sample size, exclusions and decision thresholds before opening the new tests. Run the registered primary analysis once.

### Primary outcome

Ask blinded listeners which Roman transcript better preserves the recording, B-faithful or A-spoken. Randomise order. Score B wins as 1, A wins as 0 and both tie categories as 0.5. Separate equally faithful from both wrong. Exclude unjudgeable cases under the frozen rule and report their frequency. Also report absolute correctness.

Average judges within clips, clips within independent speaker or conversation groups, then groups. Apply sampling weights where needed. Use 10,000 paired group bootstrap draws for 95% intervals. Preserve pairs and ratings. Assess listener uncertainty separately.

> Claim superiority only if the lower preference limit exceeds 0.50, the gain meets the agreed practical threshold and the upper bound for added meaning errors stays below the agreed margin. A nonsignificant result alone cannot establish equivalence.

### Secondary evidence

- Benchmarks. Run untuned Turbo, Flex Roman, Flex mixed plus C, Parakeet Tamil Kili plus C and IndicConformer. Report native results separately. Compare Roman scores only with identical references, coverage and conversion rules where needed.

- Paired tests. Compare Turbo and Flex on identical utterances. Report strict word and character errors, approved-variant WER, spelling and cap sensitivity, absolute and relative differences, 95% intervals, three-seed variation and Holm-adjusted secondary tests.

- Speech cross-validation. On development material, assign connected speaker, session and recording groups to five folds. Retrain the selected Whisper recipe five times with inner validation. Fit learned preprocessing within each training fold. Pool out-of-fold edits. Keep both final tests untouched.

- Explainability. Mask short time windows around words, compare matched control windows and vary mask width. Track token score changes, transcript edits and counterexamples. Report sensitivity rather than claiming to reveal the model’s reasoning.

- Transfer. Replicate the key contrast on Whisper Small. Report counts by domain, region, phone or microphone, noise and switching. Preselect examples where either system loses. Report the switch, suffix, meaning and unsupported-word outcomes defined in PRD §6.

## Build the paper and release

*  PHASE 6     /     MONTHS 10-12*

> Finish when an independent reader can rebuild the primary result and trace each claim to its data, reference version, code and checkpoint.

### Required exhibits from PRD §10

| Exhibit | Evidence to include |
|---|---|
| Figures 1 and 2 | Trace the same audio through both systems. Show where script changes. Diagram the data sources, exclusions, split checks and final counts. |
| Tables 1 and 2 | Compare previous work by script, label source, external domain and listener evidence. Show all five systems, human-input conversion control and external baselines. |
| Table 3 | Report B0-B3 results, seed variation, time and compute. Include the LoRA, augmentation and data ablations in the main paper or supplement. |
| Figures 3 and 4 | Plot listener preferences with uncertainty, agreement with automatic scores, learning curves and cross-domain results with speaker counts. |
| Table 4 | Give eligible counts for formalisation, meaning, switches, suffixes, deletions and insertions. Include failures and examples favouring the two-stage system. |

### Final review and sign-off

- Rebuild every main table on a second machine. Retrain one representative configuration from scratch. Record differences, including failed runs and unexpected results.

- Update the PRD and implementation notes. Link each claim to a frozen table and run ID. Separate historical results, exploratory work and confirmatory evidence in the abstract and conclusion. Check the strongest alternative explanation.

- Check each citation against the original. Verify the institution’s index, category and ranking year before selecting a Q1 venue. The PRD suggests IEEE Transactions on Audio, Speech and Language Processing. The pilot draft targets Speech Communication. Venue choice remains open.

- Complete ethics, consent, compensation, funding, interests, author roles, AI-use disclosure and availability statements. Obtain independent speech-science, statistical and reproducibility reviews and all authors’ approval before submission.

> Return a versioned paper, figures and supplement, a reviewed GitHub release, access instructions for restricted materials, a redacted results ledger and the completed trackers. Keep the private evaluation archive separate.

## Question, materials and methods

*  PAPER CHECKLIST     /     ITEMS 01-13*

> Draft means the pilot paper addresses the topic. Partial means more evidence is needed. Open means the analysis is missing. Verify every row against the final study.

| Checklist item | Pilot | Evidence needed to close the item |
|---|---|---|
| 01  Background/Problem Statement | Draft | Explain the conflict between word matching and preserving colloquial speech. Give a Tamil-English example with a gloss. |
| 02  Motivation | Draft | Describe who needs a Roman transcript and what is lost when a suffix, English word or negative disappears. |
| 03  Research Gap | Draft | Identify what previous work leaves unresolved about script, label preparation and audio fidelity. |
| 04  Novelty | Draft | Check prior art. Claim only the controlled result and evaluation contribution supported by final evidence. |
| 05  Key Contributions | Draft | Tie each contribution to an experiment, figure, dataset or software release. Separate plans from results. |
| 06  Critical Analysis | Draft | Build a verified literature matrix with data, scripts, controls, human evaluation and limitations. |
| 07  Details of Dataset | Draft | List sources, rights, hours, speakers, domains, exclusions, split checks and annotation quality by partition. |
| 08  Data Availability | Partial | Document permissions by material. Provide a deposit link or, where restricted, reasons and a permitted access route. |
| 09  EDA/Feature Engineering | Draft | Show selection flow, duration, audio quality, language cues, regional coverage and acoustic feature settings. |
| 10  Performance Metrics | Draft | Define listener preference, WER, CER and each category denominator. Freeze scoring, tie and failure rules. |
| 11  Architecture Diagram/Workflow Diagram | Draft | Draw both pipelines on identical audio and show how each target is prepared. Include the training and test split. |
| 12  Mathematical Implementation | Draft | Specify LoRA, token loss, preference scoring, margins, variant matching and group aggregation. Check equations against code. |
| 13  Algorithms | Draft | Give reproducible steps for matched training, conversion, variant sampling, evaluation and checkpoint selection. |

## Results and discussion

*  PAPER CHECKLIST     /     ITEMS 14-25*

> The nine highlighted priorities are items 8, 15, 16, 18 and 20-24. Track the named owner, evidence file and review date in Paper_checklist.csv.

| Checklist item | Pilot | Evidence needed to close the item |
|---|---|---|
| 14  Environmental Setup | Draft | Record GPU type, memory, software, model revisions, seeds, precision, decoding parameters and run logs. |
| 15  Code Availability (GitHub) | Partial | Publish approved code with environment lock, safe fixtures, run commands and a release tag. Verify on a clean checkout. |
| 16  Qualitative Analysis | Partial | Compare blinded outputs to adjudicated transcripts. Show representative wins, ties and failures with permission. |
| 17  Quantitative Analysis | Draft | Give counts and denominators, mean and seed variation, paired differences and intervals for all main systems. |
| 18  Ablation Study | Partial | Run matched Whisper ablations for LoRA, SpecAugment and training data plus B0-B3. Separate converter experiments. |
| 19  Error Analysis | Draft | Audit flagged and unflagged cases. Report insertions, omissions, register, meaning, switches and suffix errors. |
| 20  Statistical Significance | Partial | Run paired Whisper-Flex analysis and the primary listener comparison. Report effects, intervals and secondary corrections. |
| 21  Explainable AI | Open | Run controlled audio-window masking on the studied Whisper model. Show aligned examples, control windows and limitations. |
| 22  Cross fold validation | Partial | Retrain Whisper across five speaker-group folds. Supply fold assignments, zero-overlap checks and pooled predictions. |
| 23  State-of the Art Methods Comparison | Partial | Compare Flex in both modes, Kili and IndicConformer under compatible scoring. Refresh competitive models before submission. |
| 24  Pretrained model results | Partial | Run untuned Turbo on identical audio. Document prompts and conversion. Keep native-script and Roman scores separate. |
| 25  Computational Cost/Complexity | Draft | Report GPU hours, memory, trainable parameters, latency, real-time factor, annotation time and actual costs by run. |

> Keep the separate PRD submission checks in section 10. A completed template or a training script alone cannot establish a result.
