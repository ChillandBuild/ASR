# Phase 1 pilot protocol: independent 300-clip listening audit

> **DRAFT. NOT APPROVED. Do not send audio to anyone on the strength of this document.**
> No listening has been done and there are no Phase 1 results. Items marked **(proposal)** are suggestions that
> nobody has agreed yet.

| Approval | Name | Signature | Date |
|---|---|---|---|
| Project owner | | | |
| Language lead | | | |

Version 0.1. Plan: [research PRD](Tanglish_ASR_Research_PRD.md) section 7, Phase 1, and sections 3.2-3.5 and 6.
Instructions for listeners: [listener guide](phase1_listener_guide.md).

## 1. Purpose

All current scores compare systems with machine-drafted transcripts. This pilot asks:

1. How far are those drafts, and each system, from what people hear?
2. Do two listeners agree well enough for the task to separate systems?
3. Do the suffix changes flagged by a text rule match the audio?
4. What tie rate, disagreement and time per task should the next study plan for?

This is a development pilot on exposed clips. It cannot be declared confirmatory afterwards (PRD 6.4).

## 2. Before anything starts

Every row must be settled and recorded. None of them is settled now.

| Prerequisite | Status |
|---|---|
| Written permission from the project owner to share the audio with each listener | Open |
| Licence and terms of the audio source checked for this use. IndicVoices' Hugging Face page lists CC BY 4.0 at the pinned revision (seen 2027-01-02). Access is gated: the owner checks the terms accepted there, and the source of the 30 practice clips | Open |
| Ethics or institutional review: whether it is needed, and its outcome | Open |
| Listener consent, compensation, and the right to stop or skip | Open |
| How files are sent, stored and deleted, and who can access them | Open |
| This protocol approved and dated | Open |
| The frozen selection file (section 3) found or rebuilt, and checked | Open |

## 3. Sample and weights

The pool is 833 development clips from 315 speaker IDs. The PRD design is **all 105 clips from IndicVoices' own
validation split, plus 195 sampled from the other 728**, stratified by speaker, duration, switching and available
region.

`experiments/make_listener_pack.py` does not draw this sample. It copies the clips already listed in
`private_outputs/faithful_asr/pilot_v1/review/annotator_A.csv`, and the code that made that list is not in the
repository. Before sending the packs, confirm from the machine that holds them that the list follows the design,
and write the **selection file** used by the analysis:

| Column | Meaning |
|---|---|
| `item` | The item ID in the main pack |
| `clip_id` | The clip ID in the 833-clip test split |
| `inclusion_probability` | The chance this clip had of being selected, above 0 and at most 1 |

- Each clip gets weight `1 / inclusion_probability`. The 105 validation clips have probability 1.
- If the 195 were a simple random draw, each has probability 195/728. With strata, each stratum has its own value.
  Use the values from the actual draw. Do not assume them.
- The weights of the 300 clips should add up to about 833. The score report prints the sum.
- If the probabilities cannot be recovered, report the results as describing these 300 clips only, or draw a new
  sample with a recorded design before any listening.

## 4. People and blinding

| Role | Who | Must not see |
|---|---|---|
| Listeners A and B | Two Tamil-English speakers | Drafts, model outputs, clip IDs, each other's work |
| Adjudicator | A third person, ideally a Tamil linguist | Model outputs and system names |
| Comparison judges | Preferably new people **(proposal: two judges)** | System names, scores, the key files |
| Custodian | One person who holds the keys and selection file | (does not rate) |

Order matters. Transcription comes first, then adjudication and **locking** of references, then comparison. The
suffix sheet shows draft words, so a person does it only after finishing their own transcription. If one person has
two roles, record it.

## 5. Transcription and adjudication

1. **Practice:** 30 clips from our validation split, one per speaker, none in the audit. The language lead reviews
   the practice files with both listeners. Guide changes are written down and versioned before the main task.
2. **Main task:** each listener transcribes all 300 clips alone, giving 600 first-pass transcripts. They may work in
   several sessions and return the downloaded CSV.
3. **Check:** the custodian runs the `agreement` command (section 10). It refuses missing, duplicate or unknown
   items and changed columns, and it writes `adjudication.csv`.
4. **Adjudication:** the adjudicator gets that sheet and the audio. It lists every clip where the two transcripts
   differ after cleaning, either listener ticked "unclear" or typed `[unclear]`, or either left it blank. Both originals stay in it and
   must not be edited. For other clips, listener A's text is the reference.
5. **Lock:** after the language lead's check **(proposal)**, record the file's SHA-256. No model output is opened
   against these references before this point.

6. **Category labels:** after the lock, the adjudicator marks words in all kept transcripts, not only the disputed
   ones: English, suffix, negation, person, name, number, particle. The `labels` command writes the sheet. One
   labeller gives no agreement figure for the labels **(proposal: a second person labels 30 clips)**.

## 6. Blinded comparison of three systems

Systems: **Turbo**, **Flex** (Romanised) and **Kili + `rules-v1`**. All three pairs are compared **(proposal)**.
Turbo is **v1b**, the version the suffix audit uses (chosen 2027-01-02, confirmed by approving this protocol).

- Convert Kili's mixed script first with `python -m tanglish_asr.study convert`.
- Build one folder per pair with `python -m tanglish_asr.study tasks`, using the selection file as `--subset`.
- **Use a different `--seed` for each pair.** With the same seed (the default is 11), all pairs get the same clip
  order and the same A/B sides, which lets a judge work out which system is which.
- The key does not record system names. The custodian writes down which file was `--a` and which `--b`.
- Judges see cleaned text (lower case, no punctuation, word cap applied) and answer `A`, `B`, `equal`,
  `both_wrong` or `unjudgeable`. The question is which matches what was actually said.

Blinding is not complete: spelling habits may let a judge recognise a system, and the same clip returns in each
pair. Use different judges per pair, or randomise the pair order and record it **(proposal)**.

## 7. Suffix audit (separate)

All 124 flagged pairs and 124 unflagged controls (62 per system, Turbo v1b and Flex), 198 clips, of which 70 are
also in the main audit. Two people fill separate copies of `words.csv` **(proposal: the two listeners, after their
transcription)**. This sample is deliberately enriched. **It is never combined with the 300 clips and gives no rate
for the 833.** Controls taken from substitutions do not measure errors the scorer marked as correct.
The built pack does not include the false-positive probes of PRD 6.3 that the Phase 1 plan asks for.

## 8. Measures

Main scores use cleaned text (lower case, punctuation removed) and the 6 words/s + 10 cap, and every report names
the system file, the clips and their number.

| Measure | How |
|---|---|
| Completeness | Items returned, blank, excluded with reasons |
| Inter-listener WER and CER | Both directions, because the denominator differs; weighted with an interval after adjudication |
| Categorical agreement | Percent and Krippendorff's alpha, with label counts: the "unclear" tick, comparison choice, suffix `heard` and `same_meaning` |
| System WER and CER | Against adjudicated references; weighted, with a speaker interval; unweighted sample counts beside them |
| System differences | Every pair, paired, weighted, speakers resampled |
| Draft against adjudicated | Share of clips changed, WER and CER |
| Category accuracy | Share of marked words kept, changed or deleted, per system (`categories`). Sample counts, unweighted, no interval |
| Comparison | Wins 1, both tie types 0.5, `equal` and `both_wrong` counted separately, `unjudgeable` left out of the score and its rate reported |
| Suffix audit | Per system and kind: draft form heard, system form heard, both, neither, unclear, listeners disagree |
| Time | Listener minutes from `seconds_spent` (a pause counts as 60 s at most) |

**Not collected by the current sheets**, although the PRD asks for them: separate meaning, wording, formality and
editing-effort ratings, tense and switch-point labels, speaker voice IDs, and time per comparison or adjudication. Decide before starting whether
to add them.

## 9. Analysis plan

- Intervals: 95%, 10,000 bootstrap draws over speaker IDs, seed 42.
- Weighted figures estimate the 833 clips. The bootstrap ignores the strata and the finite population, so treat the
  intervals as approximate. They cover speaker sampling, not listener choice or training seed.
- Preference is reported two ways: weighted over clips (estimates the 833), and speaker-equal and unweighted as in
  PRD 6.1 (describes this sample). **Proposal:** the weighted figure is the headline.
- No difference is called real if its interval includes zero (0.50 for preference).
- All pilot comparisons are exploratory. No multiplicity correction is applied **(proposal)**.
- Put pilot tie rates and judge agreement into `experiments/simulate_listener_power.py` in place of its assumed
  values. Within-speaker correlation needs a separate estimate that no command produces yet.

## 10. Exclusions and commands

Exclusion rules **(proposal)**:

- A listener skipped the clip, or it has only one first pass.
- The adjudicator cannot produce a complete transcript (`[unclear]` remains, or cut or overlapping speech makes it
  unusable). The sheet needs `exclude=yes` and a reason.
- Nothing is excluded because a system did badly or because listeners disagreed.

Every exclusion is counted and listed with its reason. An empty or failed system output stays in and scores as
deletions. Dropping clips changes what the weights represent: report the count and do not claim the full 833.

```sh
D=private_outputs/faithful_asr/pilot_v1/analysis
P=experiments/phase1_audit.py
python $P agreement --a listener_A_main.csv --b listener_B_main.csv --key selection.csv --out $D/first_pass
python $P score --a listener_A_main.csv --b listener_B_main.csv --adjudication adjudication_filled.csv \
    --key selection.csv --split test.jsonl --system turbo=T.json --system flex=F.json --system kili=K.json \
    --out $D/score.json
python $P labels --a listener_A_main.csv --b listener_B_main.csv --adjudication adjudication_filled.csv \
    --out $D/labels.csv
python $P categories --labels labels_filled.csv --a listener_A_main.csv --b listener_B_main.csv \
    --adjudication adjudication_filled.csv --key selection.csv --split test.jsonl \
    --system turbo=T.json --system flex=F.json --system kili=K.json --out $D/categories.json
python $P compare --judge j1=j1.csv --judge j2=j2.csv --comparison-key key_turbo_flex.csv --key selection.csv \
    --split test.jsonl --first turbo --second flex --out $D/turbo_flex.json
python $P suffix --a words_A.csv --b words_B.csv --key suffix_key.csv --out $D/suffix.json
```

Outputs contain transcripts. They stay in `private_outputs/` and are never committed.

## 11. Go or revise

The PRD exit is: a pilot report and a decision. The rules below are **proposals**. Set the numbers before opening
any returned file.

| Question | Go if **(proposal)** | Otherwise |
|---|---|---|
| Can listeners do the task? | Inter-listener WER is clearly below every system's WER against the adjudicated references, and alpha for the comparison choice is at least 0.80 | Revise the guide, recalibrate on development clips. Do not drop hard cases |
| Are clips judgeable? | Unjudgeable rate at most 10% | Find the cause (audio, cuts, overlap) first |
| Does Turbo's lead hold? | Its weighted WER difference against each other system has an interval below zero and preference above 0.50 | Check label conventions and conversion before scaling |
| Is a tie acceptable? | Yes, if the task can tell good from bad output | Redesign the task |

The 0.80 value is the PRD's proposed gate for common categorical labels (3.4). It has not been agreed, and alpha can
be very low or undefined when one label dominates.

## 12. Decisions needed from people

1. Permission to share the audio, and under what terms; ethics and consent.
2. Who the listeners, adjudicator, language lead, judges and custodian are; pay and deadlines.
3. The real selection list and inclusion probabilities (section 3).
4. Numbers: **words as heard** (chosen 2027-01-02, confirmed by approving this protocol). Annotation policy rule 5 now says so for listening
   tasks. A system that writes digits is then charged word errors: report number errors separately, and accept the
   digit form in the `number` label (`two hundred | 200`).
5. Endings: `office-ku` is cleaned to `office ku`, which does not match `officeku`. Accept as is, or list variants.
6. Turbo: **v1b** (chosen 2027-01-02, confirmed by approving this protocol).
7. Number of judges, and whether all three pairs are judged by everyone.
8. Whether the fields still missing in section 8 are needed.
9. Every **(proposal)** above, and the thresholds in section 11.
