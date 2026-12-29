# Research PRD: what is implemented

Status on 29 December 2026 against *Beyond Romanisation*, PRD 1.0. All code is standard-library Python
in `src/tanglish_asr/`, works on stored files and trains no model. Run tests with `src` on `PYTHONPATH`.

| PRD | Module | What it does |
|---|---|---|
| §3.2, §3.5 | `data_contract.py` | Required fields, duplicate keys, consent by split, locked human references, cross-split speaker/recording/session/hash collisions |
| §3.3 | `training_objective.parallel_labels` | S, F, C(S), C(F) from recorded spoken-to-written changes |
| §3.4 | `listening.py` | Randomised two-system comparison, leak check for transcription sheets, annotator disagreement |
| §4.1 | `translit.py` | Rule-based Tamil-to-Roman converter `rules-v1` |
| §5 | `training_objective.py` | Variant sampling, pair checks, pairwise loss (values only) |
| §6.1, §6.4 | `stats.py` | Speaker bootstrap, listener preference, decision rule, percent agreement, Krippendorff alpha, Holm, zero-count bound |
| §6.2 | `variants.py`, `faithful_metrics.py` | Variant-aware WER, outcomes per human-marked span |
| §8 | `study.py` | Commands: `convert`, `compare`, `predictions`, `audit`, `agreement`, `tasks` |

## Converter result: not fit for the cascade comparison yet

833 development clips, against machine-drafted Roman references:

| Input | WER | CER |
|---|---:|---:|
| Turbo v1b (direct Roman), for scale | 30.8% | |
| IndicVoices' own Tamil transcript, then `rules-v1` | 64.1% | 22.7% |
| IndicConformer output, then `rules-v1` | 73.5% | 26.2% |

Even with IndicVoices' transcript as input, most words do not match the drafts. Visible causes are English
words written in Tamil letters (`பப்ளிக்` becomes `paplik`, not `public`) and spelling conventions.
How much each cause contributes has not been measured. **Do not read the gap as evidence that direct
generation beats a cascade.** A fair Approach A needs mixed-script labels that keep English in Roman
letters, or a converter that restores it.

## Not implemented

- **Needs people:** independent transcripts, adjudication, listener ratings, linguist review of the
  converter, variant lists, span labels, consent records, new locked test sets.
- **Needs data that does not exist:** spoken and formal Tamil-script labels, preference pairs.
- **Needs GPU time or a decision to spend it:** the five matched arms, three seeds, B0-B3 training,
  Kili, untuned Turbo and Flex mixed-script runs, scale and architecture studies.
- **Not built:** a torch version of the preference loss and its trainer (torch is not installed
  locally), a second converter, near-duplicate audio detection, the sampling-power simulation,
  run manifests filled from the past runs, the manuscript and citation library.
