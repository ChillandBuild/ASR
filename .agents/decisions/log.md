# Historical Decisions

One line per settled decision, newest first. "Rejected" is what we chose against.
This repo is PUBLIC: no transcript text, speaker details, keys or private links in here.

## Decisions

| Date | Decision | Why | Rejected / replaced | Source |
|---|---|---|---|---|
| 2026-12-30 | Do not argue that two-stage systems formalise speech | The suffix rule flags 124 changes for Flex but 0 for Kili + converter | Presenting formalisation as a result of having two stages | `docs/phase0_report.md` |
| 2026-12-30 | Flex alone is too weak a comparator; include Kili + converter | It beats Flex by 12.8 points | Flex as the only two-stage baseline | PRD "Implementation status" |
| 2026-12-30 | One plan only: the PRD. Finished or competing docs removed | Several plans disagreed with each other | Keeping old guides, the run sheet, the November plan and the Soup evaluation in `docs/` | All in git at commit 28778cf; the Eight Stage prompt was never committed and is in `~/Documents/ASR_archive/docs/` on K Prem's Mac |
| 2026-12-27 | Paper question: does the model gain from writing Roman text directly, from better training transcripts, or from both? A tie is publishable. | The pilot cannot separate the two causes | "Beat existing systems", any "first" or broad-superiority claim | `docs/Tanglish_ASR_Research_PRD.md` |
| 2026-12-27 | Primary outcome = blind listener preference on new external audio | All current references are machine drafts | WER on the 833 clips as the headline | same, section 6.1 |
| 2026-12-27 | The 833-clip test is now development data only | Exposed, and never checked by a person | Using it for final claims | same, section 3.1 |
| 2026-12-27 | Validate independently first; defer large-scale training | Need to know which errors are real | Scaling GPU training now | same, "Current decision" |
| 2026-12-19 | Dropped the vasista22 whisper-tamil-large-v2 baseline | Not recorded | Scoring it as a fifth baseline | `docs/paper_handoff.md` A7 |
| 2026-12-18 | Spelling-tolerant WER: forgive a word swap at edit similarity >= 0.8; insertions and deletions always count | Roman Tamil has no single spelling | difflib as headline: it forgives veetla/veetil, which is a formalisation | `docs/paper_handoff.md` A4 |
| 2026-12-17 | Large model: whisper-large-v3-turbo, LoRA r32 through Soup, SpecAugment on | See `docs/whisper_finetune_results.md` | Full fine-tuning at that size | `README.md` Soup section |
| 2026-12-10 | Keep our own trainer for whisper-small | Soup lacks SpecAugment, best-epoch-by-WER and capped decoding | Moving small to Soup | Soup evaluation, section 10 (removed 2026-12-30, read with `git show 28778cf:docs/soup_evaluation.md`) |
| 2026-12-07 | whisper-small, full fine-tune, conv front-end frozen | Changing output script is a large behaviour change | LoRA for small; tiny and base as main models | same Soup evaluation |
| 2026-11-30 | Do not train on IndicVoices' own Tamil transcripts | Auto-romanised text differed widely from the audio-based drafts | Using them as targets | `docs/paper_handoff.md` |
| 2026-11-24 | Annotation standard: write what is audible, in Roman letters. Never translate, summarise or formalise | This is the point of the project | Tidy, "correct" Tamil | `docs/roman_tanglish_annotation_policy.md` |
| 2026-11-24 | Fresh start: October pilot archived outside the repo | Clean repo for collaborators; consent for old recordings is undocumented | Carrying old data forward | commit e8df083 |

Superseded: the 0.8 tolerance rule was called "final" on 12-18. The PRD (12-27, section 6.3) reopened it because it
forgives venum/venam (want / don't want) and office/officer. Treat it as provisional.

## Results index

Agreement with **machine drafts**, not confirmed accuracy. 833 clips, 1.98 h, 315 speakers, 19,125 words.

| Model | WER | CER | Full report |
|---|---:|---:|---|
| Turbo v4 (37.5 h of training audio) | 30.1% | 11.2% | `docs/turbo_soup_v4_results.md` |
| Turbo v1b (16.4 h) | 30.8% | 11.7% | same |
| Small + SpecAugment | 36.4% | 14.5% | `docs/whisper_finetune_results.md` |
| Kili + `rules-v1` converter (external) | 41.1% | 14.8% | `docs/phase0_report.md` |
| Bodhan Flex, romanised (external) | 53.9% | 16.3% | `docs/turbo_soup_v4_results.md` |
| Untuned Turbo, as written | 100.5% | 92.3% | `docs/phase0_report.md` |

- v4 minus v1b is -0.7 points, 95% interval -1.5 to +0.04. **Do not write that v4 is better.**
- v1b appears as 31.1% and 30.8%. Same model: 30.8% uses the common word cap of ceil(6 x seconds) + 10. Say which one.
- The Small row uses the older token cap only, so it is not scored exactly like the rows around it.

## Migration Index

No database in this project. Data splits are versioned by folder name (`finetune_data_v2`, `finetune_data_v4`).
