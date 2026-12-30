# Active Roadmap & Technical Debt

Last checked against the docs: 2026-12-30. Full plan: `docs/Tanglish_ASR_Research_PRD.md`.
First ten days, step by step: `output/handover/Tanglish_ASR_Handover.md`.

## Backlog

| # | Task | Priority | Status |
|---|---|---|---|
| 1 | Recover exact pilot inputs: test split, per-clip predictions, adapter, logs, checksums | P0 | Open. On K Prem's Mac, `private_outputs/` has only the IndicVoices data; look on the `tanglish-asr` Modal volume and the training machine |
| 2 | Two listeners transcribe the 300-clip sample | P0 | Blocked: needs permission to share the audio, and people |
| 3 | Confirm ethics review, consent and rights for every source, podcast above all | P0 | Open; blocks submission |
| 4 | Report a spelling-aware score beside strict WER for v4 | P1 | Open |
| 5 | Score v1b on the 404-clip podcast test, to see what the podcast hours gained | P1 | Open; needs GPU |
| 6 | Score untuned large-v3-turbo on the 833 clips | P1 | Open; needs GPU |
| 7 | Build new locked tests: 8-10 h in-domain, 8-10 h external | P1 | Not started |
| 8 | Choose the journal: PRD says IEEE TASLP, the draft package targets Speech Communication | P1 | User's decision |
| 9 | Five matched training arms, three seeds | P2 | Wait for 2 |

Submission is on hold (`output/journal/speech_communication/Author_review.md`).

## Known Tech Debt

- Converter `rules-v1` is not fit for the cascade comparison: 64.1% WER from IndicVoices' Tamil transcripts.
- Not built: torch preference loss and trainer, second converter, near-duplicate audio detection, power simulation.
- Test-set drafting model was never recorded. Do not guess it.

- `README.md` setup installs the lock file, then runs the tests: 3 test files error there because transformers is missing.

### Stale docs (the code or a newer doc wins)

- `README.md` opening says small only, "no LoRA". Turbo with LoRA is the current best line of work.
- `docs/whisper_finetune_results.md` says decoding blocks repeats. The scorer only has a length cap.
- `docs/paper_handoff.md` Part B is older than its own Part A, which lists the corrections.
- `Data/README.md` (uncommitted edit) names an IndicVoices folder that is not under `private_outputs/`; `README.md` has the right name.
