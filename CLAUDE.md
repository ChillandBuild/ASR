# Tanglish ASR

Research project: speech recognition for Tamil-English code-mixed speech, written in Roman letters exactly as spoken,
aiming at a journal paper. Python 3.11, Whisper models, training on Modal.

**This GitHub repo is public.** Never commit audio, transcripts, speaker details, keys or anything from `private_outputs/`.

## How to Work Efficiently (low context, the default)
- The brain is **queried, not loaded**. Never read the whole `.agents/` tree or whole docs "to get context."
- Lookup order: (1) the ONE `.agents/` file below that matches the task, (2) at most 2-3 targeted reads or greps, (3) full-file reads last.
- If a note and the code disagree, the code wins. Say so, and fix the note.

## Agent Routing Instructions

| Read this | When |
|---|---|
| `.agents/context/identity.md` | Writing code, docs or results: style and reporting rules |
| `.agents/context/stack-and-rules.md` | Touching splits, scoring, training, Modal or paid APIs; finding where something lives |
| `.agents/context/subsystem-notes.md` | Editing one subsystem: its traps, and why it is built that way |
| `.agents/decisions/log.md` | "Why did we...?", which result is current, what was rejected |
| `.agents/projects/active-backlog.md` | What is next, what is blocked, which docs are stale |

Deep sources, only when the files above point there: `docs/Tanglish_ASR_Research_PRD.md` (plan),
`docs/turbo_soup_v4_results.md` (newest results), `docs/roman_tanglish_annotation_policy.md` (transcription rules).

## Commands
- Tests: `.venv/bin/python -m unittest discover -s tests`
- End of session: `make second-brain-close`
- Git hooks, once per clone: `lefthook install`
