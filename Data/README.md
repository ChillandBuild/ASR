# Data/

This folder is for recordings you add to the ASR pipeline. **Nothing in this folder except this README is committed to git.** The current IndicVoices audio and clip lists are under `private_outputs/indicvoices_tanglish_2026-11-25/` on the project machine.

## Expected layout

```
Data/
├── speaker01_take01.mp3     # one audio stream per file
├── speaker01_take01.docx    # matching transcript (Roman-script Tanglish)
├── speaker02_take01.mp3
└── speaker02_take01.docx
```

- Each recording needs an entry in a config file (see `configs/example.json`).
- Recording IDs: letters, numbers, `_` or `-` only (e.g. `speaker01_take01`).
- Transcription rules: `docs/roman_tanglish_annotation_policy.md`.
