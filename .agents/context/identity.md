# Identity, Conventions & Code Style

## Who is working on this
A small team sharing one public GitHub repo, on macOS and Windows. Commands in `README.md` for training are PowerShell;
setup commands are macOS/Linux. Personal working-style preferences belong in each person's own global agent settings, not here.

## Reporting results
- Say "agreement with machine drafts" until a person has checked the references. No "accuracy", no "first", no "best in the field".
- Every WER needs: model run name, which clips, how many, and which word cap.
- Do not call a difference real when its interval includes zero.
- Report "cleaned" scores (lower case, punctuation removed) as the main number, and say so.
- A shareable result goes in `docs/<topic>_results.md`. Raw outputs stay in `private_outputs/`.

## Code style
- New code in `src/` needs a test in `tests/`, using `unittest`.
- Branch per topic, never work on `main` directly. Commit messages say what changed and why. See `CONTRIBUTING.md`.
- Costs money or sends audio off the machine (Modal, hosted ASR APIs): get the project owner's explicit yes first.
