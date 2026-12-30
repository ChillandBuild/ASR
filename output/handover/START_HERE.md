# Start here

**For a Git checkout**, open the [handover plan](Tanglish_ASR_Handover.md), [paper checklist](Paper_checklist.csv) and [experiment tracker](Experiment_tracker.csv). The [research PRD](../../docs/Tanglish_ASR_Research_PRD.md) and [conversion supplement](../journal/speech_communication/supplement/README.md) are in the repository. References below to the PDF and Pilot/ folder apply to the separately shared ZIP.

The plan records the original Turbo v1b comparison. Also check the [newer Turbo v4 report](../../docs/turbo_soup_v4_results.md) before scheduling repeat runs. Keep its results separate from the original pilot. Both used machine-drafted references.

Please take ownership of the full Roman Tanglish Whisper study through the final paper. Use the training data, approved computing resources and services available on your side. Arrange independent bilingual review. The first milestone is a verified pilot and a plan for the 300-clip listening audit. Wait for that audit before scaling GPU training.

## Order of work

1. Read Tanglish_ASR_Handover.pdf, especially pages 1-3. The editable Markdown copy has the same plan. The complete specification is in docs/Tanglish_ASR_Research_PRD.md. The schedule is the PRD’s planning estimate of 9-12 months with overlapping phases. Adjust it after measuring annotation and training throughput.
2. Use your existing [ASR checkout](https://github.com/ChillandBuild/ASR) with authorised access. The reference commit is `feffb259c90e93d4fcf77f6be50c390ec3947651`. Record which revision you actually use. Reconcile newer work before changing anything. The original PRD uses links relative to the repository. Open those source paths in your checkout. This package is a planning and evidence bundle, not a copy of the full repository.
3. Check the files below before commissioning new runs. Record any missing material in the experiment tracker. Review permissions before external processing. Keep local credentials and private speech files on your own authorised system.
4. Open Paper_checklist.csv and Experiment_tracker.csv in a spreadsheet app. Retain the original status columns. Add named owners, dates, current status and evidence links. Duplicate an experiment row for each actual seed, fold or configuration. Freeze the agreed study design in a dated copy before scoring new tests.
5. Update the working PRD after each phase. Label historical, synthetic, exploratory and final evidence separately. Send a short weekly summary of completed tasks, actual costs, failed runs, open decisions and the next milestone. Use pseudonymous run IDs and aggregate counts.

## First local verification

From the project root, activate the existing Python 3.11 research environment. For the commands below, set the module path in your shell. No cloud job is required to rescore stored predictions.

PowerShell

```powershell
$env:PYTHONPATH = "src"
```

macOS or Linux

```sh
export PYTHONPATH=src
```

Then run these checks.

```sh
git rev-parse HEAD
git status --short
python -m unittest discover -s tests
python -m tanglish_asr.study --help
python -m tanglish_asr.score_baselines --help
```

Locate the original test.jsonl, test_candidates.csv, turbo_soup_v1b_test.json and bodhan_flex_test.json. Check the recorded model and split fingerprints. Turbo's merged split may have different audio paths. Compare clip IDs, durations, speaker IDs, reference strings and audio hashes. Verify 833 unique aligned clips and 19,125 cleaned words before using the common score. Preserve the original files.

After confirming the exact paths, use a fresh output name and run the following single command. The scorer writes JSON and Markdown and may overwrite an existing output with the same name.

```sh
python -m tanglish_asr.score_baselines --split private_outputs/finetune_data_v2/test.jsonl --candidates "private_outputs/Indic Voices/test_candidates.csv" --roman turbo=private_outputs/eval/turbo_soup_v1b_test.json --roman flex=private_outputs/eval/bodhan_flex_test.json --out private_outputs/eval/handover_001/roman_comparison
```

Save a discrepancy report against page 2. The original comparison cannot support a causal claim. Both systems can write Roman text directly. If the exact pilot inputs cannot be recovered, record which part is missing and establish a new versioned development baseline. Never silently replace the original 833 clips or mix repeated listening tasks with new independent tests.

## Files to use

- docs/ contains the unmodified research PRD, annotation policy and historical training report. Treat historical commands as records of previous experiments. Later PRD decisions take priority.
- references/ contains the project bibliography. Recheck the original sources and search for newer baselines before freezing the paper.
- Pilot/ contains the previous editable manuscript, reading PDF and text-conversion supplement. They provide a starting point. The supplement’s five-fold results refer to text conversion only.
- The original 25 checklist rows appear verbatim in the CSV. Their status refers to the pilot manuscript. The priority rows are 8, 15, 16, 18 and 20 through 24. Review every row again against the new study.
- The release must also meet the eight PRD requirements in section 10. Keep the human ratings, new test labels, personal details, private text, API keys and restricted audio out of any public release.

## What to return after the first ten working days

A reconciled pilot table or itemised discrepancy report, access and rights summary, the sampling design, reviewer assignments and calibration results, the 20-clip pipeline reports, observed cost and timing estimates, and the proposed date for the pilot decision. Report missing evidence explicitly. Carry on with independent tasks that do not depend on it.
