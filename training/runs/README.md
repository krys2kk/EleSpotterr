# Training runs

## Current results: final model of 2026-12-05

These files belong to the model in `backend/models/` (trained 2026-12-05, config `frames.json`:
250 + 60 epochs, seed 1). The numbers below are the ones reported in the thesis.

| File | What it is | Value correct (network) |
|---|---|---|
| `frames.json` | config of the final model | |
| `train_history.json` | per-epoch validation metrics (stage 1: 250 epochs, stage 2: 60) | |
| `eval_val.md` / `.json` | validation, barrettotte (125 resistors) | **99.2 %** |
| `eval_val_ozcan.md` / `.json` | validation, Resistor Dataset (74) | **95.9 %** |
| `eval_test.md` / `.json` | test, barrettotte (504) | **96.8 %** |
| `eval_test_ozcan.md` / `.json` | test, Resistor Dataset (285) | **94.0 %** |
| `eval_old127.md` / `.json` | 126-photo subset of the barrettotte test split | **96.8 %** |
| `eval_emulator.md` / `.json` | board photos (57), seen in stage 2, so not a fair test | 56.1 % |
| `emulator_cv.md` / `.json` | board photos, models that did not see them: w/o board photos 21/57, cross-validation 21/57 | **36.8 %** |
| `search_frames.jsonl` | hyper-parameter search for this model (`search.py --frames`, thesis 5.7) | |

## Older files, not the current model

| File | What it is |
|---|---|
| `search.jsonl`, `best.json` | earlier hyper-parameter search with the CTC loss, barrettotte only |
| `models/ozcan_only*/` | experiment: network trained on the Resistor Dataset only (thesis 6.2) | 
