# EleSpotter

Mobile app that identifies electronic components on a photo. A vision-language model (Gemini)
finds the components, their type, value and mounting technology; for THT resistors with colour
bands the value is read by a small neural network from the colour profile along the resistor body.
Engineering thesis, Wrocław University of Science and Technology.

## Repository

| Path | Contents |
|---|---|
| `backend/` | FastAPI server: `/identify` endpoint, VLM query and parsing (`vlm.py`), processing pipeline |
| `backend/bands/` | band reading: colour profile (`features.py`), network inference (`band_net.py`), colour code (`color_code.py`), warnings (`guardrails.py`) |
| `backend/models/` | trained network (`band_net.onnx`) and its parameters (`band_net.json`) |
| `frontend/` | Flutter app (tested on the Android emulator) |
| `training/` | network training (`train.py`, `model.py`) and evaluation (`evaluate.py`, `emulator_cv.py`) |
| `training/runs/` | configuration of the final model and its current results (see `training/runs/README.md`) |
| `testing/` | unit tests |

The barrettotte photo set, the own board photos and the data derived from them (Gemini answers,
hand-marked band positions) are in the repository, so the network can be trained and evaluated on them
from a fresh clone. The "Resistor Dataset" is not (see [Training data](#training-data)).

Comments starting with `Praca:` point to the thesis sections (number and title) that describe the
code below them. They were generated with Claude Code (Anthropic) and checked by the author.

## Server

```
python -m venv venv
venv\Scripts\pip install -r requirements.txt
```

Create `.env` with `GEMINI_API_KEY=...` (https://aistudio.google.com/apikey), then:

```
venv\Scripts\python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

API documentation: http://127.0.0.1:8000/docs

## Mobile app

See [frontend/README.md](frontend/README.md).

## Tests

```
venv\Scripts\pip install -r training/requirements.txt
venv\Scripts\python -m pytest testing
```

With the barrettotte data from the repository all tests pass except the one that checks the
"Resistor Dataset" sample (skipped while `datasets/ozcan/` is missing).

## Training

`training/` contains the code that feeds the network, trains it and evaluates it:

| File | Purpose |
|---|---|
| `datasets.py` | photo sets, labels and the train / val / test split |
| `vlm_cache.py` | Gemini answers for the training photos: one query per photo, read back by training and evaluation |
| `crops.py` | crops of the banded resistors cut from the photos along the cached answers |
| `profiles.py` | colour profiles of the labelled resistors (network input), cached banks |
| `augment.py` | random distortions of a resistor before its profile is taken |
| `positions.py` | per-column training targets from the marked band positions (`band_positions/`) |
| `model.py` | BandNet and the loss functions |
| `train.py` | two-stage training, export to `backend/models/` |
| `search.py` | hyper-parameter search |
| `evaluate.py`, `emulator_cv.py` | evaluation through the app's reading code; grouped cross-validation on board photos |
| `calibrate.py` | warning thresholds of the exported model |
| `runs/` | configuration of the final model (`frames.json`) and its current results; `runs/README.md` lists which files are current |

From a fresh clone (barrettotte photos and board photos, no Gemini queries):

```
venv\Scripts\pip install -r training/requirements.txt
venv\Scripts\python training/crops.py
venv\Scripts\python training/train.py --config training/runs/frames.json --export --model-dir training/runs/models/barrettotte
venv\Scripts\python training/evaluate.py --split test --model-dir training/runs/models/barrettotte
```

Without `--model-dir` the export replaces the model of the app in `backend/models/`. The final model of the
thesis was trained on all three photo sets, so a model trained without the "Resistor Dataset" differs from it.
`training/evaluate.py --split emulator` and `training/emulator_cv.py --config training/runs/frames.json`
evaluate on the board photos.

## Training data

| Photo set | In the repository | Where it goes |
|---|---|---|
| Kaggle "Resistors", https://www.kaggle.com/datasets/barrettotte/resistors (MIT) | photos, Gemini answers, band positions | `datasets/barrettotte-mikroskop/`, `training/vlm_cache/gemini-3.8-flash_LOW/archive/`, `training/band_positions/archive.json` |
| Kaggle "Resistor Dataset", https://www.kaggle.com/datasets/eralpozcan/resistor-dataset | nothing: the licence covers the database only and the authors keep the rights to the photos, so they may not be redistributed | `datasets/ozcan/` |
| own photos of boards (23 photos, 57 resistors) | photos, labels, Gemini answers, band positions | `datasets/emulator/` with `emulator_labels.csv`, `training/vlm_cache/gemini-3.8-flash_LOW/emulator/`, `training/band_positions/emulator.json` |

To add the "Resistor Dataset":

1. Download the whole set from Kaggle and unpack it into `datasets/ozcan/` (one folder per value, e.g. `100R_1-4W`).
   `datasets.py` draws the photos used (34 per folder) and splits them into train / val / test by itself.
2. Send every drawn photo to Gemini, one query per photo: model `gemini-3.8-flash`, thinking level `LOW`,
   default media resolution, temperature 0, the prompt `PROMPT` of `backend/vlm.py` (version `v3-lines`).
   This is what `venv\Scripts\python training/vlm_cache.py --source ozcan` does (needs `GEMINI_API_KEY` in `.env`;
   the queries are paid). The answers are saved in `training/vlm_cache/gemini-3.8-flash_LOW/ozcan/`.
3. Cut the resistor crops: `venv\Scripts\python training/crops.py` (writes `training/crops/index.json`).
4. Mark every resistor in `training/band_positions/ozcan.json`, one entry per crop key of `index.json`
   (`ozcan/<folder>/<file>#<detection>`):
   ```
   "ozcan/100R_1-4W/100R_1-4W_(43).jpg#0": {
     "status": "ok",                     // or "bad_axis" (wrong Gemini axis), "unclear" (bands not readable)
     "axis": [[38.0, 33.0], [80.0, 42.0]],  // the axis of this crop in index.json, copied exactly
     "reversed": false,                  // true if the code is read from the axis end
     "bands": [{"colour": "brown", "start": 0.0969, "end": 0.2}, ...]
   }
   ```
   `bands` lists every band in order from the axis start; `start` and `end` are the band edges as fractions of
   the axis (0 = axis start, 1 = axis end); colours are `black brown red orange yellow green blue violet gray
   white gold silver`. For this set the marked colours are the only colour label (the folder gives the value).
5. Train as above; the "Resistor Dataset" is used automatically once its marks exist.

