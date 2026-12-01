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
| `training/runs/` | configuration of the final model and its latest results |
| `testing/` | unit tests |

Datasets, data derived from the photos (VLM answers, labels, hand-marked band positions) and the
scripts that prepare them are not in the repository.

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

Tests of the training code need the data and preparation scripts that are kept outside the repository.

## Training

`training/` contains only the code that feeds the network, trains it and evaluates it:

| File | Purpose |
|---|---|
| `datasets.py` | photo sets, labels and the train / val / test split |
| `profiles.py` | colour profiles of the labelled resistors (network input), cached banks |
| `augment.py` | random distortions of a resistor before its profile is taken |
| `positions.py` | per-column training targets from the marked band positions |
| `model.py` | BandNet and the loss functions |
| `train.py` | two-stage training, export to `backend/models/` |
| `search.py` | hyper-parameter search |
| `evaluate.py`, `emulator_cv.py` | evaluation through the app's reading code; grouped cross-validation on board photos |
| `calibrate.py` | warning thresholds of the exported model |
| `runs/` | configuration of the final model (`frames.json`) and its latest results |

The data and the scripts that prepare it (photos, VLM answers, resistor crops, band marks and labels)
are not in the repository, so training cannot be run from a fresh clone. Photo sets used:

- Kaggle "Resistors", https://www.kaggle.com/datasets/barrettotte/resistors (MIT)
- Kaggle "Resistor Dataset", https://www.kaggle.com/datasets/eralpozcan/resistor-dataset
  (ODbL database, photos (c) the authors - do not redistribute)
- own photos of boards

```
venv\Scripts\python training/train.py --config training/runs/frames.json --export
venv\Scripts\python training/evaluate.py --split val        # also --source ozcan, --split emulator
venv\Scripts\python training/emulator_cv.py --config training/runs/frames.json
```
