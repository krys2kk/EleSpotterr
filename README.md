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
| `training/` | data preparation, training (`train.py`, `model.py`), evaluation (`evaluate.py`, `emulator_cv.py`) |
| `training/runs/` | configuration of the final model and its latest results |
| `testing/` | unit tests |

Datasets and data derived from the photos (VLM answers, labels, hand-marked band positions) are not
in the repository.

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

Tests that read the datasets need them in `datasets/` (see below).

## Training

Data (not included):

- `datasets/barrettotte-mikroskop/` - Kaggle "Resistors", https://www.kaggle.com/datasets/barrettotte/resistors (MIT)
- `datasets/ozcan/` - Kaggle "Resistor Dataset", https://www.kaggle.com/datasets/eralpozcan/resistor-dataset
  (ODbL database, photos (c) the authors - do not redistribute)
- `training/data/emulator/` and `training/emulator_labels.csv` - own photos of boards and their labels
- `training/band_positions.json` - hand-marked band positions

Steps:

```
venv\Scripts\python training/vlm_cache.py                   # VLM answers for every photo (paid API, cached)
venv\Scripts\python training/crops.py                       # resistor crops
venv\Scripts\python training/train.py --config training/runs/frames.json --export
venv\Scripts\python training/evaluate.py --split val        # also --source ozcan, --split emulator
venv\Scripts\python training/emulator_cv.py --config training/runs/frames.json
```

`--export` writes the model and the calibrated warning thresholds to `backend/models/`.
