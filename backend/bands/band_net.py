"""Band NN inference (ONNX) and greedy decoding (Graves et al. 2006; Pai 2026, p. 149).
Used by reader.py, training/evaluate.py, training/calibrate.py."""
# Praca: pkt 4.4.1 „Uruchamianie modelu w środowisku produkcyjnym”; podrozdz. 5.9 „Eksport i wdrożenie modelu”

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from backend.bands.features import ProfileParams

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
BLANK = 0


@dataclass
class Band:
    colour: str
    start: int      # first column
    end: int        # last column (incl.)
    prob: float     # peak prob. in the run


# Praca: pkt 4.4.2 „Złożenie wyjścia sieci w paski”
def greedy_decode(log_probs: np.ndarray, classes: tuple[str, ...]) -> list[Band]:
    """Log-probs -> bands (argmax per column, runs merged, blank dropped). Used in reader.py and train.py."""
    best = log_probs.argmax(axis=1)
    probs = np.exp(log_probs)
    bands, t = [], 0
    while t < len(best):
        k, u = best[t], t
        while u + 1 < len(best) and best[u + 1] == k:
            u += 1
        if k != BLANK:
            bands.append(Band(classes[k - 1], t, u, float(probs[t:u + 1, k].max())))
        t = u + 1
    return bands


class BandNetModel:
    """Exported NN with its profile params and thresholds. Used in reader.py, evaluate.py, calibrate.py."""

    def __init__(self, model_dir: Path = MODEL_DIR):
        import onnxruntime as ort

        self.meta = json.loads((model_dir / "band_net.json").read_text(encoding="utf-8"))
        self.classes = tuple(self.meta["classes"])
        self.profile_params = ProfileParams(**self.meta["profile"])
        self.thresholds = self.meta.get("thresholds", {})
        self._session = ort.InferenceSession(str(model_dir / "band_net.onnx"), providers=["CPUExecutionProvider"])

    def log_probs(self, profiles: np.ndarray) -> np.ndarray:
        """Profile(s) -> per-column log-probs. Used in reader.py."""
        single = profiles.ndim == 2
        batch = profiles[None] if single else profiles
        out = self._session.run(None, {"profile": batch.astype(np.float32)})[0]
        return out[0] if single else out


@lru_cache(maxsize=1)
def get_model() -> BandNetModel:
    return BandNetModel()
