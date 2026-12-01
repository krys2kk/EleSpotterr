"""
Band NN inference (ONNX) + greedy decoding: argmax per column, merge runs, drop blank; run = band.
Best-path CTC decoding (Graves et al., ICML 2006, https://www.cs.toronto.edu/~graves/icml_2006.pdf);
greedy decoding is enough for short outputs (S. Pai, Projektowanie aplikacji LLM, Helion 2026, p. 149).
"""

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


def greedy_decode(log_probs: np.ndarray, classes: tuple[str, ...]) -> list[Band]:
    """(T, 1 + classes) log-probs -> bands in profile order."""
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
    """Exported NN + its profile params and thresholds."""

    def __init__(self, model_dir: Path = MODEL_DIR):
        import onnxruntime as ort

        self.meta = json.loads((model_dir / "band_net.json").read_text(encoding="utf-8"))
        self.classes = tuple(self.meta["classes"])
        self.profile_params = ProfileParams(**self.meta["profile"])
        self.thresholds = self.meta.get("thresholds", {})
        self._session = ort.InferenceSession(str(model_dir / "band_net.onnx"), providers=["CPUExecutionProvider"])

    def log_probs(self, profiles: np.ndarray) -> np.ndarray:
        """(3, T) or (batch, 3, T) -> (T, classes) or (batch, T, classes)."""
        single = profiles.ndim == 2
        batch = profiles[None] if single else profiles
        out = self._session.run(None, {"profile": batch.astype(np.float32)})[0]
        return out[0] if single else out


@lru_cache(maxsize=1)
def get_model() -> BandNetModel:
    return BandNetModel()
