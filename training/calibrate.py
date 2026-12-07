"""Warning thresholds from validation, written to band_net.json. Used by train.py --export and emulator_cv.py."""
# Praca: podrozdz. 5.8 „Kalibracja progów”

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.bands import guardrails
from backend.bands.band_net import MODEL_DIR, BandNetModel
from training.evaluate import evaluate_item
from training.profiles import labelled_items


def low_confidence_threshold(conf: np.ndarray, correct: np.ndarray, default: float = 0.5) -> float:
    """Largest confidence with < 50 % correct readings below it. Used in calibrate."""
    best = None
    for t in np.unique(np.round(conf, 3)):
        below = conf < t
        if below.sum() >= 3 and correct[below].mean() < 0.5:
            best = float(t)
    return best if best is not None else default


def calibrate(model_dir: Path = MODEL_DIR) -> dict:
    """Computes and saves the thresholds of a model. Used in train.py and emulator_cv.py."""
    model = BandNetModel(model_dir)
    images: dict = {}
    val = [it for it in labelled_items()
           if it.split == "val" and it.record.source in ("archive", "ozcan") and it.detected and not it.flagged]
    both = [(it.record.source, evaluate_item(it, model, images)) for it in val]
    rows = [r for source, r in both if source == "archive"]
    conf = np.array([r["confidence"] for r in rows])
    correct = np.array([r["net_ok"] for r in rows])
    ratios = [r["axis_px"] / r["diameter_px"] for r in rows if r.get("diameter_px")]
    sharp = [r["sharpness"] for _, r in both if r.get("sharpness") is not None]
    thresholds = {
        "low_confidence": low_confidence_threshold(conf, correct),
        "body_ratio": float(np.median(ratios)) if ratios else guardrails.DEFAULT_THRESHOLDS["body_ratio"],
        "min_sharpness": float(np.percentile(sharp, 2)) if sharp else 0.0,
        "n_ratio": len(ratios), "n_sharpness": len(sharp),
    }
    meta_path = model_dir / "band_net.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["thresholds"] = thresholds
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return thresholds


if __name__ == "__main__":
    print(calibrate())
