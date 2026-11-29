"""
Thresholds stored with the exported model (backend/models/band_net.json -> "thresholds"), chosen on
the validation split (without the resistors flagged as a bad axis or unclear) through the production path: the exported ONNX model, the full original
photos and backend.bands.reader, exactly as the app runs them.

    python training/calibrate.py          # recalibrate backend/models without re-training

- low_confidence: below it a reading is more often wrong than right;
- body_ratio: typical length / diameter of a body photographed from above (R0 of the tilt check);
- min_sharpness: the 2nd percentile of sharpness over the validation resistors of both datasets the
  network is trained on (barrettotte-mikroskop and ozcan). Sharpness is measured on the body resampled
  to 160 px, so the small ozcan bodies (median axis 63 px) are enlarged and score far lower than the
  microscope photos; with both in the sample only photos blurrier than almost all training photos are
  flagged. low_confidence and body_ratio stay on the barrettotte-mikroskop resistors.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.bands import guardrails  # noqa: E402
from backend.bands.band_net import MODEL_DIR, BandNetModel  # noqa: E402
from training.evaluate import evaluate_item  # noqa: E402
from training.profiles import labelled_items  # noqa: E402


def low_confidence_threshold(conf: np.ndarray, correct: np.ndarray, default: float = 0.5) -> float:
    """Largest t such that readings with confidence < t are correct less than half of the time."""
    best = None
    for t in np.unique(np.round(conf, 3)):
        below = conf < t
        if below.sum() >= 3 and correct[below].mean() < 0.5:
            best = float(t)
    return best if best is not None else default


def calibrate(model_dir: Path = MODEL_DIR) -> dict:
    """Compute the thresholds for the model in `model_dir` and write them into its band_net.json."""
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
