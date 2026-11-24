"""
Read a banded THT resistor given the body axis from the vision model:

    profile along the axis (features) -> band network (band_net) -> colour code (color_code)
    + classical guardrails (guardrails)

In the terms of the production pipeline of R. Avila, I. Ahmad (Architektura systemów AI, Helion
2026, ch. 5, pp. 109-112): data transformation, model execution, result.

Used by the API (backend/pipeline.py) and by training/evaluate.py, so evaluation measures
exactly what the app does.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from backend.bands import guardrails
from backend.bands.band_net import BandNetModel, get_model, greedy_decode
from backend.bands.color_code import Reading, choose_direction
from backend.bands.features import profile

Point = tuple[float, float]


@dataclass
class BandResult:
    reading: Optional[Reading]
    confidence: float
    geometry: guardrails.Geometry
    warnings: list[str] = field(default_factory=list)


def read(image_rgb: np.ndarray, axis_start: Point, axis_end: Point, model: Optional[BandNetModel] = None) -> BandResult:
    model = model or get_model()
    bands = greedy_decode(model.log_probs(profile(image_rgb, axis_start, axis_end, model.profile_params)), model.classes)
    reading = choose_direction([b.colour for b in bands], vlm_direction_is_forward=True,
                               centres=[(b.start + b.end) / 2 for b in bands])
    confidence = min((b.prob for b in bands), default=0.0) if reading else 0.0

    geometry = guardrails.measure(image_rgb, axis_start, axis_end,
                                  model.thresholds.get("body_ratio", guardrails.DEFAULT_THRESHOLDS["body_ratio"]))
    return BandResult(reading, confidence, geometry, guardrails.warnings(geometry, confidence, model.thresholds))
