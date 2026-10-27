"""
Read a banded THT resistor given the body axis from the vision model:

    profile along the axis (features) -> band network (band_net) -> colour code (color_code)
    + classical guardrails (guardrails)

Used by the API (backend/ai_service.py) and by training/evaluate.py, so evaluation measures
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
    spans: list[tuple[str, Point, Point]] = field(default_factory=list)  # colour, band start/end in pixels


def _column_to_point(column: float, start: Point, end: Point, extend: float, columns: int) -> Point:
    """Profile column -> image point (the profile covers the axis lengthened by `extend` at both ends)."""
    t = (column + 0.5) / columns * (1 + 2 * extend) - extend
    return start[0] + t * (end[0] - start[0]), start[1] + t * (end[1] - start[1])


def read(image_rgb: np.ndarray, axis_start: Point, axis_end: Point, model: Optional[BandNetModel] = None) -> BandResult:
    model = model or get_model()
    params = model.profile_params
    bands = greedy_decode(model.log_probs(profile(image_rgb, axis_start, axis_end, params)), model.classes)
    reading = choose_direction([b.colour for b in bands], vlm_direction_is_forward=True,
                               centres=[(b.start + b.end) / 2 for b in bands])
    confidence = min((b.prob for b in bands), default=0.0) if reading else 0.0

    geometry = guardrails.measure(image_rgb, axis_start, axis_end,
                                  model.thresholds.get("body_ratio", guardrails.DEFAULT_THRESHOLDS["body_ratio"]))
    spans = [(b.colour,
              _column_to_point(b.start - 0.5, axis_start, axis_end, params.extend, params.length),
              _column_to_point(b.end + 0.5, axis_start, axis_end, params.extend, params.length)) for b in bands]
    return BandResult(reading, confidence, geometry, guardrails.warnings(geometry, confidence, model.thresholds), spans)
