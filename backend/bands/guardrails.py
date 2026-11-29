"""
Classical checks that say when a band reading may be inaccurate. They never change the reading,
they only add a warning for the user. R. Avila and I. Ahmad call such mechanisms guardrails
("barierki ochronne": quality control of the input data, ways of handling unexpected errors;
Architektura systemów AI, Helion 2026, ch. 1, p. 17).

- size: the body is shorter than MIN_AXIS_PX pixels along its axis in the original photo;
- viewing angle: a resistor photographed at an angle looks shorter relative to its diameter.
  With R = length / diameter and R0 the typical ratio of a body seen from above (calibrated on
  datasets/barrettotte-mikroskop/), the tilt is about arccos(R / R0). Rotation around the long axis does not change R,
  so that kind of tilt is not detected;
- sharpness: variance of the Laplacian of the body, normalised by its contrast;
- confidence: the network's weakest band is below a threshold chosen on validation data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from backend.bands.features import straighten

MIN_AXIS_PX = 150
MAX_TILT_DEG = 45.0
DEFAULT_THRESHOLDS = {"low_confidence": 0.5, "body_ratio": 2.6, "min_sharpness": 0.0}


@dataclass
class Geometry:
    axis_px: float
    diameter_px: Optional[float]
    tilt_deg: Optional[float]
    sharpness: float


def body_diameter(image_rgb: np.ndarray, start, end) -> Optional[float]:
    """
    Body diameter across the axis, or None when the body edge cannot be found.

    Bands wrap around the body, so within the body every column has nearly the same colour across
    the axis; outside it the background differs. A row belongs to the body while its distance to
    the colour on the axis (per column, median over the middle half of the body) stays small.
    """
    length = math.dist(start, end)
    half = int(0.5 * length) + 2
    strip = straighten(image_rgb, start, end, half).astype(np.float32) / 255.0
    luv = cv2.cvtColor(strip, cv2.COLOR_RGB2Luv)
    luv[..., 0] *= 0.3  # shading across the cylinder changes lightness more than colour
    cols = slice(int(0.25 * luv.shape[1]), max(int(0.75 * luv.shape[1]), int(0.25 * luv.shape[1]) + 1))
    centre = np.median(luv[half - 1:half + 2, cols], axis=0)
    row_dist = np.median(np.linalg.norm(luv[:, cols] - centre, axis=2), axis=1)
    threshold = max(8.0, 0.5 * float(np.percentile(row_dist, 90)))
    top = half
    while top > 0 and row_dist[top - 1] < threshold:
        top -= 1
    bottom = half
    while bottom < len(row_dist) - 1 and row_dist[bottom + 1] < threshold:
        bottom += 1
    if top == 0 or bottom == len(row_dist) - 1:
        return None  # body colour reaches the strip edge: background too similar to tell
    diameter = float(bottom - top + 1)
    return diameter if 0.1 * length <= diameter <= 0.9 * length else None


SHARPNESS_LENGTH = 160  # px: the body is resampled to this length, so the measure does not depend on resolution


def sharpness(image_rgb: np.ndarray, start, end) -> float:
    """Variance of the Laplacian of the body, at a fixed scale, normalised by the body's contrast."""
    length = math.dist(start, end)
    ribbon = straighten(image_rgb, start, end, max(2, int(0.15 * length)))
    scale = SHARPNESS_LENGTH / max(1.0, length)
    # cv2.resize is the counterpart of cvResize
    # (Ewaryst Rafajłowicz, Wojciech Rafajłowicz and Andrzej Rusiecki. Algorytmy przetwarzania obrazów i
    # wstęp do pracy z biblioteką OpenCV. Wrocław: Oficyna Wydawnicza Politechniki Wrocławskiej, 2009,
    # p. 61)
    ribbon = cv2.resize(ribbon, None, fx=scale, fy=scale,
                        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    gray = cv2.cvtColor(ribbon, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var() / (gray.var() + 1.0))


def measure(image_rgb: np.ndarray, start, end, body_ratio: float) -> Geometry:
    length = math.dist(start, end)
    diameter = body_diameter(image_rgb, start, end)
    tilt = None
    if diameter:
        tilt = math.degrees(math.acos(min(1.0, (length / diameter) / body_ratio)))
    return Geometry(length, diameter, tilt, sharpness(image_rgb, start, end))


def warnings(geometry: Geometry, confidence: float, thresholds: dict) -> list[str]:
    t = {**DEFAULT_THRESHOLDS, **thresholds}
    out = []
    if geometry.axis_px < MIN_AXIS_PX:
        out.append(f"rezystor ma na zdjęciu tylko {geometry.axis_px:.0f} px długości (zalecane co najmniej "
                   f"{MIN_AXIS_PX} px) — zrób zdjęcie z bliższej odległości")
    if geometry.tilt_deg is not None and geometry.tilt_deg > MAX_TILT_DEG:
        out.append(f"rezystor sfotografowany pod dużym kątem (ok. {geometry.tilt_deg:.0f}°) — fotografuj go z góry")
    if geometry.sharpness < t["min_sharpness"]:
        out.append("zdjęcie rezystora jest nieostre")
    if confidence < t["low_confidence"]:
        out.append("odczyt kolorów pasków jest niepewny")
    return out
