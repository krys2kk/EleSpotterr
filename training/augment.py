"""
Random crop distortions before profiling, each mimicking real photos: VLM axis off, reversed direction,
colour cast / white balance, exposure, blur, noise, and a 40-150 px resistor (board photos).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np

Point = tuple[float, float]


@dataclass(frozen=True)
class AugParams:
    endpoint_jitter: float = 0.10  # max shift of each end along the axis (* length)
    normal_jitter: float = 0.05    # max shift across the axis (* length)
    flip: float = 0.5              # prob. of swapping the ends
    gain: float = 0.12             # RGB gain 1 +- gain per channel (colour cast)
    brightness: float = 0.30       # global gain 1 +- brightness
    blur_sigma: float = 1.5        # max blur sigma, px (prob. 0.4)
    small: float = 0.4             # prob. of shrinking to 40-150 px
    noise: float = 4.0             # max noise std, RGB units

    def to_dict(self) -> dict:
        return asdict(self)


def augment(image: np.ndarray, start: Point, end: Point, rng: np.random.Generator,
            p: AugParams) -> tuple[np.ndarray, Point, Point, float]:
    """-> (img, new start, new end, scale); input point (x, y) is at (x, y) * scale in the output."""
    img = image.astype(np.float32)
    length = math.dist(start, end)
    scale = 1.0

    if rng.random() < p.small and length > 40:
        target = rng.uniform(40, 150)
        if target < length:
            s = target / length
            # cv2.resize = cvResize (Rafajłowicz 2009, p. 61; see backend/bands/features.py)
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            start, end, length = (start[0] * s, start[1] * s), (end[0] * s, end[1] * s), target
            scale = s
    if rng.random() < 0.4 and p.blur_sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, p.blur_sigma))

    img *= rng.uniform(1 - p.brightness, 1 + p.brightness)
    img *= rng.uniform(1 - p.gain, 1 + p.gain, size=3)
    if p.noise > 0:
        img += rng.normal(0, rng.uniform(0, p.noise), size=img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)

    ux, uy = (end[0] - start[0]) / length, (end[1] - start[1]) / length  # unit vector along
    nx, ny = -uy, ux                                                      # and across

    def jitter(pt: Point) -> Point:
        a = rng.uniform(-p.endpoint_jitter, p.endpoint_jitter) * length
        b = rng.uniform(-p.normal_jitter, p.normal_jitter) * length
        return pt[0] + a * ux + b * nx, pt[1] + a * uy + b * ny

    start, end = jitter(start), jitter(end)
    if rng.random() < p.flip:
        start, end = end, start
    return img, start, end, scale
