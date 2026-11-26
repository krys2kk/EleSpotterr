"""
Random distortions applied to a resistor crop before its profile is extracted.

Each one imitates something seen on real photos: the vision model's axis being off along or
across the body, a reversed reading direction, a colour cast (the green board reflecting on the
body, white balance), exposure, defocus, sensor noise, and - most important for photos of whole
boards - a resistor that is only 40-150 px long.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np

Point = tuple[float, float]


@dataclass(frozen=True)
class AugParams:
    endpoint_jitter: float = 0.10  # each end moves along the axis by up to this * length
    normal_jitter: float = 0.05    # each end moves across the axis by up to this * length
    flip: float = 0.5              # probability of swapping the axis ends
    gain: float = 0.12             # per-channel RGB gain 1 +- gain (colour cast)
    brightness: float = 0.30       # global gain 1 +- brightness
    blur_sigma: float = 1.5        # max Gaussian blur sigma in px, applied with p = 0.4
    small: float = 0.4             # probability of shrinking the resistor to 40-150 px
    noise: float = 4.0             # max Gaussian noise std, RGB units

    def to_dict(self) -> dict:
        return asdict(self)


def augment(image: np.ndarray, start: Point, end: Point, rng: np.random.Generator,
            p: AugParams) -> tuple[np.ndarray, Point, Point, float]:
    """
    (image, new axis start, new axis end, scale): a point (x, y) of the input crop is at
    (x * scale, y * scale) in the returned image (scale = 1 unless the resistor was shrunk).
    """
    img = image.astype(np.float32)
    length = math.dist(start, end)
    scale = 1.0

    if rng.random() < p.small and length > 40:
        target = rng.uniform(40, 150)
        if target < length:
            s = target / length
            # cv2.resize is the counterpart of cvResize
            # (Ewaryst Rafajłowicz, Wojciech Rafajłowicz and Andrzej Rusiecki. Algorytmy przetwarzania
            # obrazów i wstęp do pracy z biblioteką OpenCV. Wrocław: Oficyna Wydawnicza Politechniki
            # Wrocławskiej, 2009, p. 61)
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

    ux, uy = (end[0] - start[0]) / length, (end[1] - start[1]) / length  # unit vector along the axis
    nx, ny = -uy, ux                                                      # and across it

    def jitter(pt: Point) -> Point:
        a = rng.uniform(-p.endpoint_jitter, p.endpoint_jitter) * length
        b = rng.uniform(-p.normal_jitter, p.normal_jitter) * length
        return pt[0] + a * ux + b * nx, pt[1] + a * uy + b * ny

    start, end = jitter(start), jitter(end)
    if rng.random() < p.flip:
        start, end = end, start
    return img, start, end, scale
