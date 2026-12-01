"""
Colour profile along the body axis (shared by training and backend):
ribbon around the axis -> unsharp mask -> L*u*v* -> median across -> fixed n of columns
-> channels (L*/median L*, u*/100, v*/100).

Projection onto the long axis as in HiRes (AlHamidi et al., 2026, https://arxiv.org/abs/2606.30179).
L*u*v*: https://docs.opencv.org/4.x/de/d25/imgproc_color_conversions.html
C API names (cvResize etc.) from E. Rafajłowicz, W. Rafajłowicz, A. Rusiecki, Algorytmy przetwarzania
obrazów i wstęp do pracy z biblioteką OpenCV, Oficyna Wydawnicza PWr, 2009 ("Rafajłowicz 2009" below).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np

Point = tuple[float, float]


@dataclass(frozen=True)
class ProfileParams:
    length: int = 128              # n of columns
    extend: float = 0.10           # axis extended by this fraction at each end
    ribbon: float = 0.10           # ribbon half-width / axis length
    sharpen_sigma: float = 1.0     # px
    sharpen_amount: float = 1.0    # 0 = no sharpening

    def to_dict(self) -> dict:
        return asdict(self)


def extend_axis(start: Point, end: Point, fraction: float) -> tuple[Point, Point]:
    dx, dy = end[0] - start[0], end[1] - start[1]
    return (start[0] - fraction * dx, start[1] - fraction * dy), (end[0] + fraction * dx, end[1] + fraction * dy)


def straighten(image_rgb: np.ndarray, start: Point, end: Point, half_width: int) -> np.ndarray:
    """
    (2*half_width+1, length, 3) strip; column 0 = `start`, rows across the axis.
    Each row = cvSampleLine along one parallel segment (Rafajłowicz 2009, p. 53; not in cv2), done for
    the whole ribbon by one rotation; the median across it then removes glare and noise.
    """
    length = max(2, int(round(math.dist(start, end))))
    angle = math.degrees(math.atan2(end[1] - start[1], end[0] - start[0]))
    # rotate by +angle about `start` -> axis along +x, then `start` -> (0, half_width)
    # getRotationMatrix2D = cv2DRotationMatrix (Rafajłowicz 2009, p. 68)
    matrix = cv2.getRotationMatrix2D((float(start[0]), float(start[1])), angle, 1.0)
    matrix[0, 2] -= start[0]
    matrix[1, 2] += half_width - start[1]
    return cv2.warpAffine(image_rgb, matrix, (length, 2 * half_width + 1),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def unsharp_mask(image: np.ndarray, sigma: float, amount: float) -> np.ndarray:
    if amount <= 0:
        return image
    img = image.astype(np.float32)
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    return np.clip(img + amount * (img - blurred), 0, 255)


def column_of(fraction: float, params: ProfileParams) -> float:
    """Axis fraction (0 = start, 1 = end) -> profile column (0..length; profile includes the extension)."""
    return (fraction + params.extend) / (1 + 2 * params.extend) * params.length


def fraction_of(column: float, params: ProfileParams) -> float:
    """Inverse of column_of."""
    return column / params.length * (1 + 2 * params.extend) - params.extend


def ribbon_luv(image_rgb: np.ndarray, axis_start: Point, axis_end: Point, params: ProfileParams) -> np.ndarray:
    """(ribbon px, 3) L*u*v* medians across the ribbon, before resampling."""
    start, end = extend_axis(axis_start, axis_end, params.extend)
    half_width = max(1, int(round(params.ribbon * math.dist(axis_start, axis_end))))
    pad = int(math.ceil(3 * params.sharpen_sigma))  # blur context, cut off after
    strip = straighten(image_rgb, start, end, half_width + pad)
    strip = unsharp_mask(strip, params.sharpen_sigma, params.sharpen_amount)[pad:pad + 2 * half_width + 1]

    luv = cv2.cvtColor(strip.astype(np.float32) / 255.0, cv2.COLOR_RGB2Luv)  # L 0..100, u, v ~ -134..220
    return np.median(luv, axis=0)


def profile_luv(image_rgb: np.ndarray, axis_start: Point, axis_end: Point, params: ProfileParams) -> np.ndarray:
    """(length, 3) L*u*v* columns, resampled, not normalised."""
    columns = ribbon_luv(image_rgb, axis_start, axis_end, params)
    interpolation = cv2.INTER_AREA if columns.shape[0] > params.length else cv2.INTER_LINEAR
    # cv2.resize = cvResize (Rafajłowicz 2009, p. 61)
    return cv2.resize(columns[None, :, :], (params.length, 1), interpolation=interpolation)[0]


def profile(image_rgb: np.ndarray, axis_start: Point, axis_end: Point, params: ProfileParams) -> np.ndarray:
    """(3, length) float32 profile, axis_start = column 0."""
    columns = profile_luv(image_rgb, axis_start, axis_end, params)
    lightness = columns[:, 0] / max(1.0, float(np.median(columns[:, 0])))
    return np.stack([lightness, columns[:, 1] / 100.0, columns[:, 2] / 100.0]).astype(np.float32)
