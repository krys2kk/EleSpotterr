"""
Classical feature extraction: the colour profile of a resistor along its body axis.

    straighten a ribbon around the axis -> unsharp mask -> CIE L*u*v* -> median across the ribbon
    -> resample to a fixed number of columns -> channels (L*/median L*, u*/100, v*/100)

Projecting the resistor onto its long axis to read the bands is also how HiRes decodes them
(AlHamidi et al., 2026, https://arxiv.org/abs/2606.30179); there the projection is of segmentation
classes, here it is of colour, and the axis comes from the vision model.
Unsharp masking: image + amount * (image - GaussianBlur(image)), the standard textbook sharpening.
CIE L*u*v* (CIE 1976) via OpenCV: https://docs.opencv.org/4.x/de/d25/imgproc_color_conversions.html
OpenCV functions are also referred to by their C API names (OpenCV 1.x) from Ewaryst Rafajłowicz,
Wojciech Rafajłowicz and Andrzej Rusiecki. Algorytmy przetwarzania obrazów i wstęp do pracy
z biblioteką OpenCV. Wrocław: Oficyna Wydawnicza Politechniki Wrocławskiej, 2009; cv2 exposes
their counterparts under the names used here.
This module is shared by training and the backend, so both see exactly the same features.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np

Point = tuple[float, float]


@dataclass(frozen=True)
class ProfileParams:
    length: int = 128              # columns after resampling
    extend: float = 0.10           # the axis is lengthened by this fraction at both ends
    ribbon: float = 0.10           # half-width of the sampled ribbon, as a fraction of the axis length
    sharpen_sigma: float = 1.0     # px
    sharpen_amount: float = 1.0    # 0 disables sharpening

    def to_dict(self) -> dict:
        return asdict(self)


def extend_axis(start: Point, end: Point, fraction: float) -> tuple[Point, Point]:
    dx, dy = end[0] - start[0], end[1] - start[1]
    return (start[0] - fraction * dx, start[1] - fraction * dy), (end[0] + fraction * dx, end[1] + fraction * dy)


def straighten(image_rgb: np.ndarray, start: Point, end: Point, half_width: int) -> np.ndarray:
    """
    (2*half_width+1, length, 3) strip: column 0 is `start`, rows run across the axis.

    Each row holds the pixels along one segment parallel to the axis, the job cvSampleLine does for
    a single segment (Ewaryst Rafajłowicz, Wojciech Rafajłowicz and Andrzej Rusiecki. Algorytmy
    przetwarzania obrazów i wstęp do pracy z biblioteką OpenCV. Wrocław: Oficyna Wydawnicza Politechniki
    Wrocławskiej, 2009, p. 53). Python's cv2 has no such function (it went with the C API), and one
    segment would not be enough anyway: rotating the image samples the whole ribbon at once with
    bilinear interpolation, and profile() takes the median across it, which suppresses glare and
    noise that a single line of pixels would pass on.
    """
    length = max(2, int(round(math.dist(start, end))))
    angle = math.degrees(math.atan2(end[1] - start[1], end[0] - start[0]))
    # rotating by +angle about `start` lays the axis along +x; then move `start` to (0, half_width).
    # getRotationMatrix2D is the counterpart of cv2DRotationMatrix
    # (Ewaryst Rafajłowicz, Wojciech Rafajłowicz and Andrzej Rusiecki. Algorytmy przetwarzania obrazów i
    # wstęp do pracy z biblioteką OpenCV. Wrocław: Oficyna Wydawnicza Politechniki Wrocławskiej, 2009,
    # p. 68).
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
    """
    Position along the profile, in columns (0 .. params.length), of the point at `fraction` of the
    axis (0 = axis start, 1 = axis end; the profile also covers params.extend beyond both ends).
    """
    return (fraction + params.extend) / (1 + 2 * params.extend) * params.length


def fraction_of(column: float, params: ProfileParams) -> float:
    """Inverse of column_of."""
    return column / params.length * (1 + 2 * params.extend) - params.extend


def ribbon_luv(image_rgb: np.ndarray, axis_start: Point, axis_end: Point, params: ProfileParams) -> np.ndarray:
    """(ribbon length in px, 3) L*u*v* medians across the ribbon, along the extended axis, before resampling."""
    start, end = extend_axis(axis_start, axis_end, params.extend)
    half_width = max(1, int(round(params.ribbon * math.dist(axis_start, axis_end))))
    pad = int(math.ceil(3 * params.sharpen_sigma))  # context for the blur, cut off afterwards
    strip = straighten(image_rgb, start, end, half_width + pad)
    strip = unsharp_mask(strip, params.sharpen_sigma, params.sharpen_amount)[pad:pad + 2 * half_width + 1]

    luv = cv2.cvtColor(strip.astype(np.float32) / 255.0, cv2.COLOR_RGB2Luv)  # L 0..100, u, v ~ -134..220
    return np.median(luv, axis=0)


def profile_luv(image_rgb: np.ndarray, axis_start: Point, axis_end: Point, params: ProfileParams) -> np.ndarray:
    """(params.length, 3) L*u*v* columns: the ribbon resampled to a fixed length, not yet normalised."""
    columns = ribbon_luv(image_rgb, axis_start, axis_end, params)
    interpolation = cv2.INTER_AREA if columns.shape[0] > params.length else cv2.INTER_LINEAR
    # cv2.resize is the counterpart of cvResize
    # (Ewaryst Rafajłowicz, Wojciech Rafajłowicz and Andrzej Rusiecki. Algorytmy przetwarzania obrazów i
    # wstęp do pracy z biblioteką OpenCV. Wrocław: Oficyna Wydawnicza Politechniki Wrocławskiej, 2009,
    # p. 61)
    return cv2.resize(columns[None, :, :], (params.length, 1), interpolation=interpolation)[0]


def profile(image_rgb: np.ndarray, axis_start: Point, axis_end: Point, params: ProfileParams) -> np.ndarray:
    """(3, params.length) float32 profile from axis_start (column 0) to axis_end."""
    columns = profile_luv(image_rgb, axis_start, axis_end, params)
    lightness = columns[:, 0] / max(1.0, float(np.median(columns[:, 0])))
    return np.stack([lightness, columns[:, 1] / 100.0, columns[:, 2] / 100.0]).astype(np.float32)
