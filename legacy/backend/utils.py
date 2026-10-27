"""Utility functions for EleSpotter backend."""

import io
from typing import Tuple
import cv2
import numpy as np
from backend.config import SEGMENTATION_CONFIG as config

try:
    from PIL import Image, ImageOps
    _HAS_IMAGE_DEPS = True
except ImportError:
    Image = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]
    _HAS_IMAGE_DEPS = False

ALLOWED_MIME_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB


def validate_image(
    content: bytes,
    filename: str | None = None,
    content_type: str | None = None,
) -> Tuple[bool, str, str]:
    """
    Validate uploaded image file.

    Args:
        content: Raw file bytes.
        filename: Original filename (optional, used for extension hints).
        content_type: Declared MIME type (optional).

    Returns:
        Tuple of (is_valid, mime_type, error_message).
        If valid, error_message is empty.
    """
    if len(content) > MAX_FILE_SIZE_BYTES:
        return False, "", f"File too large. Maximum size is {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB."

    if not content:
        return False, "", "Empty file."

    # Try to detect format from magic bytes
    detected_mime = _detect_mime_from_bytes(content)
    if not detected_mime:
        return False, "", "Unsupported image format. Use JPEG, JPG, PNG, or WebP."

    if content_type and content_type.lower() not in ALLOWED_MIME_TYPES:
        return False, "", f"Content type {content_type} not allowed. Use JPEG, JPG, PNG, or WebP."

    return True, detected_mime, ""


def _detect_mime_from_bytes(data: bytes) -> str | None:
    """Detect MIME type from file magic bytes."""
    if len(data) < 12:
        return None
    if data[:2] == b"\xff\xd8":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] in (b"RIFF",) and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def crop_to_region(image, x1: int, y1: int, x2: int, y2: int):
    """Crop image to the given bounding box (x1,y1) top-left, (x2,y2) bottom-right."""
    if not _HAS_IMAGE_DEPS:
        raise ImportError("PIL is required for image cropping")
    # Ensure valid bounds
    w, h = image.size
    x1 = max(0, min(x1, x2))
    y1 = max(0, min(y1, y2))
    x2 = min(w, max(x1, x2))
    y2 = min(h, max(y1, y2))
    return image.crop((x1, y1, x2, y2))

def preprocess_crop(image_cv, gauss_size=7, canny_thresh1=50, canny_thresh2=150):
    """Blur, threshold (Otsu) and edge-detect the cropped resistor image.

    Returns:
        (mask, edges) - binary Otsu mask and Canny edge map.
    """
    blurred = cv2.GaussianBlur(image_cv, (gauss_size, gauss_size), 0)
    gray = cv2.cvtColor(blurred, cv2.COLOR_RGB2GRAY)
    thresh, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, mask = cv2.threshold(gray, thresh + 10, 255, cv2.THRESH_BINARY_INV)
    edges = cv2.Canny(blurred, canny_thresh1, canny_thresh2)
    return mask, edges


def build_resistor_mask(
    body_mask,
    kernel_shape: str,
    kernel_size: int,
    open_iterations: int,
    close_iterations: int,
    image_width: int,
):
    """Clean a solid resistor-body mask with morphology and keep its biggest blob.

    ``body_mask`` is the binary Otsu mask from ``preprocess_crop`` (body = 255).
    It must be a solid mask, not an edge map: OPEN on 1-px edges erodes them away.

    All segmentation config values (see ``Config`` in config.py) are taken
    as explicit arguments so the function can be tested in isolation.

    Returns:
        Binary mask of the biggest connected component, or ``body_mask`` as fallback.
    """
    # NIEUZYWANE: wynik nigdy nie byl uzyty, wiec image_width nie ma wplywu na maske
    # normalized = normalize_size(body_mask, image_width)
    if kernel_shape == "ellipse":
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    elif kernel_shape == "rect":
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    elif kernel_shape == "cross":
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (kernel_size, kernel_size))
    else:
        raise ValueError(f"Invalid kernel shape: {kernel_shape}")
    b_mask = cv2.morphologyEx(body_mask, cv2.MORPH_OPEN, kernel, iterations=open_iterations)
    b_mask = cv2.morphologyEx(b_mask, cv2.MORPH_CLOSE, kernel, iterations=close_iterations)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(b_mask)
    if n > 1:
        # Row/label 0 is the background, so pick the largest component among the rest
        # and keep its label index (not the stats row) for the mask comparison below.
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = np.where(labels == biggest, 255, 0).astype(np.uint8)
    else:
        mask = body_mask
    return mask


# NIEUZYWANE: wynik w rotate_for_resistor byl liczony i wyrzucany (obrot robi minAreaRect)
# def fit_resistor_axis(mask):
#     """Fit the resistor's main axis to the mask via PCA.
#
#     Returns:
#         (ang, long_half, short_half, elongation)
#     """
#     ys, xs = np.nonzero(mask)
#     points = np.column_stack((xs, ys)).astype(np.float32)
#     mean, eigvecs, eigvals = cv2.PCACompute2(points, mean=None)
#     ang = math.degrees(math.atan2(eigvecs[0][1], eigvecs[0][0]))
#     if ang < 0:
#         ang += 360
#     long_half = math.sqrt(eigvals[0][0])
#     short_half = math.sqrt(eigvals[1][0])
#     elongation = long_half / short_half
#     if elongation > 4 or elongation < 1:
#         print("Elongation is too high or too low")
#     return ang, long_half, short_half, elongation


def _borders_touched(mask) -> int:
    """Number of image edges (0-4) the non-zero area of a binary mask reaches."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 4  # an empty blob must never win the polarity vote
    h, w = mask.shape[:2]
    return int(xs.min() == 0) + int(ys.min() == 0) + int(xs.max() == w - 1) + int(ys.max() == h - 1)


def rotate_for_resistor(
    image,
    box: tuple[int, int, int, int],
):
    """
    Rotate cropped resistor image so bands run left-to-right for reading.

    Args:
        image: Full original image.
        box: (x_start, y_start, x_end, y_end) from LLM - rough bounding box of the resistor.
        axis_start: Optional (x, y) of the resistor body start point (where color bands should be read from),
            in coordinates relative to the cropped region defined by ``box``.
        axis_end: Optional (x, y) of the resistor body end point, in coordinates
            relative to the cropped region defined by ``box``.

    Behavior:
        - If axis_start/axis_end are provided and valid, compute the resistor axis angle and rotate so that
          the resistor body is horizontal and color bands read left-to-right from axis_start to axis_end.
        - If axis information is missing or invalid, fall back to simple vertical/horizontal heuristic:
          if the crop is taller than wide, rotate 90° to make it horizontal.

    Returns:
        (cropped_rotated_image, is_reversed)
    """
    if not _HAS_IMAGE_DEPS:
        raise ImportError("PIL is required for image rotation")
    x1, y1, x2, y2 = box
    cropped = crop_to_region(image, x1, y1, x2, y2)
    image_cv = np.array(cropped)

    # Morphology needs the SOLID Otsu body mask, not the 1-px Canny edges: OPEN on
    # thin edges erodes them to nothing (measured 2066 -> 10 px on the test image),
    # which left a 1x1 "resistor". The edge map is not needed here.
    otsu, _ = preprocess_crop(image_cv)

    # Otsu alone cannot tell which side of the threshold is the resistor: on a light
    # board the body is the dark side, on a dark background it is the light side.
    # The background is whatever reaches the most crop borders (it frames the body),
    # so keep the polarity whose biggest blob touches the fewest. Ties keep the
    # original dark-is-body behaviour.
    candidates = []
    for polarity in (otsu, cv2.bitwise_not(otsu)):
        blob = build_resistor_mask(
            polarity,
            config.kernel_shape,
            config.kernel_size,
            config.open_iterations,
            config.close_iterations,
            config.image_width,
        )
        candidates.append((_borders_touched(blob), blob))
    mask = min(candidates, key=lambda c: c[0])[1]

    if config.debug:
        cv2.imshow("Maska", mask)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # ang, long_half, short_half, elongation = fit_resistor_axis(mask)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(c)
    else:
        print("Brak konturów")
        return cropped, False

    cropped_fin = get_horizontal_crop(cv2.cvtColor(image_cv, cv2.COLOR_RGB2BGR), rect)
    cropped_fin = cv2.cvtColor(cropped_fin, cv2.COLOR_BGR2RGB)
    fin = Image.fromarray(cropped_fin)

    if config.debug:
        fin.show()
    # Assume bands read left-to-right; is_reversed can be tried both ways if decode fails
    return fin, False

def load_image_from_bytes(data: bytes):
    """Load PIL Image from bytes, ensure RGB."""
    if not _HAS_IMAGE_DEPS:
        raise ImportError("PIL is required")
    img = Image.open(io.BytesIO(data))
    # Phone photos carry an EXIF orientation flag that PIL does not apply on its own,
    # while the Flutter decoder does. Without this the backend would compute geometry
    # on a differently oriented image than the one the user sees on screen.
    img = ImageOps.exif_transpose(img)
    if img.mode not in ("RGB", "RGBA", "L"):
        img = img.convert("RGB")
    elif img.mode in ("RGBA", "L"):
        img = img.convert("RGB")
    return img


# NIEUZYWANE: nigdzie nie wywolywane
# def get_file_extension_for_mime(mime_type: str) -> str:
#     """Return common file extension for a MIME type."""
#     m = {
#         "image/jpeg": ".jpg",
#         "image/png": ".png",
#         "image/webp": ".webp",
#     }
#     return m.get(mime_type, "")

def get_horizontal_crop(image, rect):
    center, s, angle = rect
    w, h = s
    if h > w:
        angle += 90
        new_w, new_h = int(h), int(w)
    else:
        new_w, new_h = int(w), int(h)
    # getRectSubPix needs a strictly positive patch size; a degenerate rect would crash it.
    new_w, new_h = max(1, new_w), max(1, new_h)
    
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    h_orig, w_orig = image.shape[:2]
    rotated = cv2.warpAffine(image, M, (w_orig, h_orig))
    out = cv2.getRectSubPix(rotated, (new_w, new_h), center)
    return out
"""
def get_stripes(image, ang_tolerance=15, length_tolerance=0.4):
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    gray = cv2.cvtColor(blurred, cv2.COLOR_RGB2GRAY)
    thresh, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, mask = cv2.threshold(gray, thresh + 10, 255, cv2.THRESH_BINARY_INV)
    edges = cv2.Canny(blurred, 50, 150)
    # Opcjonalnie: Dylatacja (pogrubienie krawędzi)
    # Czasami obwód z Canny'ego ma luki. Dylatacja pomaga je "skleić" w jedną, ciągłą linię.
    kernel = np.ones((3,3), np.uint8)
    edges_dilated = cv2.dilate(edges, kernel, iterations=1)

    cv2.imshow("Oryginal", image)
    cv2.imshow("Maska Otsu", mask)
    cv2.imshow("Krawedzie Canny", edges_dilated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    result = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
    
    return result
"""
# NIEUZYWANE: jedyne wywolanie (build_resistor_mask) wyrzucalo wynik
# def normalize_size(image, width: int = 200):
#     h, w = image.shape[:2]
#     scale = w / width
#     return cv2.resize(image, (width, int(h / scale)))