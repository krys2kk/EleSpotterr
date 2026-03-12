"""Utility functions for EleSpotter backend."""

import io
import math
from typing import Tuple

try:
    from PIL import Image
    _HAS_IMAGE_DEPS = True
except ImportError:
    Image = None  # type: ignore[assignment]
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


def rotate_for_resistor(
    image,
    box: tuple[int, int, int, int],
    axis_start: tuple[float, float] | None = None,
    axis_end: tuple[float, float] | None = None,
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
    w, h = cropped.size

    # If we have an estimated axis, use it to compute exact rotation angle
    if axis_start is not None and axis_end is not None:
        sx, sy = axis_start
        ex, ey = axis_end
        dx = ex - sx
        dy = ey - sy

        # Avoid degenerate axis (zero length) and obviously bad data
        if abs(dx) + abs(dy) > 1e-3:
            angle_rad = math.atan2(dy, dx)
            angle_deg = math.degrees(angle_rad)
            # Rotate so that the resistor axis becomes perfectly horizontal (left -> right)
            cropped = cropped.rotate(-angle_deg, expand=True)
            # With this convention, the "start" of the resistor is on the left,
            # so we read bands left-to-right and don't need to reverse.
            return cropped, False

    # Fallback: simple orientation heuristic based on bounding box
    # If taller than wide, resistor body is vertical -> rotate 90° CW
    if h > w:
        cropped = cropped.rotate(-90, expand=True)
        w, h = cropped.size

    # Assume bands read left-to-right; is_reversed can be tried both ways if decode fails
    return cropped, False


def load_image_from_bytes(data: bytes):
    """Load PIL Image from bytes, ensure RGB."""
    if not _HAS_IMAGE_DEPS:
        raise ImportError("PIL is required")
    img = Image.open(io.BytesIO(data))
    if img.mode not in ("RGB", "RGBA", "L"):
        img = img.convert("RGB")
    elif img.mode in ("RGBA", "L"):
        img = img.convert("RGB")
    return img


def get_file_extension_for_mime(mime_type: str) -> str:
    """Return common file extension for a MIME type."""
    m = {
        "image/jpeg": ".jpg",
        "image/png": ".png",
        "image/webp": ".webp",
    }
    return m.get(mime_type, "")
