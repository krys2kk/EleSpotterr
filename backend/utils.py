"""Backend utils."""

import io
from typing import Tuple

from PIL import Image, ImageOps

ALLOWED_MIME_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB


def validate_image(
    content: bytes,
    content_type: str | None = None,
) -> Tuple[bool, str, str]:
    """-> (is_valid, mime_type, error_message); error_message empty if valid."""
    if len(content) > MAX_FILE_SIZE_BYTES:
        return False, "", f"File too large. Maximum size is {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB."

    if not content:
        return False, "", "Empty file."

    # format from magic bytes
    detected_mime = _detect_mime_from_bytes(content)
    if not detected_mime:
        return False, "", "Unsupported image format. Use JPEG, JPG, PNG, or WebP."

    if content_type and content_type.lower() not in ALLOWED_MIME_TYPES:
        return False, "", f"Content type {content_type} not allowed. Use JPEG, JPG, PNG, or WebP."

    return True, detected_mime, ""


def _detect_mime_from_bytes(data: bytes) -> str | None:
    """MIME type from magic bytes."""
    if len(data) < 12:
        return None
    if data[:2] == b"\xff\xd8":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] in (b"RIFF",) and data[8:12] == b"WEBP":
        return "image/webp"
    return None


_PREFIXES = ((1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k"), (1.0, ""), (1e-3, "m"), (1e-6, "µ"), (1e-9, "n"), (1e-12, "p"))


def format_value(value: str) -> str:
    """VLM value in base units -> SI prefix ("1500" -> "1.5k", "0.0001" -> "100µ"); markings ("LM358") unchanged."""
    text = (value or "").strip()
    try:
        number = float(text.replace(",", "."))
    except ValueError:
        return value
    if number == 0 or number != number or abs(number) == float("inf"):
        return text
    for factor, prefix in _PREFIXES:
        mantissa = float(f"{abs(number) / factor:.4g}")  # 4 significant digits, then pick the prefix
        if mantissa >= 1 or factor == _PREFIXES[-1][0]:
            if mantissa >= 1000 and factor != _PREFIXES[0][0]:
                continue
            return f"{'-' if number < 0 else ''}{mantissa:g}{prefix}"
    return text


def load_image_from_bytes(data: bytes):
    """Bytes -> RGB PIL image."""
    img = Image.open(io.BytesIO(data))
    # apply EXIF orientation like Flutter does, so geometry matches what the user sees
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img
