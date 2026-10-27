"""Utility functions for EleSpotter backend."""

import io
from typing import Tuple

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
