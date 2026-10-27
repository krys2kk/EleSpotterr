"""
Identify electronic components on a photo.

    vision model (backend/vlm.py): type, value, THT/SMD, box, and the body axis of banded resistors
    -> banded THT resistors: band reading (backend/bands/reader.py) replaces the model's value
    -> classical guardrails add a warning when the reading may be inaccurate
"""

from __future__ import annotations

import os

import numpy as np
from dotenv import load_dotenv

from backend import vlm
from backend.bands.reader import read
from backend.schemas import IdResponse
from backend.utils import load_image_from_bytes

load_dotenv()

_client = None


def _get_client():
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable is required. "
                             "Get your API key at https://aistudio.google.com/apikey")
        _client = vlm.make_client(api_key)
    return _client


def _ask_vlm(image_bytes: bytes, mime_type: str) -> vlm.VlmResponse:
    error = None
    for config in vlm.FALLBACK_CONFIGS:
        try:
            response = vlm.query(_get_client(), image_bytes, mime_type, config)
            print(f"[identify] {config.model}: {response.latency_s:.1f} s, tokens {response.usage}")
            return response
        except Exception as exc:  # unavailable / overloaded model: try the next configuration
            print(f"[identify] {config.model} failed: {exc!r}")
            error = exc
    raise error


def _to_response(d: vlm.Detection, image_rgb: np.ndarray) -> IdResponse:
    component = IdResponse(name=d.type, type=d.type, value=d.value, technology=d.technology,
                           location=d.box, axis=d.axis)
    if not d.is_banded_resistor:
        return component
    result = read(image_rgb, d.axis[0], d.axis[1])
    warnings = list(result.warnings)
    if result.reading is not None:
        component.value = result.reading.value_str
        component.bands = result.reading.bands
    else:
        warnings.insert(0, "nie udało się odczytać pasków, pokazano wartość odczytaną przez model wizyjny")
    if warnings:
        component.value_warning = "Odczyt może być niedokładny: " + "; ".join(warnings) + "."
    return component


def identify_components(image_bytes: bytes, mime_type: str = "image/jpeg") -> list[IdResponse]:
    image = load_image_from_bytes(image_bytes)
    response = _ask_vlm(image_bytes, mime_type)
    detections = vlm.parse(response.raw_text, image.width, image.height)
    image_rgb = np.asarray(image)
    return [_to_response(d, image_rgb) for d in detections]
