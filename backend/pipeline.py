"""
Components on a photo: VLM (type, value, THT/SMD, box, resistor axis)
-> banded THT resistors: band reading replaces the VLM value, guardrails add warnings.
"""

from __future__ import annotations

import logging
import os
import threading
import time

import numpy as np
from dotenv import load_dotenv

from backend import vlm
from backend.bands.reader import read
from backend.schemas import IdResponse
from backend.utils import format_value, load_image_from_bytes

load_dotenv()

log = logging.getLogger(__name__)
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


class VlmUnavailable(RuntimeError):
    """No configured vision model answered (network, key, overload or timeout)."""


STATUS_MAX_AGE_S = 60.0
FAILED_STATUS_MAX_AGE_S = 10.0  # a network blip must not lock a model out for a whole minute
_status: dict[str, str] = {}
_status_time = 0.0
_status_lock = threading.Lock()


def gemini_status(max_age_s: float = STATUS_MAX_AGE_S) -> dict[str, str]:
    """
    {model: "ok" | reason} for every model in FALLBACK_CONFIGS, from vlm.check_model (metadata only,
    no generation). Cached for max_age_s, so /health and /identify do not ask Google every time.
    """
    global _status, _status_time
    with _status_lock:
        all_ok = all(v == "ok" for v in _status.values())
        if _status and time.monotonic() - _status_time < (max_age_s if all_ok else FAILED_STATUS_MAX_AGE_S):
            return dict(_status)
        status = {}
        for config in vlm.FALLBACK_CONFIGS:
            try:
                vlm.check_model(_get_client(), config.model)
                status[config.model] = "ok"
            except Exception as exc:  # no network, bad/missing key, unknown model
                status[config.model] = f"{type(exc).__name__}: {exc}"[:200]
                log.warning("Gemini check %s failed: %s", config.model, status[config.model])
        _status, _status_time = status, time.monotonic()
        return dict(status)


def _ask_vlm(image_bytes: bytes, mime_type: str) -> vlm.VlmResponse:
    """
    Fallback model + error logging (Avila, Ahmad, Architektura systemów AI, pp. 32-33). A model the
    recent check found unreachable is skipped; each request has its own timeout (VlmConfig.timeout_s),
    so a hung connection moves on to the next model.
    """
    status = gemini_status()
    errors = []
    for config in vlm.FALLBACK_CONFIGS:
        if status.get(config.model, "ok") != "ok":
            errors.append(f"{config.model}: unreachable ({status[config.model]})")
            log.warning("skipping %s: %s", config.model, status[config.model])
            continue
        try:
            response = vlm.query(_get_client(), image_bytes, mime_type, config)
            log.info("%s: %.1f s, tokens %s", config.model, response.latency_s, response.usage)
            return response
        except Exception as exc:  # overloaded / timeout / network: next config
            log.warning("%s failed: %r", config.model, exc)
            errors.append(f"{config.model}: {type(exc).__name__}")
    raise VlmUnavailable("; ".join(errors))


def _rect(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """(x1, y1, x2, y2) -> (x, y, w, h) as CvRect (Rafajłowicz 2009, p. 46); API only, corners already clipped."""
    x1, y1, x2, y2 = box
    return x1, y1, x2 - x1, y2 - y1


def _to_response(d: vlm.Detection, image_rgb: np.ndarray) -> IdResponse:
    component = IdResponse(type=d.type, value=format_value(d.value), technology=d.technology,
                           location=_rect(d.box), axis=d.axis)
    if not d.is_banded_resistor:
        return component
    result = read(image_rgb, d.axis[0], d.axis[1])
    warnings = list(result.warnings)
    if result.reading is not None:
        component.value = result.reading.value_str
        component.bands = result.reading.bands
    else:  # graceful degradation (Avila, Ahmad, p. 19)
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
