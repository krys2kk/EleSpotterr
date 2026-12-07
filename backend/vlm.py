"""Gemini query and parsing of its line answers (Pai 2026, p. 153). Used by pipeline.py and training/vlm_cache.py."""
# Praca: podrozdz. 4.2 „Integracja z modelem wizyjno-językowym”

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Optional, Any

from google import genai
from google.genai import types
from collections.abc import Sequence

# Praca: pkt 4.2.4 „Wersjonowanie promptu”
PROMPT_VERSION = "v3-lines"

# few-shot examples at the end (Pai, p. 35)
# Praca: pkt 4.2.1 „Konstrukcja promptu”
PROMPT = """List every electronic component in the image, one line each, no other text. Make sure to list them all:
type|value|tech|box|axis
type: Resistor, Capacitor, LED, Diode, Transistor, IC, Potentiometer, ...
value: in base units (1500, 0.0001, 3.3); for parts without a value (IC, transistor, diode, ...) the part number printed on it (LM358, BC547, 1N4007), or the package (TO-92, DIP-8, SOT-23) if the marking is unreadable; empty only if nothing can be told
tech: THT or SMD
box: x1 y1 x2 y2 around the body, leads excluded
axis: only for THT resistors with colour bands: x1 y1 x2 y2 of the body's centre line, starting at the end the bands are read from; omit the field otherwise
Coordinates are integers 0-1000, origin top-left.
Example:
Resistor|1500|THT|120 340 260 395|125 368 255 366
Capacitor|0.0001|THT|400 300 450 380
IC|LM358|THT|500 200 640 300
Transistor|TO-92|THT|700 420 740 470"""


# Praca: pkt 4.1.4 „Konfiguracja i obsługa kluczy API”
@dataclass(frozen=True)
class VlmConfig:
    # 3.8-flash: better axes on boards than 3.5-flash (checked by hand); no MINIMAL thinking;
    # LOW: 8.6 s median vs 1.6 s (training/bench/report.md)
    model: str = "gemini-3.8-flash"
    thinking_level: Optional[str] = "LOW"        # None = model default
    media_resolution: Optional[str] = "HIGH"       # "LOW" / "MEDIUM" / "HIGH", None = default
    prompt: str = PROMPT
    # whole request incl. upload; a hung connection then moves on to the next model instead of blocking
    timeout_s: float = 60.0

    def generate_config(self) -> types.GenerateContentConfig:
        # temperature 0 = as deterministic as possible (Pai, p. 152)
        kwargs: dict[str, Any] = {"temperature": 0, "max_output_tokens": 65536,
                                  "http_options": types.HttpOptions(timeout=int(self.timeout_s * 1000))}
        if self.thinking_level:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=getattr(types.ThinkingLevel, self.thinking_level))
        if self.media_resolution:
            kwargs["media_resolution"] = getattr(types.MediaResolution, f"MEDIA_RESOLUTION_{self.media_resolution}")
        return types.GenerateContentConfig(**kwargs)


DEFAULT_CONFIG = VlmConfig()
# tried in order on failure (redundancy: R. Avila, I. Ahmad, Architektura systemów AI, Helion 2026, p. 33);
# 3.5-flash answers in ~2 s, so a shorter timeout is enough
FALLBACK_CONFIGS = (DEFAULT_CONFIG, VlmConfig(model="gemini-3.5-flash", thinking_level="MINIMAL", timeout_s=30.0))
CHECK_TIMEOUT_S = 5.0


# Praca: podrozdz. 3.5 „Interfejs programistyczny”
def check_model(client: genai.Client, model: str, timeout_s: float = CHECK_TIMEOUT_S) -> None:
    """Model reachable with this key (metadata only, no tokens). Used in pipeline.gemini_status."""
    client.models.get(model=model, config=types.GetModelConfig(
        http_options=types.HttpOptions(timeout=int(timeout_s * 1000))))


@dataclass
class Detection:
    type: str
    value: str
    technology: str
    box: tuple[int, int, int, int]                              # px, body only
    axis: Optional[tuple[tuple[int, int], tuple[int, int]]]     # px, axis[0] = reading start

    @property
    def is_banded_resistor(self) -> bool:
        return self.axis is not None and self.type.lower() == "resistor" and self.technology == "THT"


@dataclass
class VlmResponse:
    raw_text: str
    model: str
    latency_s: float
    usage: dict = field(default_factory=dict)


def query(client: genai.Client, image_bytes: bytes, mime_type: str, config: VlmConfig = DEFAULT_CONFIG) -> VlmResponse:
    image = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
    t0 = time.perf_counter()
    response = client.models.generate_content(
        model=config.model, contents=[image, config.prompt], config=config.generate_config())
    latency = time.perf_counter() - t0
    meta = response.usage_metadata
    usage = {
        "input": getattr(meta, "prompt_token_count", None),
        "output": getattr(meta, "candidates_token_count", None),
        "thinking": getattr(meta, "thoughts_token_count", None),
    }
    return VlmResponse(raw_text=response.text or "", model=config.model, latency_s=latency, usage=usage)


# Praca: pkt 4.2.2 „Format odpowiedzi”; pkt 4.2.3 „Parsowanie i przeliczanie współrzędnych”
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
# max overshoot of an axis end past its box (fraction); good axes ~10 %, wrong frame 50 %+
AXIS_BOX_TOLERANCE = 0.15


@dataclass
class _RawItem:
    type: str
    value: str
    technology: str
    box: list[float]
    axis: Optional[list[float]]


def _contains(box: Sequence[float], axis: Sequence[float], tolerance: float = AXIS_BOX_TOLERANCE) -> bool:
    x1, x2 = sorted(box[0::2])
    y1, y2 = sorted(box[1::2])
    pad_x, pad_y = max(2.0, (x2 - x1) * tolerance), max(2.0, (y2 - y1) * tolerance)
    return all(x1 - pad_x <= x <= x2 + pad_x and y1 - pad_y <= y <= y2 + pad_y
               for x, y in ((axis[0], axis[1]), (axis[2], axis[3])))


def _box_in_axis_order(box: list[float], axis: Optional[list[float]]) -> list[float]:
    """Box swapped to x-first if only then it contains the axis. Used in parse."""
    if axis is None or _contains(box, axis):
        return box
    transposed = [box[1], box[0], box[3], box[2]]
    return transposed if _contains(transposed, axis) else box


def _item(kind: str, value, tech: str, numbers: list[float]) -> _RawItem:
    box, axis = numbers[:4], numbers[4:] or None
    return _RawItem(str(kind).strip(), str(value).strip(), "SMD" if str(tech).strip().upper() == "SMD" else "THT",
                    _box_in_axis_order(box, axis), axis)


def _parse_json(text: str) -> list[_RawItem]:
    """Fallback for JSON answers. Used in _parse_lines."""
    start, end = text.find("["), text.rfind("]")
    try:
        data = json.loads(text[start:end + 1]) if start != -1 else []
    except json.JSONDecodeError:
        return []
    items = []
    for d in data if isinstance(data, list) else []:
        if not isinstance(d, dict):
            continue
        numbers = [float(v) for v in (d.get("box") or [])] + [float(v) for v in (d.get("axis") or [])]
        if len(numbers) in (4, 8):
            items.append(_item(d.get("type", ""), d.get("value", ""), d.get("tech", d.get("technology", "")), numbers))
    return items


def _parse_lines(text: str) -> list[_RawItem]:
    """Answer lines -> raw items (box or box + axis). Used in parse."""
    items = []
    for line in text.splitlines():
        fields = [f.strip() for f in line.strip().strip("`").split("|")]
        if len(fields) < 4:
            continue
        numbers = [float(v) for v in _NUMBER.findall(" ".join(fields[3:]))]
        if len(numbers) in (4, 8):
            items.append(_item(fields[0], fields[1], fields[2], numbers))
    return items or _parse_json(text)


# Gemini grid 0-1000, x and y normalised separately; values > 1000 = answer in px
# Praca: pkt 4.2.3 „Parsowanie i przeliczanie współrzędnych”
MODEL_GRID_MAX = 1000.0


def detect_frame(xs: list[float], ys: list[float], width: int, height: int) -> tuple[float, float]:
    """Coordinate frame of the answer (0-1000 grid or px). Used in parse."""
    if xs + ys and max(xs + ys) > MODEL_GRID_MAX + 0.5:
        return float(width), float(height)
    return MODEL_GRID_MAX, MODEL_GRID_MAX


def _to_px(x: float, y: float, frame, width: int, height: int) -> tuple[int, int]:
    return int(round(x * width / frame[0])), int(round(y * height / frame[1]))


def parse(text: str, width: int, height: int) -> list[Detection]:
    """Answer -> detections in px, bad axes dropped (Pai 2026, p. 251). Used in pipeline.py and vlm_cache.py."""
    items = _parse_lines(text)
    xs, ys = [], []
    for it in items:
        for coords in (it.box, it.axis or []):
            xs += coords[0::2]
            ys += coords[1::2]
    frame = detect_frame(xs, ys, width, height)

    detections = []
    for it in items:
        x1, y1 = _to_px(it.box[0], it.box[1], frame, width, height)
        x2, y2 = _to_px(it.box[2], it.box[3], frame, width, height)
        box = (max(0, min(x1, x2)), max(0, min(y1, y2)), min(width, max(x1, x2)), min(height, max(y1, y2)))
        axis = None
        if it.axis is not None:
            start = _to_px(it.axis[0], it.axis[1], frame, width, height)
            end = _to_px(it.axis[2], it.axis[3], frame, width, height)
            if _contains(box, start + end) and start != end:
                axis = (start, end)
        detections.append(Detection(it.type, it.value, it.technology, box, axis))
    return detections


def make_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)
