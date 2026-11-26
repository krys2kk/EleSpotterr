"""
Hand-marked band positions (training/band_positions.json, made with training/annotate_bands.py)
and the per-column training targets made from them.

An entry, keyed by CropRecord.key:

    {"status": "ok" | "bad_axis" | "unclear",
     "axis": [[x, y], [x, y]],          # VLM axis in crop pixels the marks were made on
     "reversed": false,                 # true: the label's reading order runs from the axis end
     "bands": [{"colour": "brown", "start": 0.112, "end": 0.168}, ...],   # physical order
     "time": "2026-11-24T21:03:11"}

Positions are fractions of the VLM axis (0 = axis start, 1 = axis end). For an augmented crop
they are carried over to the new axis by projecting the marked points onto it (reproject), then
turned into profile columns (features.column_of) and into a target distribution over the network
classes for every column (frame_targets).
"""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.bands.color_code import CLASSES, GRAY_SILVER  # noqa: E402

POSITIONS = ROOT / "training" / "band_positions.json"
FLAGGED = ("bad_axis", "unclear")  # kept out of training, validation and calibration
MAX_BANDS = 6

Point = tuple[float, float]
Span = tuple[int, float, float]  # network class (1.., 0 = blank), start, end

_lock = threading.Lock()


def load_positions(path: Path = POSITIONS) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_position(key: str, entry: dict, path: Path = POSITIONS) -> dict:
    """Add or replace one entry; the file is rewritten atomically, so an interrupted save loses nothing."""
    with _lock:
        data = load_positions(path)
        data[key] = entry
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
        return data


def network_class(colour: str) -> int:
    """Network output index of a colour name (blank is 0), gray and silver merged."""
    return CLASSES.index(GRAY_SILVER if colour in ("gray", "silver") else colour) + 1


def spans(entry: Optional[dict]) -> Optional[list[Span]]:
    """Marked bands of an "ok" entry as (class, start, end) in axis fractions, physical order."""
    if not entry or entry.get("status") != "ok":
        return None
    return [(network_class(b["colour"]), float(b["start"]), float(b["end"])) for b in entry["bands"]]


def reproject(marked: Sequence[Span], axis: Sequence[Sequence[float]], new_start: Point, new_end: Point,
              scale: float = 1.0) -> list[Span]:
    """
    Spans in fractions of `axis` (crop pixels) -> fractions of the axis new_start..new_end of the same
    crop resized by `scale`. Each edge point A + f (B - A) is scaled and projected onto the new axis,
    so moved ends, a reversed axis (f -> 1 - f) and a shrunk crop are all handled. Sorted by start.
    """
    a, b = np.asarray(axis[0], float) * scale, np.asarray(axis[1], float) * scale
    s, e = np.asarray(new_start, float), np.asarray(new_end, float)
    d = e - s
    norm = float(d @ d)

    def fraction(f: float) -> float:
        return float((a + f * (b - a) - s) @ d) / norm

    out = []
    for cls, f0, f1 in marked:
        g0, g1 = fraction(f0), fraction(f1)
        out.append((cls, min(g0, g1), max(g0, g1)))
    return sorted(out, key=lambda span: span[1])


def spans_array(column_spans: Sequence[Span]) -> np.ndarray:
    """(MAX_BANDS, 3) float32 [class, start, end]; unused rows have class 0."""
    out = np.zeros((MAX_BANDS, 3), np.float32)
    if column_spans:
        out[:len(column_spans)] = np.asarray(column_spans, np.float32)[:MAX_BANDS]
    return out


def frame_targets(column_spans: np.ndarray, length: int, classes: int) -> np.ndarray:
    """
    (..., MAX_BANDS, 3) spans in profile columns -> (..., length, classes) target distributions.

    Column c covers [c, c + 1); each band gets the part of it that it overlaps, the blank (class 0)
    the rest. A column on a band edge thus gets e.g. 0.4 of the colour and 0.6 of the blank.
    """
    cls = column_spans[..., 0].astype(np.int64)                       # (..., B)
    lo, hi = column_spans[..., 1:2], column_spans[..., 2:3]           # (..., B, 1)
    c = np.arange(length, dtype=np.float32)
    overlap = np.clip(np.minimum(c + 1, hi) - np.maximum(c, lo), 0, 1)  # (..., B, T)
    overlap = np.where(cls[..., None] > 0, overlap, 0)
    out = np.zeros(column_spans.shape[:-2] + (length, classes), np.float32)
    one_hot = np.eye(classes, dtype=np.float32)[cls]                  # (..., B, C)
    out += np.einsum("...bt,...bc->...tc", overlap, one_hot)
    out[..., 0] = np.clip(1 - out[..., 1:].sum(-1), 0, 1)
    return out / out.sum(-1, keepdims=True)
