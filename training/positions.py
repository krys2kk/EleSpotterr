"""
Hand-marked band positions -> per-column NN targets.
One JSON per photo set in training/band_positions/ (archive.json, ozcan.json, emulator.json), entry per CropRecord.key:
    {"status": "ok" | "bad_axis" | "unclear", "axis": [[x, y], [x, y]] (crop px),
     "reversed": bool (reading starts at the axis end), "bands": [{"colour", "start", "end"}, ...] (physical order),
     "time": ...}
Positions = fractions of the VLM axis; after aug. reproject -> column_of -> frame_targets.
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

POSITIONS = ROOT / "training" / "band_positions"  # <source>.json each; only archive.json is in the repository
FLAGGED = ("bad_axis", "unclear")  # not in train, val, calibration
MAX_BANDS = 6

Point = tuple[float, float]
Span = tuple[int, float, float]  # NN class (0 = blank), start, end

_lock = threading.Lock()


def load_positions(path: Path = POSITIONS) -> dict:
    """All entries: one JSON file, or every <source>.json of a directory merged."""
    if path.is_dir():
        data = {}
        for f in sorted(path.glob("*.json")):
            data.update(json.loads(f.read_text(encoding="utf-8")))
        return data
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_position(key: str, entry: dict, path: Path = POSITIONS) -> dict:
    """Add/replace one entry (directory: in <source>.json of the key); atomic rewrite. Returns all entries."""
    with _lock:
        file = path / f"{key.split('/')[0]}.json" if path.is_dir() or not path.suffix else path
        file.parent.mkdir(parents=True, exist_ok=True)
        data = load_positions(file)
        data[key] = entry
        tmp = file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, file)
        return load_positions(path)


def network_class(colour: str) -> int:
    """Colour -> NN index (blank 0, gray/silver merged)."""
    return CLASSES.index(GRAY_SILVER if colour in ("gray", "silver") else colour) + 1


def spans(entry: Optional[dict]) -> Optional[list[Span]]:
    """"ok" entry -> [(class, start, end)] in axis fractions, physical order."""
    if not entry or entry.get("status") != "ok":
        return None
    return [(network_class(b["colour"]), float(b["start"]), float(b["end"])) for b in entry["bands"]]


def reproject(marked: Sequence[Span], axis: Sequence[Sequence[float]], new_start: Point, new_end: Point,
              scale: float = 1.0) -> list[Span]:
    """Spans on `axis` -> spans on new_start..new_end of the crop scaled by `scale` (projection; handles flip/shrink)."""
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
    """(..., MAX_BANDS, 3) column spans -> (..., length, classes); each band gets its overlap of [c, c+1), blank the rest."""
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
