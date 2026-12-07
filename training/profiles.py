"""Labelled resistors and cached profile banks with augmentations. Used by train.py, evaluate.py, calibrate.py."""
# Praca: pkt 5.3.5 „Przygotowanie danych”

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.bands.color_code import CLASSES, GRAY_SILVER
from backend.bands.features import ProfileParams, column_of, profile
from training.augment import AugParams, augment
from training.crops import CropRecord, load_index, read_crop
from training.datasets import archive_samples, emulator_labels, ozcan_samples
from training.positions import FLAGGED, Span, load_positions, reproject, spans, spans_array

BANKS = ROOT / "training" / "profiles"
# 2: key incl. crop + axis; 3: marked spans stored too
BANK_VERSION = 3


@dataclass
class Item:
    record: CropRecord
    bands: tuple[str, ...]   # label, reading order
    ohms: Optional[float]
    split: str               # train / val / test / emulator
    group: str               # class / folder / board (grouped splits)
    body: str                # tan / blue / other
    background: str
    mark: Optional[dict] = None  # hand marks, only if made on the current axis

    @property
    def detected(self) -> bool:
        return self.record.crop is not None

    @property
    def flagged(self) -> bool:
        """Marked as bad axis or unclear. Used in train.py, evaluate.py, calibrate.py."""
        return self.mark is not None and self.mark.get("status") in FLAGGED

    @property
    def spans(self) -> Optional[list[Span]]:
        """Marked bands in axis fractions. Used in bank and train.fit."""
        return spans(self.mark)

    @property
    def target(self) -> list[int]:
        """Label as NN class indices. Used in train.fit."""
        return [CLASSES.index(GRAY_SILVER if c in ("gray", "silver") else c) + 1 for c in self.bands]


def labelled_items() -> list[Item]:
    """All labelled resistors with crops and marks. Used in train.py, search.py, evaluate.py, calibrate.py."""
    from backend.bands.color_code import decode

    def value(bands) -> Optional[float]:
        reading = decode([GRAY_SILVER if c in ("gray", "silver") else c for c in bands]) if bands else None
        return reading.ohms if reading else None

    archive = {s.rel: s for s in archive_samples()}
    emulator = {(lab.photo, lab.detection): lab for lab in emulator_labels()}
    ozcan = {s.rel: s for s in ozcan_samples()}
    marks = load_positions()
    items = []
    for rec in load_index():
        mark = marks.get(rec.key)
        if mark is not None and mark.get("axis") != rec.axis:
            mark = None
        if rec.source == "archive":
            if rec.photo not in archive:
                continue
            s = archive[rec.photo]
            items.append(Item(rec, s.bands, s.ohms, s.split, s.cls, s.body, s.background, mark))
        elif rec.source == "ozcan":
            if rec.photo not in ozcan:
                continue
            s = ozcan[rec.photo]
            physical = [b["colour"] for b in mark["bands"]] if mark and mark.get("status") == "ok" else []
            bands = tuple(physical[::-1] if mark and mark.get("reversed") else physical)
            ohms = value(bands) if bands else s.ohms
            items.append(Item(rec, bands, ohms, s.split, s.cls, "other", "ozcan", mark))
        elif (rec.photo, rec.detection) in emulator:
            lab = emulator[(rec.photo, rec.detection)]
            items.append(Item(rec, lab.bands, value(lab.bands), "emulator", lab.group, "other", "board", mark))
    return items


def _columns(marked: list[Span], params: ProfileParams) -> np.ndarray:
    return spans_array([(c, column_of(s, params), column_of(e, params)) for c, s, e in marked])


def _one(args) -> tuple[np.ndarray, np.ndarray]:
    """Profiles and marked spans of one resistor's variants. Used in bank."""
    record, marked, profile_params, aug_params, variants, seed = args
    marked = marked or []
    image = read_crop(record)
    start, end = tuple(record.axis[0]), tuple(record.axis[1])
    if aug_params is None:
        return profile(image, start, end, profile_params)[None], _columns(marked, profile_params)[None]
    rng = np.random.default_rng([seed, int(hashlib.md5(record.key.encode()).hexdigest()[:8], 16)])
    profiles, columns = [], []
    for _ in range(variants):
        img, s, e, scale = augment(image, start, end, rng, aug_params)
        profiles.append(profile(img, s, e, profile_params))
        columns.append(_columns(reproject(marked, record.axis, s, e, scale), profile_params))
    return np.stack(profiles), np.stack(columns)


# Praca: podrozdz. 5.4 „Augmentacja danych”
def bank(items: list[Item], profile_params: ProfileParams, aug_params: Optional[AugParams],
         variants: int = 1, seed: int = 0, workers: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Profiles of all variants of many resistors, cached. Used in train.fit."""
    key = json.dumps({"v": BANK_VERSION,
                      "items": [[it.record.key, it.record.crop, it.record.axis, it.spans] for it in items],
                      "profile": profile_params.to_dict(), "aug": aug_params.to_dict() if aug_params else None,
                      "variants": variants, "seed": seed}, sort_keys=True)
    name = hashlib.sha1(key.encode()).hexdigest()[:16]
    path, spans_path = BANKS / f"{name}.npy", BANKS / f"{name}_spans.npy"
    if path.exists() and spans_path.exists():
        return np.load(path), np.load(spans_path)
    jobs = [(it.record, it.spans, profile_params, aug_params, variants, seed) for it in items]
    with Pool(workers) as pool:
        results = pool.map(_one, jobs, chunksize=8)
    profiles = np.stack([r[0] for r in results])
    columns = np.stack([r[1] for r in results])
    BANKS.mkdir(parents=True, exist_ok=True)
    np.save(path, profiles)
    np.save(spans_path, columns)
    return profiles, columns
