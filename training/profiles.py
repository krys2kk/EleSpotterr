"""
Labelled resistors and their pre-computed profiles.

A "bank" holds V profiles per resistor (V augmented variants for training, 1 plain one for
evaluation), cached in training/profiles/ under a hash of everything that affects them. Training
then only samples from the bank, so one run takes seconds instead of redoing image work.
Next to every profile the bank keeps the hand-marked bands (training/positions.py) carried over
to that variant's axis, in profile columns.
"""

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
from backend.bands.color_code import CLASSES, GRAY_SILVER  # noqa: E402
from backend.bands.features import ProfileParams, column_of, profile  # noqa: E402
from training.augment import AugParams, augment  # noqa: E402
from training.crops import CropRecord, load_index, read_crop  # noqa: E402
from training.datasets import archive_samples, emulator_labels, ozcan_samples  # noqa: E402
from training.positions import FLAGGED, Span, load_positions, reproject, spans, spans_array  # noqa: E402

BANKS = ROOT / "training" / "profiles"
# 2: the key includes each crop and axis, so new VLM answers never reuse old profiles
# 3: marked band spans are stored next to the profiles
BANK_VERSION = 3


@dataclass
class Item:
    record: CropRecord
    bands: tuple[str, ...]   # label, reading order, real colour names
    ohms: Optional[float]
    split: str               # train / val / test (archive, ozcan) or emulator
    group: str               # archive class, ozcan folder or emulator board, for grouped splits
    body: str                # tan / blue / other
    background: str
    mark: Optional[dict] = None  # hand-marked band positions, only if made on the current axis

    @property
    def detected(self) -> bool:
        return self.record.crop is not None

    @property
    def flagged(self) -> bool:
        """Marked as a bad axis or unclear: kept out of training, validation and calibration."""
        return self.mark is not None and self.mark.get("status") in FLAGGED

    @property
    def spans(self) -> Optional[list[Span]]:
        """Marked bands (network class, start, end) in fractions of the axis, physical order."""
        return spans(self.mark)

    @property
    def target(self) -> list[int]:
        """Label as network class indices (blank is 0), gray and silver merged."""
        return [CLASSES.index(GRAY_SILVER if c in ("gray", "silver") else c) + 1 for c in self.bands]


def labelled_items() -> list[Item]:
    """
    Every labelled resistor with its crop record (archive and ozcan misses included, crop = None) and
    its hand-marked band positions. Flagged ones (bad axis, unclear) are included; callers that
    train or select models leave them out.
    An ozcan photo's label is the band sequence confirmed in the hand review (empty until then) and
    its value is read from that sequence; without a review it is the value in the folder name.
    """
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
        if mark is not None and mark.get("axis") != rec.axis:  # made on an older VLM axis
            mark = None
        if rec.source == "archive":
            if rec.photo not in archive:  # an excluded class
                continue
            s = archive[rec.photo]
            items.append(Item(rec, s.bands, s.ohms, s.split, s.cls, s.body, s.background, mark))
        elif rec.source == "ozcan":
            if rec.photo not in ozcan:  # no longer in the sample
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
    """(V, 3, T) profiles and (V, MAX_BANDS, 3) marked spans in each variant's profile columns."""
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


def bank(items: list[Item], profile_params: ProfileParams, aug_params: Optional[AugParams],
         variants: int = 1, seed: int = 0, workers: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """
    (len(items), V, 3, T) float32 profiles and (len(items), V, MAX_BANDS, 3) float32 marked spans
    [network class, start column, end column] (class 0 = no band; all zero without marks).
    Detected items only.
    """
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
