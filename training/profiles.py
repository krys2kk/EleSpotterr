"""
Labelled resistors and their pre-computed profiles.

A "bank" holds V profiles per resistor (V augmented variants for training, 1 plain one for
evaluation), cached in training/profiles/ under a hash of everything that affects them. Training
then only samples from the bank, so one run takes seconds instead of redoing image work.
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
from backend.bands.features import ProfileParams, profile  # noqa: E402
from training.augment import AugParams, augment  # noqa: E402
from training.crops import CropRecord, load_index, read_crop  # noqa: E402
from training.datasets import archive_samples, emulator_labels  # noqa: E402

BANKS = ROOT / "training" / "profiles"
BANK_VERSION = 2  # 2: the key includes each crop and axis, so new VLM answers never reuse old profiles


@dataclass
class Item:
    record: CropRecord
    bands: tuple[str, ...]   # label, reading order, real colour names
    ohms: Optional[float]
    split: str               # train / val / test (archive) or emulator
    group: str               # archive class or emulator board, for grouped splits
    body: str                # tan / blue / other
    background: str

    @property
    def detected(self) -> bool:
        return self.record.crop is not None

    @property
    def target(self) -> list[int]:
        """Label as network class indices (blank is 0), gray and silver merged."""
        return [CLASSES.index(GRAY_SILVER if c in ("gray", "silver") else c) + 1 for c in self.bands]


def labelled_items() -> list[Item]:
    """Every labelled resistor with its crop record (archive misses included, crop = None)."""
    from backend.bands.color_code import decode

    archive = {s.rel: s for s in archive_samples()}
    emulator = {(lab.photo, lab.detection): lab for lab in emulator_labels()}
    items = []
    for rec in load_index():
        if rec.source == "archive":
            s = archive[rec.photo]
            items.append(Item(rec, s.bands, s.ohms, s.split, s.cls, s.body, s.background))
        elif (rec.photo, rec.detection) in emulator:
            lab = emulator[(rec.photo, rec.detection)]
            merged = [GRAY_SILVER if c in ("gray", "silver") else c for c in lab.bands]
            reading = decode(merged)
            items.append(Item(rec, lab.bands, reading.ohms if reading else None, "emulator", lab.group,
                              "other", "board"))
    return items


def _one(args) -> np.ndarray:
    record, profile_params, aug_params, variants, seed = args
    image = read_crop(record)
    start, end = tuple(record.axis[0]), tuple(record.axis[1])
    if aug_params is None:
        return profile(image, start, end, profile_params)[None]
    rng = np.random.default_rng([seed, int(hashlib.md5(record.key.encode()).hexdigest()[:8], 16)])
    out = []
    for _ in range(variants):
        img, s, e = augment(image, start, end, rng, aug_params)
        out.append(profile(img, s, e, profile_params))
    return np.stack(out)


def bank(items: list[Item], profile_params: ProfileParams, aug_params: Optional[AugParams],
         variants: int = 1, seed: int = 0, workers: int = 8) -> np.ndarray:
    """(len(items), V, 3, T) float32; detected items only."""
    key = json.dumps({"v": BANK_VERSION, "items": [[it.record.key, it.record.crop, it.record.axis] for it in items],
                      "profile": profile_params.to_dict(), "aug": aug_params.to_dict() if aug_params else None,
                      "variants": variants, "seed": seed}, sort_keys=True)
    path = BANKS / f"{hashlib.sha1(key.encode()).hexdigest()[:16]}.npy"
    if path.exists():
        return np.load(path)
    jobs = [(it.record, profile_params, aug_params, variants, seed) for it in items]
    with Pool(workers) as pool:
        result = np.stack(pool.map(_one, jobs, chunksize=8))
    BANKS.mkdir(parents=True, exist_ok=True)
    np.save(path, result)
    return result
