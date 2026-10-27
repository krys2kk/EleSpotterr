"""
Index of the labelled resistor photos in archive/ (see archive/README.md).

Every row of archive/train.csv becomes a Sample with band colours in reading order, using
the colour names of backend/resistor_detection.py ("grey" in the dataset -> "gray").

Split: per class (= resistor value / file prefix) a fixed-seed shuffle puts 6 photos into
"dev" and 4 into "test". Everything that is tuned or fitted sees dev only; test is scored once.
"""

from __future__ import annotations

import csv
import random
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "archive"
SPLIT_SEED = 20261012
DEV_PER_CLASS = 6

_NAME_MAP = {"grey": "gray"}
_INDEX_RE = re.compile(r"-(\d+)\.jpg$", re.IGNORECASE)


@dataclass(frozen=True)
class Sample:
    path: Path          # absolute
    rel: str            # relative to archive/, forward slashes - stable cache key
    cls: str            # e.g. "4B-1K-T5"
    index: int          # 1..10 within the class
    band_count: int
    ohms: float
    bands: tuple[str, ...]
    split: str          # "dev" | "test"

    @property
    def body(self) -> str:
        return "tan" if self.band_count == 4 else "blue"


def load_samples(split: str | None = None) -> list[Sample]:
    """All labelled samples, optionally only one split ("dev" / "test")."""
    with open(ARCHIVE / "train.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_class: dict[str, list[dict]] = {}
    for r in rows:
        rel = r["image"].replace("\\", "/")
        r["_rel"] = rel
        by_class.setdefault(rel.split("/")[1], []).append(r)

    split_of: dict[str, str] = {}
    rng = random.Random(SPLIT_SEED)
    for cls in sorted(by_class):
        rels = sorted(r["_rel"] for r in by_class[cls])
        rng.shuffle(rels)
        for i, rel in enumerate(rels):
            split_of[rel] = "dev" if i < DEV_PER_CLASS else "test"

    samples = []
    for r in rows:
        rel = r["_rel"]
        match = _INDEX_RE.search(rel)
        samples.append(Sample(
            path=ARCHIVE / rel,
            rel=rel,
            cls=rel.split("/")[1],
            index=int(match.group(1)) if match else 0,
            band_count=int(r["band_count"]),
            ohms=float(r["ohms"]),
            bands=tuple(_NAME_MAP.get(c, c) for c in r["bands"].split()),
            split=split_of[rel],
        ))
    samples.sort(key=lambda s: (s.cls, s.index))
    if split is not None:
        samples = [s for s in samples if s.split == split]
    return samples


if __name__ == "__main__":
    from collections import Counter

    all_samples = load_samples()
    print(f"{len(all_samples)} samples")
    print("split:", dict(Counter(s.split for s in all_samples)))
    for sp in ("dev", "test"):
        colours = Counter(c for s in all_samples if s.split == sp for c in s.bands)
        print(f"{sp} band colours:", dict(sorted(colours.items(), key=lambda kv: -kv[1])))
