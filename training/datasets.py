"""
Labelled photos used for training and evaluation.

archive/: the Kaggle dataset "Resistors" by barrettotte (MIT license,
https://www.kaggle.com/datasets/barrettotte/resistors; see archive/README.md). One resistor per
photo, band colours in reading order in archive/train.csv. The split is identical to the one the
old pipeline was evaluated on (seed 20261012, per class 6 photos "dev" and 4 "test"), so results
stay comparable. Dev is further divided: 1 photo per class -> "val" (model selection), the other
5 -> "train". "test" is scored once.

The classes in EXCLUDED_CLASSES are dropped from every split. They are removed after the split is
drawn, so the other classes keep exactly the photos they had in each split.

Emulator photos (training/data/emulator/): several resistors per photo, labels per VLM detection
in training/emulator_labels.csv.
"""

from __future__ import annotations

import csv
import random
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "archive"
EMULATOR = ROOT / "training" / "data" / "emulator"
EMULATOR_LABELS = ROOT / "training" / "emulator_labels.csv"

SPLIT_SEED = 20261012
DEV_PER_CLASS = 6
BACKGROUNDS = ("wood", "paper", "notepad", "glossy cover", "printed page")  # photo index % 5
# Left unmarked in the hand review of band positions (training/annotate_bands.py) and taken out of
# the data altogether, test photos included.
EXCLUDED_CLASSES = ("4B-1R-T5",)

_NAME_MAP = {"grey": "gray"}
_INDEX_RE = re.compile(r"-(\d+)\.jpg$", re.IGNORECASE)


@dataclass(frozen=True)
class ArchiveSample:
    path: Path
    rel: str                  # relative to archive/, forward slashes; also the cache key
    cls: str                  # e.g. "4B-1K-T5"
    index: int                # 1..10 within the class
    ohms: float
    bands: tuple[str, ...]    # reading order
    split: str                # "train" | "val" | "test"

    @property
    def body(self) -> str:
        return "tan" if len(self.bands) == 4 else "blue"

    @property
    def background(self) -> str:
        return BACKGROUNDS[self.index % 5]


def archive_samples(split: str | None = None, excluded: tuple[str, ...] = EXCLUDED_CLASSES) -> list[ArchiveSample]:
    """All archive photos, or one split: "train", "val", "dev" (= train + val) or "test"."""
    with open(ARCHIVE / "train.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_class: dict[str, list[str]] = {}
    for r in rows:
        r["rel"] = r["image"].replace("\\", "/")
        by_class.setdefault(r["rel"].split("/")[1], []).append(r["rel"])

    split_of: dict[str, str] = {}
    rng = random.Random(SPLIT_SEED)
    for cls in sorted(by_class):
        rels = sorted(by_class[cls])
        rng.shuffle(rels)
        for i, rel in enumerate(rels):
            # the first DEV_PER_CLASS are the old "dev"; the first of them becomes "val"
            split_of[rel] = "val" if i == 0 else "train" if i < DEV_PER_CLASS else "test"

    samples = []
    for r in rows:
        rel = r["rel"]
        if rel.split("/")[1] in excluded:  # only now, so the draw above is the same as without exclusions
            continue
        match = _INDEX_RE.search(rel)
        samples.append(ArchiveSample(
            path=ARCHIVE / rel,
            rel=rel,
            cls=rel.split("/")[1],
            index=int(match.group(1)) if match else 0,
            ohms=float(r["ohms"]),
            bands=tuple(_NAME_MAP.get(c, c) for c in r["bands"].split()),
            split=split_of[rel],
        ))
    samples.sort(key=lambda s: (s.cls, s.index))
    if split == "dev":
        return [s for s in samples if s.split in ("train", "val")]
    if split is not None:
        return [s for s in samples if s.split == split]
    return samples


def emulator_photos() -> list[Path]:
    return sorted(p for p in EMULATOR.rglob("*.jpg"))


@dataclass(frozen=True)
class EmulatorLabel:
    photo: str                # relative to training/data/emulator/
    detection: int            # index into the photo's VLM detections
    bands: tuple[str, ...]    # reading order
    group: str                # photos of the same physical board share a group (for honest CV)


LABEL_FIELDS = ["no", "photo", "detection", "bands", "use", "group", "note"]


def read_label_rows(path: Path = EMULATOR_LABELS) -> list[dict]:
    """
    All rows of the label file. It is written with ";" and UTF-8 with BOM so that Excel with a
    Polish locale opens it in columns; older comma files are read too, including what Excel did
    to them on saving: Windows-1250 text, a ";" appended to lines, whole lines wrapped in quotes.
    """
    if not path.exists():
        return []
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1250")
    lines = text.splitlines()
    delimiter = ";" if lines and lines[0].count(";") > lines[0].count(",") else ","
    if delimiter == ",":
        cleaned = []
        for line in lines:
            line = line.rstrip()
            if line.endswith(";"):
                line = line[:-1]
            if len(line) > 1 and line[0] == '"' and line[-1] == '"':
                line = line[1:-1].replace('""', '"')
            cleaned.append(line)
        lines = cleaned
    reader = csv.reader(lines, delimiter=delimiter)
    header = [h.strip().rstrip(";") for h in next(reader, [])]
    return [dict(zip(header, (v.strip() for v in row))) for row in reader if any(row)]


def write_label_rows(rows: list[dict], path: Path = EMULATOR_LABELS) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LABEL_FIELDS, delimiter=";", extrasaction="ignore")
        writer.writeheader()
        writer.writerows({k: r.get(k, "") for k in LABEL_FIELDS} for r in rows)


def _ohms_hint(note: str):
    """The value at the start of a note ("27k; ...", "1200", "1.2k") as ohms, or None."""
    match = re.match(r"\s*(\d+(?:[.,]\d+)?)\s*([kKmM]?)", note or "")
    if not match:
        return None
    return float(match.group(1).replace(",", ".")) * {"": 1, "k": 1e3, "m": 1e6}[match.group(2).lower()]


def _reading_order(bands: tuple[str, ...], note: str) -> tuple[str, ...]:
    """
    Labels were written either in reading order or in the order along the vision model's axis
    when that axis was reversed. Keep the order that is a valid colour code; if both are, the
    one matching the value written at the start of the note; otherwise keep it as written.
    """
    from backend.bands.color_code import GRAY_SILVER, decode

    def value(seq):
        reading = decode([GRAY_SILVER if c in ("gray", "silver") else c for c in seq])
        return reading.ohms if reading else None

    forward, backward = value(bands), value(bands[::-1])
    if forward is None and backward is not None:
        return bands[::-1]
    hint = _ohms_hint(note)
    if forward is not None and backward is not None and hint is not None:
        close = lambda v: abs(v - hint) <= 1e-3 * hint
        if close(backward) and not close(forward):
            return bands[::-1]
    return bands


def emulator_labels() -> list[EmulatorLabel]:
    """Rows of training/emulator_labels.csv marked usable, bands in reading order."""
    labels = []
    for r in read_label_rows():
        if r.get("use", "").lower() not in ("1", "yes", "tak", "true"):
            continue
        bands = tuple(_NAME_MAP.get(c, c) for c in r.get("bands", "").split())
        if not bands:
            continue
        labels.append(EmulatorLabel(r["photo"], int(r["detection"]), _reading_order(bands, r.get("note", "")),
                                    r.get("group") or r["photo"]))
    return labels
