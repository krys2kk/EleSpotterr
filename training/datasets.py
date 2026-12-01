"""
Labelled photos. Source names "archive" / "ozcan" kept in keys and caches.

datasets/barrettotte-mikroskop/ ("archive"): Kaggle "Resistors" by barrettotte, MIT,
https://www.kaggle.com/datasets/barrettotte/resistors. USB microscope, labels in train.csv.
Split as for the old pipeline (seed 20261012, per class 1 val / 5 train / 4 test). EXCLUDED_CLASSES
removed after the split.

training/data/emulator/: several resistors per photo, labels in training/emulator_labels.csv.

datasets/ozcan/ ("ozcan"): Kaggle "Resistor Dataset" by E. Özcan, İ. Önalan (AI & DL Lab, Karabük Univ.),
https://www.kaggle.com/datasets/eralpozcan/resistor-dataset. ODbL 1.0, contents © authors: not in
the repo (unpack the zip there); cite when used. 700x700 px, label = folder value, colours from the
hand review. Similar photos -> random split within a value may inflate test.
"""

from __future__ import annotations

import csv
import random
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "datasets"
ARCHIVE = DATASETS / "barrettotte-mikroskop"
EMULATOR = ROOT / "training" / "data" / "emulator"
EMULATOR_LABELS = ROOT / "training" / "emulator_labels.csv"
OZCAN = DATASETS / "ozcan"

# folder -> ohms, explicit (no common pattern: "3R9K" = 3.9 k, "5K61-4W" = 5.6 k 1/4 W);
# "4700Mohm" unknown -> None, set in the hand review
OZCAN_VALUES: dict[str, float | None] = {
    "100R_1-4W": 100, "10R_1W": 10, "10R_2W": 10, "10_1-4W": 10, "11M_1-2W": 11e6,
    "150R_1-4W": 150, "150R_1-8W": 150, "15R_1-4W": 15, "180K_1-2W": 180e3, "1K_1-4W": 1e3,
    "1K_2W": 1e3, "1M_1-4W": 1e6, "20K_1-4W": 20e3, "220K_1-4W": 220e3, "220R_2W": 220,
    "22R_1-4W": 22, "24K_1-2W": 24e3, "270K_1-4W": 270e3, "27R_1W": 27, "2K2_1-4W": 2.2e3,
    "2R_1W": 2, "330R_1-4W": 330, "33K_2W": 33e3, "3R9K_1-4W": 3.9e3, "4700Mohm": None,
    "470R_1-4W": 470, "470R_1W": 470, "4K7_1-4W": 4.7e3, "56K_1W": 56e3, "5K1_1-4W": 5.1e3,
    "5K61-4W": 5.6e3, "620R_1-4W": 620, "68K_1W": 68e3, "6R8_1-4W": 6.8, "7K5_1-4W": 7.5e3,
    "820R_1-4W": 820, "8K2_1-4W": 8.2e3,
}
OZCAN_PER_CLASS = 20             # photos per folder
OZCAN_SPLIT = (10, 2, 8)         # train / val / test, as barrettotte (5 / 1 / 4)
OZCAN_EXTRA_PER_CLASS = 14       # 2nd draw from the rest, train only (1st draw unchanged)

SPLIT_SEED = 20261012
DEV_PER_CLASS = 6
BACKGROUNDS = ("wood", "paper", "notepad", "glossy cover", "printed page")  # photo index % 5
EXCLUDED_CLASSES = ("4B-1R-T5",)  # not marked in the hand review; removed everywhere, test incl.

_NAME_MAP = {"grey": "gray"}
_INDEX_RE = re.compile(r"-(\d+)\.jpg$", re.IGNORECASE)


@dataclass(frozen=True)
class ArchiveSample:
    path: Path
    rel: str                  # relative path, "/"; cache key
    cls: str                  # e.g. "4B-1K-T5"
    index: int                # 1..10 in the class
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
    """All barrettotte photos or one split: train / val / dev (= train + val) / test."""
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
            # first DEV_PER_CLASS = old "dev"; its first = val
            split_of[rel] = "val" if i == 0 else "train" if i < DEV_PER_CLASS else "test"

    samples = []
    for r in rows:
        rel = r["rel"]
        if rel.split("/")[1] in excluded:  # after the draw, so it doesn't change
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
class OzcanSample:
    path: Path
    rel: str                  # "<folder>/<file>"; cache key
    cls: str                  # folder, e.g. "4K7_1-4W"
    ohms: float | None        # from the folder name (None = unknown)
    split: str                # "train" | "val" | "test"


def ozcan_root(base: Path = OZCAN) -> Path:
    """Dir w/ the value folders: `base` or the single folder from the zip."""
    if any((base / name).is_dir() for name in OZCAN_VALUES):
        return base
    inner = [d for d in base.iterdir() if d.is_dir() and any((d / name).is_dir() for name in OZCAN_VALUES)] \
        if base.is_dir() else []
    if len(inner) != 1:
        raise FileNotFoundError(f"unpack https://www.kaggle.com/datasets/eralpozcan/resistor-dataset into {base}")
    return inner[0]


def ozcan_samples(split: str | None = None, base: Path = OZCAN) -> list[OzcanSample]:
    """OZCAN_PER_CLASS per folder split OZCAN_SPLIT, + OZCAN_EXTRA_PER_CLASS train (seed + 1); [] if not unpacked."""
    try:
        root = ozcan_root(base)
    except FileNotFoundError:
        return []
    unknown = sorted(d.name for d in root.iterdir() if d.is_dir() and d.name not in OZCAN_VALUES)
    if unknown:
        raise ValueError(f"folders missing from OZCAN_VALUES: {unknown}")
    rng, extra_rng = random.Random(SPLIT_SEED), random.Random(SPLIT_SEED + 1)
    names = ("train",) * OZCAN_SPLIT[0] + ("val",) * OZCAN_SPLIT[1] + ("test",) * OZCAN_SPLIT[2]
    samples = []
    for cls in sorted(OZCAN_VALUES):
        folder = root / cls
        if not folder.is_dir():
            continue
        photos = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
        picked = rng.sample(photos, min(OZCAN_PER_CLASS, len(photos)))
        rest = [p for p in photos if p not in picked]
        extra = extra_rng.sample(rest, min(OZCAN_EXTRA_PER_CLASS, len(rest)))
        for name, part in list(zip(picked, names)) + [(name, "train") for name in extra]:
            samples.append(OzcanSample(folder / name, f"{cls}/{name}", cls, OZCAN_VALUES[cls], part))
    return [s for s in samples if split is None or s.split == split]


def photo_path(source: str, rel: str) -> Path:
    """(source, relative path) -> full path."""
    if source == "archive":
        return ARCHIVE / rel
    if source == "ozcan":
        return ozcan_root() / rel
    return EMULATOR / rel


@dataclass(frozen=True)
class EmulatorLabel:
    photo: str                # relative to training/data/emulator/
    detection: int            # VLM detection index
    bands: tuple[str, ...]    # reading order
    group: str                # same physical board = same group (grouped cross-val)


LABEL_FIELDS = ["no", "photo", "detection", "bands", "use", "group", "note"]


def read_label_rows(path: Path = EMULATOR_LABELS) -> list[dict]:
    """Label rows; ";" + UTF-8 BOM for Polish Excel; old "," files incl. Excel damage (cp1250, trailing ";", quoted lines)."""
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
    """Value at the start of a note ("27k; ...", "1.2k") in ohms, or None."""
    match = re.match(r"\s*(\d+(?:[.,]\d+)?)\s*([kKmM]?)", note or "")
    if not match:
        return None
    return float(match.group(1).replace(",", ".")) * {"": 1, "k": 1e3, "m": 1e6}[match.group(2).lower()]


def _reading_order(bands: tuple[str, ...], note: str) -> tuple[str, ...]:
    """Label in reading or axis order -> the valid one; if both valid, the one matching the note; else as written."""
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
    """Usable rows of emulator_labels.csv, reading order."""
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
