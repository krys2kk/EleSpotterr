"""
Crops of every banded resistor from the cached VLM answers.
    python training/crops.py   # rebuild training/crops/ (no API calls)
index.json: photo, detection, axis/box in crop px, axis length in original px. No labels (joined at load).
Single-resistor sources w/o a banded resistor -> miss (crop = None).
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from training import vlm_cache  # noqa: E402
from training.datasets import EMULATOR, archive_samples, emulator_photos, ozcan_samples  # noqa: E402

SINGLE = ("archive", "ozcan")  # sources with one resistor per photo

CROPS = ROOT / "training" / "crops"
INDEX = CROPS / "index.json"
MARGIN = 0.35          # margin around box and axis (* axis length)
MAX_AXIS_PX = 400      # larger ones downscaled (profile = 128 columns anyway)


@dataclass
class CropRecord:
    source: str                       # "archive" | "emulator" | "ozcan"
    photo: str                        # path relative to the source dir
    detection: int                    # VLM detection index, -1 = miss
    crop: Optional[str]               # file in training/crops/, None = miss
    axis: Optional[list[list[float]]] # [start, end] crop px, start = VLM reading start
    box: Optional[list[float]]        # VLM body box, crop px
    axis_px: float                    # axis length in the original photo
    scale: float                      # crop px per original px

    @property
    def key(self) -> str:
        return f"{self.source}/{self.photo}#{self.detection}"


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def _cut(image: np.ndarray, detection: dict) -> tuple[np.ndarray, list, list, float, float]:
    (sx, sy), (ex, ey) = detection["axis"]
    length = math.dist((sx, sy), (ex, ey))
    x1, y1, x2, y2 = detection["box"]
    m = MARGIN * length
    left = int(max(0, min(x1, sx, ex) - m))
    top = int(max(0, min(y1, sy, ey) - m))
    right = int(min(image.shape[1], max(x2, sx, ex) + m))
    bottom = int(min(image.shape[0], max(y2, sy, ey) + m))
    crop = image[top:bottom, left:right]
    scale = min(1.0, MAX_AXIS_PX / max(1.0, length))
    if scale < 1.0:
        # cv2.resize = cvResize (Rafajłowicz 2009, p. 61; see backend/bands/features.py)
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    shift = lambda x, y: [(x - left) * scale, (y - top) * scale]
    return crop, [shift(sx, sy), shift(ex, ey)], shift(x1, y1) + shift(x2, y2), length, scale


def build() -> list[CropRecord]:
    CROPS.mkdir(parents=True, exist_ok=True)
    jobs = [("archive", s.rel, s.path) for s in archive_samples()]
    jobs += [("emulator", p.relative_to(EMULATOR).as_posix(), p) for p in emulator_photos()]
    jobs += [("ozcan", s.rel, s.path) for s in ozcan_samples()]
    records, missing_cache = [], 0
    for source, rel, path in jobs:
        entry = vlm_cache.load(source, rel)
        if entry is None:
            missing_cache += 1
            continue
        banded = [(i, d) for i, d in enumerate(entry["detections"])
                  if d["axis"] and d["type"].lower() == "resistor" and d["technology"] == "THT"]
        if source in SINGLE:
            # 1 resistor per photo: largest banded one, else miss
            if not banded:
                records.append(CropRecord(source, rel, -1, None, None, None, 0.0, 1.0))
                continue
            banded = [max(banded, key=lambda t: (t[1]["box"][2] - t[1]["box"][0]) * (t[1]["box"][3] - t[1]["box"][1]))]
        if not banded:
            continue
        image = _load_rgb(path)
        for i, det in banded:
            crop, axis, box, length, scale = _cut(image, det)
            name = f"{source}__{rel.replace('/', '__').removesuffix('.jpg')}__{i}.jpg"
            cv2.imwrite(str(CROPS / name), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
            records.append(CropRecord(source, rel, i, name, axis, box, length, scale))
    INDEX.write_text(json.dumps([asdict(r) for r in records], indent=1), encoding="utf-8")
    for source in SINGLE:
        mine = [r for r in records if r.source == source]
        print(f"{source}: {len(mine)} photos, {sum(r.crop is None for r in mine)} without a banded resistor")
    print(f"{len(records)} records, {missing_cache} photos without a cached VLM answer")
    return records


def load_index() -> list[CropRecord]:
    return [CropRecord(**r) for r in json.loads(INDEX.read_text(encoding="utf-8"))]


def read_crop(record: CropRecord) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(CROPS / record.crop)), cv2.COLOR_BGR2RGB)


if __name__ == "__main__":
    build()
