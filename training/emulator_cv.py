"""
Evaluation on the labelled emulator photos.

The same physical resistors appear on several photos, so a fold holds out a whole group of
resistors (column "group" of training/emulator_labels.csv), never a single photo - otherwise the
network would be tested on resistors it was trained on.

    python training/emulator_cv.py --config training/runs/best.json

Rows of the report: a model trained on archive only (tested on every emulator resistor), and one
model per held-out group trained on archive + the other groups. Writes training/runs/emulator_cv.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.bands.band_net import BandNetModel  # noqa: E402
from training.calibrate import calibrate  # noqa: E402
from training.evaluate import evaluate_item  # noqa: E402
from training.profiles import labelled_items  # noqa: E402
from training.train import RunConfig, export, fit, split_items  # noqa: E402

RUNS = ROOT / "training" / "runs"


def _train_and_evaluate(config, train_items, val_items, test_items) -> list[dict]:
    model, metrics, _ = fit(config, train_items, val_items, verbose=False)
    with tempfile.TemporaryDirectory() as tmp:
        export(model, config, metrics, thresholds={}, model_dir=Path(tmp))
        calibrate(Path(tmp))
        exported = BandNetModel(Path(tmp))
        images: dict = {}
        return [evaluate_item(it, exported, images) for it in test_items]


def _summary(name: str, rows: list[dict]) -> str:
    n = len(rows)
    rate = lambda key: np.mean([r[key] for r in rows]) if rows else float("nan")
    warned = sum(bool(r["warnings"]) for r in rows)
    wrong_warned = sum(bool(r["warnings"]) for r in rows if not r["net_ok"])
    wrong = sum(not r["net_ok"] for r in rows)
    return (f"| {name} | {n} | {rate('net_ok'):.1%} | {rate('seq_ok'):.1%} | {rate('app_ok'):.1%} | "
            f"{warned / max(1, n):.0%} | {wrong_warned}/{wrong} |")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    config = RunConfig.from_dict(json.loads(args.config.read_text(encoding="utf-8"))) if args.config else RunConfig()

    items = labelled_items()
    archive_train, val_items = split_items(items, use_emulator=False)
    emulator = [it for it in items if it.split == "emulator"]
    groups = sorted({it.group for it in emulator})
    print(f"emulator resistors {len(emulator)}, groups {groups}")

    lines = ["# Emulator photos — evaluation by groups of physical resistors", "",
             "| model / tested on | n | value (network) | sequence | value (app) | with a warning | wrong readings warned |",
             "|---|---|---|---|---|---|---|"]
    all_rows = {}
    rows = _train_and_evaluate(config, archive_train, val_items, emulator)
    all_rows["archive only"] = rows
    lines.append(_summary("archive only → all emulator", rows))
    for group in groups:
        train = archive_train + [it for it in emulator if it.group != group]
        rows = _train_and_evaluate(config, train, val_items, [it for it in emulator if it.group == group])
        all_rows[f"held out {group}"] = rows
        lines.append(_summary(f"archive + other groups → {group}", rows))
        print(lines[-1], flush=True)

    text = "\n".join(lines) + "\n"
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "emulator_cv.md").write_text(text, encoding="utf-8")
    (RUNS / "emulator_cv.json").write_text(json.dumps(all_rows, indent=1, ensure_ascii=False, default=str),
                                           encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
