"""
End-to-end evaluation of the exported pipeline, exactly as the backend runs it: cached VLM answer
-> backend.bands.reader on the full original photo -> value, with the VLM's own value as fallback.

    python training/evaluate.py --split val
    python training/evaluate.py --split test        # once, at the very end
    python training/evaluate.py --split emulator
    python training/evaluate.py --split val --source ozcan
    python training/evaluate.py --split val --model-dir DIR   # another exported model, reports go to DIR

Writes training/runs/eval_<split>.md (eval_<split>_ozcan.md for the ozcan photos, which count only
once their bands are confirmed in the hand review). "old127" is the subset of 127 test photos (one per class)
the old pipeline was measured on, for a like-for-like comparison; with 4B-1R-T5 excluded from the
data (training/datasets.py) it has 126.

Resistors flagged in the band position review (bad axis, unclear) are left out of "val" and
"train", which take part in training and model selection. "test", "old127" and "emulator" keep
them: a bad axis is a real error of the vision model that the app makes too.
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.bands.band_net import BandNetModel  # noqa: E402
from backend.bands.reader import read  # noqa: E402
from training import vlm_cache  # noqa: E402
from training.datasets import archive_samples, photo_path  # noqa: E402
from training.profiles import Item, labelled_items  # noqa: E402

RUNS = ROOT / "training" / "runs"
OLD_PIPELINE = {"band reader, Gemini axes refined": 0.740, "app (reader, VLM fallback)": 0.764}


def old127_keys() -> set[str]:
    """One test photo per class with a rotating background, as picked for the old pipeline."""
    by_class: dict[str, list] = defaultdict(list)
    for s in archive_samples("test"):
        by_class[s.cls].append(s)
    keys = set()
    for k, cls in enumerate(sorted(by_class)):
        photos = sorted(by_class[cls], key=lambda s: s.index)
        for w in [(k + j) % 5 for j in range(5)]:
            match = [s for s in photos if s.index % 5 == w]
            if match:
                keys.add(match[0].rel)
                break
    return keys


def parse_ohms(text: str):
    t = (text or "").strip().lower().replace("ω", "").replace("ohms", "").replace("ohm", "").replace(" ", "")
    mult = {"r": 1, "k": 1e3, "m": 1e6}
    try:
        return float(t[:-1]) * mult[t[-1]] if t and t[-1] in mult else float(t)
    except ValueError:
        return None


def _close(a, b) -> bool:
    return a is not None and b is not None and abs(a - b) <= 1e-3 * max(abs(b), 1e-9)


def evaluate_item(it: Item, model: BandNetModel, images: dict) -> dict:
    row = {"key": it.record.key, "body": it.body, "background": it.background, "label": " ".join(it.bands),
           "detected": it.detected}
    entry = vlm_cache.load(it.record.source, it.record.photo)
    det = entry["detections"][it.record.detection] if it.detected else None
    vlm_ohms = parse_ohms(det["value"]) if det else None
    if not it.detected:
        row.update(net_ok=False, app_ok=False, seq_ok=False, count_ok=False, warnings=[], confidence=0.0,
                   predicted=None, vlm_ok=False)
        return row
    path = photo_path(it.record.source, it.record.photo)
    if path not in images:
        with Image.open(path) as im:
            images.clear()  # keep one photo in memory; emulator photos hold several resistors
            images[path] = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    result = read(images[path], tuple(det["axis"][0]), tuple(det["axis"][1]), model)
    r = result.reading
    net_ok = r is not None and _close(r.ohms, it.ohms)
    row.update(
        predicted=" ".join(r.bands) if r else None, confidence=result.confidence, warnings=result.warnings,
        net_ok=net_ok, vlm_ok=_close(vlm_ohms, it.ohms),
        app_ok=net_ok if r is not None else _close(vlm_ohms, it.ohms),
        seq_ok=r is not None and tuple(r.bands) == it.bands,
        count_ok=r is not None and len(r.bands) == len(it.bands),
        axis_px=result.geometry.axis_px, tilt=result.geometry.tilt_deg,
        diameter_px=result.geometry.diameter_px, sharpness=result.geometry.sharpness,
    )
    return row


def colour_recall(rows: list[dict]) -> dict:
    seen, hit = Counter(), Counter()
    for row in rows:
        label = row["label"].split()
        pred = (row["predicted"] or "").split()
        seen.update(label)
        for block in difflib.SequenceMatcher(None, label, pred, autojunk=False).get_matching_blocks():
            hit.update(label[block.a:block.a + block.size])
    return {c: (hit[c] / seen[c], seen[c]) for c in sorted(seen, key=lambda c: -seen[c])}


def _rate(rows, key) -> str:
    return f"{np.mean([r[key] for r in rows]):.1%}" if rows else "-"


def report(rows: list[dict], split: str, model: BandNetModel, flagged_out: int = 0) -> str:
    lines = [f"# Evaluation — split `{split}`", "",
             f"Model trained {model.meta.get('trained')}, validation at export: "
             f"{model.meta.get('validation', {}).get('value', float('nan')):.1%} value.", ""]
    if flagged_out:
        lines += [f"{flagged_out} resistors flagged as a bad axis or unclear are left out.", ""]
    if split == "emulator":
        lines += ["The exported model was fine-tuned on these photos, so this is its fit to training data; "
                  "the held-out estimate is emulator_cv.md.", ""]
    lines += ["| measure | value |", "|---|---|",
             f"| resistors | {len(rows)} |",
             f"| VLM gave a usable axis | {_rate(rows, 'detected')} |",
             f"| **value correct — band network** | **{_rate(rows, 'net_ok')}** |",
             f"| value correct — app (network, VLM value when no reading) | {_rate(rows, 'app_ok')} |",
             f"| value correct — VLM alone | {_rate(rows, 'vlm_ok')} |",
             f"| exact band sequence | {_rate(rows, 'seq_ok')} |",
             f"| band count | {_rate(rows, 'count_ok')} |"]
    warned = [r for r in rows if r["detected"] and r["warnings"]]
    clean = [r for r in rows if r["detected"] and not r["warnings"]]
    lines += [f"| readings with a warning | {len(warned)} ({len(warned) / max(1, len(rows)):.0%}) |",
              f"| value correct without / with a warning | {_rate(clean, 'net_ok')} / {_rate(warned, 'net_ok')} |", ""]
    if split in ("test", "old127"):
        lines += ["Old pipeline on the 127-photo subset (incl. the now excluded 4B-1R-T5): "
                  + ", ".join(f"{k} {v:.1%}" for k, v in OLD_PIPELINE.items()), ""]
    for group in ("body", "background"):
        lines += [f"## By {group}", "", "| group | n | value (network) | sequence |", "|---|---|---|---|"]
        for g in sorted({r[group] for r in rows}):
            sub = [r for r in rows if r[group] == g]
            lines.append(f"| {g} | {len(sub)} | {_rate(sub, 'net_ok')} | {_rate(sub, 'seq_ok')} |")
        lines.append("")
    lines += ["## Colour recall (sequence alignment)", "", "| colour | n | recall |", "|---|---|---|"]
    lines += [f"| {c} | {n} | {rec:.1%} |" for c, (rec, n) in colour_recall([r for r in rows if r["detected"]]).items()]
    lines += ["", "## Confidence calibration", "", "| confidence | n | value correct |", "|---|---|---|"]
    for lo, hi in ((0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)):
        sub = [r for r in rows if r["detected"] and lo <= r["confidence"] < hi]
        lines.append(f"| {lo:.1f}–{min(hi, 1):.1f} | {len(sub)} | {_rate(sub, 'net_ok')} |")
    lines += ["", "## Warnings", "", "| warning | n |", "|---|---|"]
    counts = Counter(w.split(" (")[0].split(" —")[0] for r in rows for w in r["warnings"])
    lines += [f"| {w} | {n} |" for w, n in counts.most_common()]
    return "\n".join(lines) + "\n"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test", "old127", "emulator", "train"], required=True)
    parser.add_argument("--source", choices=["archive", "ozcan"], default="archive",
                        help="photo set of the train / val / test splits (ignored for old127 and emulator)")
    parser.add_argument("--model-dir", type=Path, default=None,
                        help="evaluate the model exported there instead of backend/models; reports are written there too")
    args = parser.parse_args()
    items = [it for it in labelled_items() if it.bands]  # ozcan photos count once their bands are reviewed
    if args.split == "old127":
        keys = old127_keys()
        items = [it for it in items if it.record.source == "archive" and it.record.photo in keys]
    elif args.split == "emulator":
        items = [it for it in items if it.split == "emulator"]
    else:
        items = [it for it in items if it.split == args.split and it.record.source == args.source]
    flagged_out = 0
    if args.split in ("val", "train"):
        flagged_out = sum(it.flagged for it in items)
        items = [it for it in items if not it.flagged]
    model = BandNetModel(args.model_dir) if args.model_dir else BandNetModel()
    images: dict = {}
    rows = [evaluate_item(it, model, images) for it in sorted(items, key=lambda it: it.record.key)]
    out = args.model_dir or RUNS
    out.mkdir(parents=True, exist_ok=True)
    name = args.split if args.source == "archive" or args.split in ("old127", "emulator") else f"{args.split}_{args.source}"
    text = report(rows, name, model, flagged_out)
    (out / f"eval_{name}.md").write_text(text, encoding="utf-8")
    (out / f"eval_{name}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
