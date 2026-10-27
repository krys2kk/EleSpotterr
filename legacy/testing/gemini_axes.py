"""
End-to-end check with REAL axes from the vision model (Gemini), as in production.

    python testing/gemini_axes.py collect      # 1 test photo per class -> Gemini (127 calls, resumable)
    python testing/gemini_axes.py collect --dev 10   # 10 random DEV photos (design check of axis refinement)
    python testing/gemini_axes.py compare      # VLM value vs band reader on the same photos

collect runs the production backend.ai_service.identify_components on each photo, with the
band decoder switched off for the duration, so the returned value is what the vision model
read by itself. The resistor's axis, box and that raw value are cached in
testing/cache/gemini_axes.json after every photo; a photo already in the cache is never sent
again. The band reader is then evaluated on these axes with
    python testing/evaluate_bands.py run --split test --axes gemini
(direction_known=True, as in production), and compare puts the numbers side by side.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from testing.archive_dataset import load_samples  # noqa: E402
from testing.auto_axis import background_of  # noqa: E402

CACHE = ROOT / "testing" / "cache" / "gemini_axes.json"
VALUE_RTOL = 0.005


def pick_photos():
    """One test photo per class, rotating the preferred background so all of them appear."""
    by_class: dict[str, list] = {}
    for s in load_samples("test"):
        by_class.setdefault(s.cls, []).append(s)
    picks = []
    for k, cls in enumerate(sorted(by_class)):
        photos = sorted(by_class[cls], key=lambda s: s.index)
        wanted = [(k + j) % 5 for j in range(5)]
        for w in wanted:
            match = [s for s in photos if s.index % 5 == w]
            if match:
                picks.append(match[0])
                break
    return picks


def parse_ohms(text) -> float | None:
    """Parse the vision model's value string ("4700", "4.7k", "4K7", "220 Ω", "1M")."""
    if text is None:
        return None
    t = str(text).strip().lower().replace("ω", "").replace("ohms", "").replace("ohm", "").replace(" ", "")
    m = re.fullmatch(r"(\d+)([rkm])(\d+)", t)  # 4k7 / 1r5 notation
    if m:
        mult = {"r": 1, "k": 1e3, "m": 1e6}[m.group(2)]
        return float(f"{m.group(1)}.{m.group(3)}") * mult
    m = re.fullmatch(r"([\d.]+)([kmr]?)", t)
    if not m:
        return None
    try:
        return float(m.group(1)) * {"": 1, "r": 1, "k": 1e3, "m": 1e6}[m.group(2)]
    except ValueError:
        return None


def pick_dev_sample(n: int, seed: int):
    """n random photos from the dev split - the only Gemini axes allowed to guide design."""
    import random

    dev = load_samples("dev")
    return sorted(random.Random(seed).sample(dev, n), key=lambda s: s.rel)


def collect(picks=None):
    from backend import ai_service

    # the band decoder off -> comp.value is the vision model's own reading
    ai_service._decode_resistor_from_image = lambda *a, **k: None

    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    picks = pick_photos() if picks is None else picks
    todo = [s for s in picks if s.rel not in cache]
    print(f"{len(picks)} photos picked, {len(todo)} not yet sent")
    for i, s in enumerate(todo, 1):
        content = s.path.read_bytes()
        entry = {"error": None}
        for model in ai_service.FALLBACKS:
            try:
                comps = ai_service.identify_components(content, mime_type="image/jpeg", model=model)
            except Exception as exc:  # the production function lets some API errors escape
                entry["error"] = f"{model}: {exc!r}"
                continue
            if comps:
                entry = {"error": None, "model": model}
                break
        else:
            comps = []
        resistors = [c for c in comps if "resistor" in (c.type or "").lower() or "resistor" in (c.name or "").lower()]
        if resistors:
            c = max(resistors, key=lambda c: (c.location[2] - c.location[0]) * (c.location[3] - c.location[1]))
            entry.update({
                "n_components": len(comps),
                "box": list(c.location),
                "axis_start": list(c.axis[0]) if c.axis else None,
                "axis_end": list(c.axis[1]) if c.axis else None,
                "vlm_value": c.value,
                "vlm_ohms": parse_ohms(c.value),
            })
        else:
            entry.update({"n_components": len(comps), "axis_start": None, "axis_end": None})
        cache[s.rel] = entry
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
        print(f"  [{i}/{len(todo)}] {s.rel}: axis={'yes' if entry.get('axis_start') else 'no'} "
              f"vlm_value={entry.get('vlm_value')} {entry.get('error') or ''}")
        time.sleep(0.5)


REFINED_CACHE = ROOT / "testing" / "cache" / "gemini_refined_axes.json"


def refined_axes(force: bool = False) -> dict:
    """Gemini axes after backend.axis_refine (computed locally - no API calls), cached."""
    import numpy as np

    from backend.axis_refine import refine_axis
    from backend.config import BAND_READER_CONFIG as cfg
    from backend.utils import load_image_from_bytes

    raw = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    out = {} if force or not REFINED_CACHE.exists() else json.loads(REFINED_CACHE.read_text(encoding="utf-8"))
    for rel, entry in raw.items():
        if rel in out or not entry.get("axis_start"):
            continue
        img = np.asarray(load_image_from_bytes((ROOT / "archive" / rel).read_bytes()))
        r = refine_axis(img, entry["axis_start"], entry["axis_end"], entry["box"], cfg)
        out[rel] = {"axis_start": list(r["axis_start"]), "axis_end": list(r["axis_end"]),
                    "box": list(r["box"]), "refined": r["refined"], "reason": r.get("reason", "")}
    REFINED_CACHE.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def compare():
    from backend.config import BAND_READER_CONFIG as cfg
    from testing.evaluate_bands import evaluate, load_axis_source, load_columns, summarize

    raw = json.loads(CACHE.read_text(encoding="utf-8"))
    samples = [s for s in load_samples("test") if s.rel in raw]
    n = len(samples)
    gem_axes, _ = load_axis_source("gemini")
    auto_axes, _ = load_axis_source("auto")
    gem_rows = {r["rel"]: r for r in evaluate(samples, load_columns(samples, gem_axes, cfg, "gemini"), cfg, True)}
    ref_axes, _ = load_axis_source("gemini_refined")
    ref_rows = {r["rel"]: r for r in evaluate(samples, load_columns(samples, ref_axes, cfg, "gemini_refined"), cfg, True)}
    n_refined = sum(1 for s in samples if ref_axes.get(s.rel, {}).get("refined"))
    auto_rows = {r["rel"]: r for r in evaluate(samples, load_columns(samples, auto_axes, cfg, "auto"), cfg, False)}

    def ok(v, s):
        return v is not None and abs(v - s.ohms) <= VALUE_RTOL * s.ohms

    vlm_ok = sum(ok(raw[s.rel].get("vlm_ohms"), s) for s in samples)
    found = sum(1 for s in samples if raw[s.rel].get("box"))
    with_axis = sum(1 for s in samples if s.rel in gem_axes)
    reader_ok = sum(1 for s in samples if gem_rows[s.rel].get("value_ok"))
    # what the app shows: the reader's value when it decodes, otherwise the VLM's
    app_ok = sum(
        ok(gem_rows[s.rel]["value"] if gem_rows[s.rel].get("decoded") else raw[s.rel].get("vlm_ohms"), s)
        for s in samples
    )
    auto_ok = sum(1 for s in samples if auto_rows[s.rel].get("value_ok"))
    ref_ok = sum(1 for s in samples if ref_rows[s.rel].get("value_ok"))

    def app_value(rows, s, gated):
        r = rows[s.rel]
        if r.get("decoded") and (not gated or r["confidence"] >= cfg.low_conf_threshold):
            return r["value"]
        return raw[s.rel].get("vlm_ohms")

    app_ref = sum(ok(app_value(ref_rows, s, False), s) for s in samples)
    app_ref_gated = sum(ok(app_value(ref_rows, s, True), s) for s in samples)
    app_gated = sum(ok(app_value(gem_rows, s, True), s) for s in samples)
    m = summarize(list(gem_rows.values()), cfg)
    lines = [
        f"# End-to-end check with Gemini axes - {n} test photos (1 per class)", "",
        "| measure | value |", "|---|---|",
        f"| resistor found by the VLM | {found}/{n} = {found / n:.1%} |",
        f"| VLM returned a usable axis | {with_axis}/{n} = {with_axis / n:.1%} |",
        f"| **value read by the VLM alone** | **{vlm_ok}/{n} = {vlm_ok / n:.1%}** |",
        f"| value read by the band reader on the VLM axis | {reader_ok}/{n} = {reader_ok / n:.1%} |",
        f"| **value shown by the app (reader, VLM as fallback)** | **{app_ok}/{n} = {app_ok / n:.1%}** |",
        f"| band reader on the auto-CV axis (same photos, for reference) | {auto_ok}/{n} = {auto_ok / n:.1%} |",
        f"| app, reader only when confident (else VLM) | {app_gated}/{n} = {app_gated / n:.1%} |",
        "", "### With the model's axis refined by CV (backend/axis_refine.py)", "",
        "| measure | value |", "|---|---|",
        f"| axes refined (others kept as the model gave them) | {n_refined}/{n} = {n_refined / n:.1%} |",
        f"| band reader on the refined axis | {ref_ok}/{n} = {ref_ok / n:.1%} |",
        f"| **app (reader, VLM as fallback)** | **{app_ref}/{n} = {app_ref / n:.1%}** |",
        f"| app, reader only when confident (else VLM) | {app_ref_gated}/{n} = {app_ref_gated / n:.1%} |",
        "",
        f"Band reader on Gemini axes: band count {m['band_count_ok']:.1%}, macro colour recall "
        f"{m['macro_recall']:.1%}, minimum {m['min_recall']:.1%} ({m['min_recall_colour']}), "
        f"direction {m['direction_ok']:.1%}.", "",
        "## Per background", "",
        "| background | n | VLM value | app value | app value, refined axis |", "|---|---|---|---|---|",
    ]
    for bg in ("wood", "paper", "notepad", "glossy cover", "printed page"):
        sub = [s for s in samples if background_of(s.index) == bg]
        if not sub:
            continue
        v = sum(ok(raw[s.rel].get("vlm_ohms"), s) for s in sub)
        a = sum(ok(app_value(gem_rows, s, False), s) for s in sub)
        r_ = sum(ok(app_value(ref_rows, s, False), s) for s in sub)
        lines.append(f"| {bg} | {len(sub)} | {v / len(sub):.0%} | {a / len(sub):.0%} | {r_ / len(sub):.0%} |")
    out = ROOT / "testing" / "out" / "report_gemini_e2e.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("report:", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["collect", "compare"])
    parser.add_argument("--dev", type=int, default=0,
                        help="collect N random DEV photos instead of the 127 test ones")
    parser.add_argument("--seed", type=int, default=20261013)
    args = parser.parse_args()
    if args.cmd == "collect":
        collect(pick_dev_sample(args.dev, args.seed) if args.dev else None)
    else:
        compare()


if __name__ == "__main__":
    main()
