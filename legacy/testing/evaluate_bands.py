"""
Evaluate backend/band_reader.py on the labelled archive/ photos.

    python testing/evaluate_bands.py run   --split dev [--set key=value ...] [--tag name]
    python testing/evaluate_bands.py sweep --split dev key=v1,v2,v3 [--set key=value ...]
    python testing/evaluate_bands.py run   --split test --axes gemini   # Gemini axes, 127 photos

Axis source: the auto-CV fixture (testing/auto_axis.py) by default - no reading direction,
so the reader runs with direction_known=False. With --axes gemini the cached axes from
testing/gemini_axes.py are used with direction_known=True, as in production.

Everything after sampling depends only on the per-column median colours of the ribbon, so
they are cached in testing/cache/ and a full dev run takes seconds. The cache key includes the
ribbon parameters, so sweeping those rebuilds it.

Metrics (see the report header for definitions): axis coverage, band count, per-colour recall
from a sequence alignment (macro + minimum), direction, exact sequence, value, decode
failures, confidence calibration; split by body type and background.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.band_reader import column_medians, read_columns, ribbon_half_width, sample_axis_strip  # noqa: E402
from backend.config import BAND_READER_CONFIG, BandReaderConfig  # noqa: E402
from testing.archive_dataset import load_samples  # noqa: E402
from testing.auto_axis import background_of, load_axes, leads_of  # noqa: E402

CACHE_DIR = ROOT / "testing" / "cache"
OUT = ROOT / "testing" / "out"
GEMINI_AXES = CACHE_DIR / "gemini_axes.json"
COLOURS = ["black", "brown", "red", "orange", "yellow", "green", "blue", "violet", "gray", "white", "gold", "silver"]
MISSING = "<missed>"
VALUE_RTOL = 0.005


# ------------------------------------------------------------------------------------------
# configuration overrides
# ------------------------------------------------------------------------------------------

def make_config(overrides: list[str] | None) -> BandReaderConfig:
    cfg = BAND_READER_CONFIG
    fields = {f.name: f for f in dataclasses.fields(BandReaderConfig)}
    changes = {}
    for item in overrides or []:
        key, value = item.split("=", 1)
        if key not in fields:
            raise SystemExit(f"unknown config key: {key}")
        current = getattr(cfg, key)
        if isinstance(current, tuple):
            elem = type(current[0]) if current else float
            changes[key] = tuple(elem(v) for v in value.split(",")) if value else ()
        elif isinstance(current, bool):
            changes[key] = value.lower() in ("1", "true", "yes")
        else:
            changes[key] = type(current)(value)
    return dataclasses.replace(cfg, **changes)


# ------------------------------------------------------------------------------------------
# axes and column cache
# ------------------------------------------------------------------------------------------

def load_axis_source(source: str) -> tuple[dict, bool]:
    """{rel: {"axis_start", "axis_end", "box"}} for usable axes, and direction_known."""
    if source == "auto":
        axes = {rel: a for rel, a in load_axes().items() if a.get("ok")}
        return axes, False
    if source == "gemini":
        raw = json.loads(GEMINI_AXES.read_text(encoding="utf-8")) if GEMINI_AXES.exists() else {}
        axes = {rel: a for rel, a in raw.items() if a.get("axis_start") and a.get("axis_end")}
        return axes, True
    if source == "gemini_refined":
        from testing.gemini_axes import refined_axes

        return refined_axes(), True
    raise SystemExit(f"unknown axis source: {source}")


def _ribbon_key(cfg: BandReaderConfig, source: str) -> str:
    key = f"{source}|{cfg.ribbon_frac}|{cfg.ribbon_min_px}|{cfg.ribbon_max_box_frac}"
    return hashlib.sha1(key.encode()).hexdigest()[:10]


def load_columns(samples, axes, cfg: BandReaderConfig, source: str) -> dict:
    """Per-column median RGB of the sampling ribbon for every sample with an axis (cached)."""
    from backend.utils import load_image_from_bytes

    path = CACHE_DIR / f"columns_{_ribbon_key(cfg, source)}.npz"
    cached = dict(np.load(path)) if path.exists() else {}
    cols = {}
    missing = []
    for s in samples:
        if s.rel not in axes:
            continue
        key = s.rel.replace("/", "__")
        if key in cached:
            cols[s.rel] = cached[key]
        else:
            missing.append(s)
    if missing:
        print(f"  sampling {len(missing)} ribbons (cache {path.name}) ...")
        for s in missing:
            a = axes[s.rel]
            img = np.asarray(load_image_from_bytes(s.path.read_bytes()))
            half = ribbon_half_width(a["axis_start"], a["axis_end"], a["box"], cfg)
            strip = sample_axis_strip(img, a["axis_start"], a["axis_end"], half)
            med = column_medians(strip)
            cols[s.rel] = med
            cached[s.rel.replace("/", "__")] = med
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **cached)
    return cols


# ------------------------------------------------------------------------------------------
# alignment and metrics
# ------------------------------------------------------------------------------------------

def align(label: list[str], pred: list[str]):
    """
    Needleman-Wunsch alignment of predicted colours to the label.
    Returns (score, pairs) with pairs = [(label_colour or None, pred_colour or None)].
    """
    match, mismatch, gap = 2, -1, -1
    n, m = len(label), len(pred)
    score = np.zeros((n + 1, m + 1), int)
    score[:, 0] = gap * np.arange(n + 1)
    score[0, :] = gap * np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diag = score[i - 1, j - 1] + (match if label[i - 1] == pred[j - 1] else mismatch)
            score[i, j] = max(diag, score[i - 1, j] + gap, score[i, j - 1] + gap)
    pairs, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and score[i, j] == score[i - 1, j - 1] + (match if label[i - 1] == pred[j - 1] else mismatch):
            pairs.append((label[i - 1], pred[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and score[i, j] == score[i - 1, j] + gap:
            pairs.append((label[i - 1], None))
            i -= 1
        else:
            pairs.append((None, pred[j - 1]))
            j -= 1
    return int(score[n, m]), pairs[::-1]


def evaluate(samples, cols, cfg, direction_known: bool):
    rows = []
    for s in samples:
        label = list(s.bands)
        if s.rel not in cols:
            rows.append({"rel": s.rel, "sample": s, "axis": False})
            continue
        r = read_columns(cols[s.rel], cfg=cfg, direction_known=direction_known, debug=False)
        pred = list(r.bands)
        fwd_score, fwd_pairs = align(label, pred)
        rev_score, rev_pairs = align(label[::-1], pred)
        # colour metric is direction-agnostic: take the orientation that aligns better
        if rev_score > fwd_score:
            pairs = [(lc, pc) for lc, pc in rev_pairs]
        else:
            pairs = fwd_pairs
        value_ok = r.value_ohms is not None and abs(r.value_ohms - s.ohms) <= VALUE_RTOL * s.ohms
        rows.append({
            "rel": s.rel, "sample": s, "axis": True,
            "label": label, "pred": pred, "pairs": pairs,
            "count_ok": len(pred) == len(label),
            "direction_ok": fwd_score >= rev_score,
            "seq_ok": pred == label,
            "value_ok": value_ok,
            "decoded": r.value_ohms is not None,
            "value": r.value_ohms,
            "confidence": r.confidence,
            "reason": r.reason,
        })
    return rows


def summarize(rows, cfg) -> dict:
    with_axis = [r for r in rows if r["axis"]]
    n_all, n = len(rows), len(with_axis)
    per_colour_total, per_colour_hit = Counter(), Counter()
    confusion = defaultdict(Counter)
    extras = Counter()
    for r in with_axis:
        for lc, pc in r["pairs"]:
            if lc is None:
                extras[pc] += 1
                continue
            per_colour_total[lc] += 1
            confusion[lc][pc if pc is not None else MISSING] += 1
            if pc == lc:
                per_colour_hit[lc] += 1
    recall = {c: per_colour_hit[c] / per_colour_total[c] for c in COLOURS if per_colour_total[c]}
    count_ok = [r for r in with_axis if r["count_ok"]]
    decoded = [r for r in with_axis if r["decoded"]]
    wrong_decoded = [r for r in decoded if not r["value_ok"]]
    flagged = [r for r in wrong_decoded if r["confidence"] < cfg.low_conf_threshold]
    return {
        "n_samples": n_all,
        "axis_coverage": n / n_all if n_all else 0.0,
        "n_evaluated": n,
        "band_count_ok": len(count_ok) / n if n else 0.0,
        "colour_recall": recall,
        "colour_n": dict(per_colour_total),
        "macro_recall": float(np.mean(list(recall.values()))) if recall else 0.0,
        "min_recall": min(recall.values()) if recall else 0.0,
        "min_recall_colour": min(recall, key=recall.get) if recall else "",
        "band_accuracy": sum(per_colour_hit.values()) / max(1, sum(per_colour_total.values())),
        "direction_ok": sum(r["direction_ok"] for r in count_ok) / len(count_ok) if count_ok else 0.0,
        "seq_ok": sum(r["seq_ok"] for r in with_axis) / n if n else 0.0,
        "value_ok": sum(r["value_ok"] for r in with_axis) / n if n else 0.0,
        "decode_rate": len(decoded) / n if n else 0.0,
        "wrong_flagged_low_conf": len(flagged) / len(wrong_decoded) if wrong_decoded else 0.0,
        "confusion": {k: dict(v) for k, v in confusion.items()},
        "extras": dict(extras),
    }


def headline(m: dict) -> str:
    return (f"count {m['band_count_ok']:.1%} | macroR {m['macro_recall']:.1%} | "
            f"minR {m['min_recall']:.1%} ({m['min_recall_colour']}) | band {m['band_accuracy']:.1%} | "
            f"seq {m['seq_ok']:.1%} | value {m['value_ok']:.1%} | dir {m['direction_ok']:.1%}")


# ------------------------------------------------------------------------------------------
# report
# ------------------------------------------------------------------------------------------

def _breakdown(rows, cfg, key_fn) -> list[tuple[str, dict]]:
    groups = defaultdict(list)
    for r in rows:
        groups[key_fn(r["sample"])].append(r)
    return [(k, summarize(v, cfg)) for k, v in sorted(groups.items())]


def _confusion_png(m: dict, path: Path, title: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = COLOURS + [MISSING]
    mat = np.zeros((len(COLOURS), len(cols)))
    for i, lc in enumerate(COLOURS):
        row = m["confusion"].get(lc, {})
        total = sum(row.values())
        for j, pc in enumerate(cols):
            mat[i, j] = row.get(pc, 0) / total if total else 0.0
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(COLOURS)), [f"{c} (n={m['colour_n'].get(c, 0)})" for c in COLOURS])
    ax.set_xlabel("predicted")
    ax.set_ylabel("true (label)")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if mat[i, j] >= 0.01:
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if mat[i, j] > 0.6 else "black")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_report(rows, m, cfg, args, tag: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"report_{args.split}_{args.axes}" + (f"_{tag}" if tag else "")
    png = OUT / f"{name}_confusion.png"
    _confusion_png(m, png, f"{args.split} / axes={args.axes} {tag}")
    lines = [
        f"# Band reader evaluation - split `{args.split}`, axes `{args.axes}` {tag}",
        "",
        f"Overrides: `{' '.join(args.set or []) or 'none'}`",
        "",
        "| metric | value |", "|---|---|",
        f"| samples | {m['n_samples']} |",
        f"| axis coverage | {m['axis_coverage']:.1%} ({m['n_evaluated']} evaluated) |",
        f"| band count correct | {m['band_count_ok']:.1%} |",
        f"| band colour accuracy (aligned, all bands) | {m['band_accuracy']:.1%} |",
        f"| **macro colour recall** | **{m['macro_recall']:.1%}** |",
        f"| **minimum colour recall** | **{m['min_recall']:.1%}** ({m['min_recall_colour']}) |",
        f"| direction correct (when count correct) | {m['direction_ok']:.1%} |",
        f"| exact band sequence | {m['seq_ok']:.1%} |",
        f"| value correct | {m['value_ok']:.1%} |",
        f"| decoded at all | {m['decode_rate']:.1%} |",
        f"| wrong values flagged low-confidence | {m['wrong_flagged_low_conf']:.1%} |",
        "",
        "## Recall per colour", "",
        "| colour | n | recall | most common confusions |", "|---|---|---|---|",
    ]
    for c in COLOURS:
        if c not in m["colour_recall"]:
            continue
        conf = Counter({k: v for k, v in m["confusion"].get(c, {}).items() if k != c})
        top = ", ".join(f"{k} {v}" for k, v in conf.most_common(3))
        lines.append(f"| {c} | {m['colour_n'][c]} | {m['colour_recall'][c]:.1%} | {top} |")
    lines += ["", f"Extra (spurious) bands: {m['extras']}", "", f"![confusion]({png.name})", ""]
    for title, fn in (("body", lambda s: s.body), ("background", lambda s: background_of(s.index)),
                      ("leads", lambda s: leads_of(s.index))):
        lines += [f"## By {title}", "", "| group | coverage | count | macro recall | seq | value |", "|---|---|---|---|---|---|"]
        for k, g in _breakdown(rows, BAND_READER_CONFIG, fn):
            lines.append(f"| {k} | {g['axis_coverage']:.1%} | {g['band_count_ok']:.1%} | "
                         f"{g['macro_recall']:.1%} | {g['seq_ok']:.1%} | {g['value_ok']:.1%} |")
        lines.append("")
    lines += ["## Confidence calibration", "", "| confidence | n | value correct |", "|---|---|---|"]
    decoded = [r for r in rows if r.get("decoded")]
    for lo, hi in ((0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)):
        b = [r for r in decoded if lo <= r["confidence"] < hi]
        if b:
            lines.append(f"| {lo:.1f}-{min(hi, 1.0):.1f} | {len(b)} | {sum(r['value_ok'] for r in b) / len(b):.1%} |")
    path = OUT / f"{name}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    results = [{k: v for k, v in r.items() if k not in ("sample", "pairs")} for r in rows]
    (OUT / f"{name}_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    return path


# ------------------------------------------------------------------------------------------
# fitting the colour model (dev split only)
# ------------------------------------------------------------------------------------------

MODEL_PATH = ROOT / "backend" / "band_colour_model.json"
# Spread floors per feature: a colour seen under narrow conditions must not become
# over-confident about them.
SD_FLOOR = {"hue": 6.0, "hue_rel": 6.0, "sat": 8.0, "sat_ratio": 0.05, "val_rel": 0.04, "sheen": 0.01}
MIN_FAMILY_SAMPLES = 8


def _wrap(d):
    return (np.asarray(d, dtype=np.float64) + 180.0) % 360.0 - 180.0


def _robust_params(values: np.ndarray, feature: str, circular: bool) -> list[float]:
    if circular:
        rad = np.deg2rad(values)
        c0 = float(np.degrees(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())))
        centre = c0 + float(np.median(_wrap(values - c0)))
        centre = (centre + 180.0) % 360.0 - 180.0 if feature == "hue_rel" else centre % 360.0
        spread = 1.4826 * float(np.median(np.abs(_wrap(values - centre))))
    else:
        centre = float(np.median(values))
        spread = 1.4826 * float(np.median(np.abs(values - centre)))
    return [round(centre, 4), round(max(spread, SD_FLOOR[feature]), 4)]


def _fit_params(pairs: list[tuple[str, dict]], features) -> dict:
    from backend.band_reader import CIRCULAR_FEATURES

    by_colour = defaultdict(list)
    for colour, feats in pairs:
        by_colour[colour].append(feats)
    out = {}
    for colour, rows in by_colour.items():
        out[colour] = {
            f: _robust_params(np.array([r[f] for r in rows]), f, f in CIRCULAR_FEATURES) for f in features
        }
        out[colour]["n"] = len(rows)
    return out


def _assigned_pairs(items, family=None):
    pairs = []
    for it in items:
        if family is not None and it["family"] != family:
            continue
        label = it["label"] if it["orient"] == 0 else it["label"][::-1]
        pairs += list(zip(label, it["feats"]))
    return pairs


# A colour too rare on one body family borrows the pooled parameters, but only for the
# features that physically transfer between bodies. Chromatic colours are defined by their
# paint (absolute hue and saturation) while their difference to the body changes with the
# body; achromatic ones are defined by their relation to the body (they take on its tint and
# lose its saturation) while their absolute hue is just the body tint. Non-transferable features
# are kept but made broad, so their log(sigma) acts as a tax on the borrowed estimate.
# Domain knowledge, not fitted: a hue-spread test is fooled by a colour seen on one body only
# (silver here appears only on blue bodies, so its "hue" is just the blue tint).
ACHROMATIC = ("black", "gray", "white", "silver")
# val_rel differs by kind (both measured on dev): for a chromatic colour it is a property of
# the body, not the paint (a blue band is ~0.6 of a bright tan body but ~0.95 of a darker blue
# one), so it does not transfer; for achromatic colours it is what tells black, gray, silver
# and white apart, so it must be kept.
TRANSFER = {"chromatic": ("hue", "sat", "sheen"), "achromatic": ("hue_rel", "sat_ratio", "val_rel", "sheen")}
BROAD_SD = {"hue": 90.0, "hue_rel": 90.0, "sat": 80.0, "sat_ratio": 0.6, "val_rel": 0.5, "sheen": 0.1}


def _transfer(colour: str, pooled: dict) -> dict:
    kind = "achromatic" if colour in ACHROMATIC else "chromatic"
    out = {}
    for f, val in pooled.items():
        if f == "n":
            continue
        out[f] = val if f in TRANSFER[kind] else [val[0], max(val[1], BROAD_SD[f])]
    out["n"] = 0
    out["transferred"] = kind
    return out


# Features that do NOT describe a colour, even inside one body family. The archive has a single
# body shade per family, so a fit happily learns a tight hue difference to the body for paint
# colours - which breaks on a differently tinted body. A chromatic band is its paint (absolute
# hue); an achromatic band is its relation to the body (it has no hue of its own).
NOT_INTRINSIC = {"chromatic": ("hue_rel", "sat_ratio"), "achromatic": ("hue",)}


def _intrinsic(colour: str, params: dict) -> dict:
    kind = "achromatic" if colour in ACHROMATIC else "chromatic"
    out = dict(params)
    for f in NOT_INTRINSIC[kind]:
        out[f] = [params[f][0], max(params[f][1], BROAD_SD[f])]
    return out


def _fit_model(items, families: bool) -> dict:
    from backend.band_reader import COLOUR_FEATURES

    pooled = _fit_params(_assigned_pairs(items), COLOUR_FEATURES)
    model = {"features": list(COLOUR_FEATURES), "colours": {c: _intrinsic(c, p) for c, p in pooled.items()}}
    if families:
        model["families"] = {}
        for fam in ("tan", "blue"):
            params = _fit_params(_assigned_pairs(items, fam), COLOUR_FEATURES)
            own = {c: _intrinsic(c, p) for c, p in params.items() if p["n"] >= MIN_FAMILY_SAMPLES}
            for c, pooled_params in model["colours"].items():
                if c not in own:
                    own[c] = _transfer(c, pooled_params)
            model["families"][fam] = own
    return model


def _label_nll(item, label, model, cfg) -> float:
    from backend.band_reader import CIRCULAR_FEATURES

    fam = model.get("families", {}).get(item["family"] or "", {})
    total = 0.0
    for colour, feats in zip(label, item["feats"]):
        params = fam.get(colour, model["colours"].get(colour))
        if params is None:
            return float("inf")
        for f in model["features"]:
            centre, sd = params[f]
            diff = feats[f] - centre
            if f in CIRCULAR_FEATURES:
                diff = float(_wrap(diff))
            z = min(abs(diff) / sd, cfg.z_cap)
            total += 0.5 * z * z + np.log(sd)
    return total


def cmd_fit(args):
    from datetime import date

    from backend import band_reader as br

    cfg = make_config(args.set)
    axes, _ = load_axis_source("auto")
    samples = load_samples("dev")  # fitting never sees the test split
    cols = load_columns(samples, axes, cfg, "auto")
    model = None
    history = []
    for rnd in range(args.rounds):
        br.set_colour_model(model)  # round 0: bootstrap prototypes
        items = []
        for s in samples:
            if s.rel not in cols:
                continue
            r = read_columns(cols[s.rel], cfg=cfg, direction_known=False, debug=False)
            if r.body is None or len(r.segments) != len(s.bands):
                continue
            names = [sg.name for sg in r.segments]
            label = list(s.bands)
            fwd = sum(a == b for a, b in zip(names, label))
            rev = sum(a == b for a, b in zip(names, label[::-1]))
            items.append({
                "label": label,
                "feats": [br.segment_features(sg, r.body) for sg in r.segments],
                "family": br.body_family(r.body),
                "orient": 0 if fwd >= rev else 1,
            })
        print(f"round {rnd}: {len(items)} photos with the right band count")
        for it_no in range(1, 21):
            model = _fit_model(items, args.families)
            changes = 0
            for it in items:
                o = 0 if _label_nll(it, it["label"], model, cfg) <= _label_nll(it, it["label"][::-1], model, cfg) else 1
                changes += o != it["orient"]
                it["orient"] = o
            print(f"  EM iteration {it_no}: {changes} orientation changes")
            if changes == 0:
                break
        model = _fit_model(items, args.families)
        history.append({"round": rnd, "photos": len(items), "em_iterations": it_no})
    model["meta"] = {
        "fitted": str(date.today()),
        "data": "archive/ dev split (testing/archive_dataset.py), auto-CV axes",
        "method": "label-constrained EM over reading orientation; robust median/MAD per feature",
        "sd_floor": SD_FLOOR,
        "rounds": history,
        "families": bool(args.families),
    }
    out = Path(args.out) if args.out else MODEL_PATH
    out.write_text(json.dumps(model, indent=1), encoding="utf-8")
    print("model written:", out)
    print("per colour n (pooled):", {c: p["n"] for c, p in model["colours"].items()})


# ------------------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------------------

def _samples_for(args):
    samples = load_samples(None if args.split == "all" else args.split)
    if args.axes in ("gemini", "gemini_refined"):
        axes, _ = load_axis_source("gemini")
        raw = json.loads(GEMINI_AXES.read_text(encoding="utf-8")) if GEMINI_AXES.exists() else {}
        samples = [s for s in samples if s.rel in raw]  # only the photos sent to Gemini
    return samples


def _use_model(args):
    """--model PATH evaluates a candidate colour model without replacing the production file."""
    if getattr(args, "model", ""):
        from backend.band_reader import set_colour_model

        if args.model == "none":  # hand-written bootstrap prototypes (the pre-tuning reader)
            set_colour_model(None)
        else:
            set_colour_model(json.loads(Path(args.model).read_text(encoding="utf-8")))


def cmd_run(args):
    _use_model(args)
    cfg = make_config(args.set)
    axes, direction_known = load_axis_source(args.axes)
    samples = _samples_for(args)
    cols = load_columns(samples, axes, cfg, args.axes)
    rows = evaluate(samples, cols, cfg, direction_known)
    m = summarize(rows, cfg)
    print(headline(m))
    if not args.no_report:
        print("report:", write_report(rows, m, cfg, args, args.tag))
    return m


def cmd_sweep(args):
    _use_model(args)
    key, values = args.param.split("=", 1)
    axes, direction_known = load_axis_source(args.axes)
    samples = _samples_for(args)
    print(f"sweep {key} on {args.split} ({len(samples)} samples)")
    for v in values.split(";") if ";" in values else values.split(","):
        cfg = make_config((args.set or []) + [f"{key}={v}"])
        cols = load_columns(samples, axes, cfg, args.axes)
        m = summarize(evaluate(samples, cols, cfg, direction_known), cfg)
        print(f"  {key}={v:>8s}: {headline(m)}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("run", "sweep"):
        p = sub.add_parser(name)
        p.add_argument("--split", default="dev", choices=["dev", "test", "all"])
        p.add_argument("--axes", default="auto", choices=["auto", "gemini", "gemini_refined"])
        p.add_argument("--set", nargs="*", help="config overrides key=value")
        p.add_argument("--model", default="", help="colour model JSON to evaluate instead of the production one")
        if name == "run":
            p.add_argument("--tag", default="")
            p.add_argument("--no-report", action="store_true")
        else:
            p.add_argument("param", help="key=v1,v2,v3 (use ; to separate tuple values)")
    p = sub.add_parser("fit-colours", help="fit backend/band_colour_model.json on the dev split")
    p.add_argument("--set", nargs="*", help="config overrides key=value")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--families", action="store_true", help="also fit per body family (tan / blue)")
    p.add_argument("--out", default="", help="write somewhere else than backend/band_colour_model.json")
    args = parser.parse_args()
    {"run": cmd_run, "sweep": cmd_sweep, "fit-colours": cmd_fit}[args.cmd](args)


if __name__ == "__main__":
    main()
