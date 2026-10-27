"""
Test fixture: estimate the resistor body axis of an archive/ photo with classical CV.

NOT production code. In the app the axis comes from the vision model; the archive has no
geometry annotations, so this fixture supplies an axis for evaluating the band reader in
isolation. It has no reading direction - the evaluation runs with direction_known=False.

Method (on a 320-px-wide copy):
  1. LOCAL background = per-channel median filter much wider than the body (handles
     vignetting and lighting gradients that defeat a single global background model);
  2. two foreground cues - Lab distance with lightness down-weighted, and chroma only (glossy
     covers: glare and letters are lightness, the body is colour) - each thresholded at Otsu
     and two offsets -> opening with a kernel wider than a lead (removes leads, page lines);
  3. every component of every mask gets a PCA axis trimmed to its thick part (lead stubs that
     survived the opening stick out thin at the ends), then is scored as a resistor body:
     aspect near 2.8, long enough (in these macro shots the body spans ~25-40 % of the frame;
     a short thick blob is an end cap or a band), solid fill, not cut by the frame, near the
     centre, little blown-out
     glare along the axis, and "bandiness" - colour must change along the candidate axis much
     more than across it (bands do; letters and background patches do not);
  4. the best candidate's trimmed axis is the result, ends pulled in slightly;
  5. quality gate on shape and bandiness. A failed gate = "axis unavailable", excluded from
     the colour metrics but counted in the coverage.

    python testing/auto_axis.py            # compute + cache all axes, print coverage
    python testing/auto_axis.py --sheets   # also render contact sheets for visual checking
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from testing.archive_dataset import load_samples  # noqa: E402

CACHE = ROOT / "testing" / "cache" / "auto_axis.json"
OUT = ROOT / "testing" / "out"
# The mask / trim / bandiness machinery is shared with production axis refinement.
from backend.axis_refine import END_PULL_IN  # noqa: E402
from backend.axis_refine import bandiness as _bandiness  # noqa: E402
from backend.axis_refine import foreground_masks as _foreground_masks  # noqa: E402
from backend.axis_refine import thick_axis as _thick_axis  # noqa: E402

WORK_WIDTH = 320
# Gate thresholds checked against contact sheets of accepted AND rejected axes: tan bodies
# carry lower-contrast bands than blue ones, so bandiness alone cannot be strict.
GATE = {"aspect": (1.8, 5.0), "area_frac": (0.004, 0.30), "fill": 0.6, "bandiness": 1.0, "glare": 0.12,
        "length_frac": (0.15, 0.8)}

BACKGROUNDS = {1: "wood", 2: "paper", 3: "notepad", 4: "glossy cover", 0: "printed page"}


def background_of(index: int) -> str:
    """Photo index -> background (from archive/README.md + a contact sheet of one class)."""
    return BACKGROUNDS[index % 5]


def leads_of(index: int) -> str:
    return "straight" if index <= 5 else "bent"


def estimate_axis(image_rgb: np.ndarray) -> dict:
    """Axis of the most resistor-like foreground blob, in original-image pixels."""
    h0, w0 = image_rgb.shape[:2]
    scale = WORK_WIDTH / w0
    small = cv2.resize(image_rgb, (WORK_WIDTH, int(round(h0 * scale))), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (3, 3), 0)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    h, w = lab.shape[:2]

    best = None
    for cue, fg in _foreground_masks(small):
        n, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 0.002 * h * w:
                continue
            blob = np.where(labels == i, 255, 0).astype(np.uint8)
            contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contour = max(contours, key=cv2.contourArea)
            filled = np.zeros_like(blob)
            cv2.drawContours(filled, [contour], -1, 255, thickness=cv2.FILLED)
            fit = _thick_axis(filled)
            if fit is None:
                continue
            (cx, cy), theta, long_side, short_side = fit
            short_side = max(short_side, 1e-6)
            aspect = long_side / short_side
            # fill and area of the trimmed body: pixels of the blob inside the axis rectangle
            ux, uy = math.cos(theta), math.sin(theta)
            yy, xx = np.nonzero(filled)
            tt = (xx - cx) * ux + (yy - cy) * uy
            inside = np.abs(tt) <= long_side / 2.0
            area = float(inside.sum())
            fill = area / max(1e-6, long_side * short_side)
            area_frac = area / (h * w)
            band, glare = _bandiness(lab, (cx, cy), theta, long_side, short_side)
            x, y, bw, bh = cv2.boundingRect(contour)
            touches = (x <= 1) + (y <= 1) + (x + bw >= w - 1) + (y + bh >= h - 1)
            length_frac = long_side / w
            score = (
                math.log1p(band)
                + 1.5 * min(length_frac / 0.3, 1.0)
                - 1.5 * abs(math.log(aspect / 2.8))
                + 2.0 * fill
                - 6.0 * glare
                - 0.6 * touches
                - 1.0 * math.hypot(cx / w - 0.5, cy / h - 0.5)
            )
            if best is None or score > best["score"]:
                best = dict(score=score, cue=cue, contour=contour, centre=(cx, cy), theta=theta,
                            long=long_side, aspect=aspect, fill=fill, area_frac=area_frac, band=band,
                            glare=glare, length_frac=length_frac)
    if best is None:
        return {"ok": False, "reason": "no candidate blob"}

    cx, cy = best["centre"]
    ux, uy = math.cos(best["theta"]), math.sin(best["theta"])
    half = 0.5 * best["long"] * (1.0 - END_PULL_IN)
    start = ((cx - half * ux) / scale, (cy - half * uy) / scale)
    end = ((cx + half * ux) / scale, (cy + half * uy) / scale)
    x, y, bw, bh = cv2.boundingRect(best["contour"])
    box = (int(x / scale), int(y / scale), int((x + bw) / scale), int((y + bh) / scale))

    reasons = []
    if not GATE["aspect"][0] <= best["aspect"] <= GATE["aspect"][1]:
        reasons.append(f"aspect {best['aspect']:.2f}")
    if not GATE["area_frac"][0] <= best["area_frac"] <= GATE["area_frac"][1]:
        reasons.append(f"area {best['area_frac']:.3f}")
    if best["fill"] < GATE["fill"]:
        reasons.append(f"fill {best['fill']:.2f}")
    if best["band"] < GATE["bandiness"]:
        reasons.append(f"bandiness {best['band']:.1f}")
    if not GATE["length_frac"][0] <= best["length_frac"] <= GATE["length_frac"][1]:
        reasons.append(f"length {best['length_frac']:.2f}")
    if best["glare"] > GATE["glare"]:
        reasons.append(f"glare {best['glare']:.2f}")
    return {
        "ok": not reasons,
        "reason": ", ".join(reasons),
        "cue": best["cue"],
        "axis_start": [round(start[0], 1), round(start[1], 1)],
        "axis_end": [round(end[0], 1), round(end[1], 1)],
        "box": list(box),
        "aspect": round(best["aspect"], 2),
        "area_frac": round(best["area_frac"], 4),
        "fill": round(best["fill"], 3),
        "bandiness": round(best["band"], 2),
        "glare": round(best["glare"], 3),
        "length_frac": round(best["length_frac"], 3),
    }


def load_axes() -> dict:
    return json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}


def compute_all(force: bool = False) -> dict:
    from backend.utils import load_image_from_bytes

    axes = {} if force else load_axes()
    samples = load_samples()
    todo = [s for s in samples if s.rel not in axes]
    for i, s in enumerate(todo, 1):
        img = np.asarray(load_image_from_bytes(s.path.read_bytes()))
        axes[s.rel] = estimate_axis(img)
        if i % 200 == 0:
            print(f"  {i}/{len(todo)}")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(axes, indent=1), encoding="utf-8")
    return axes


def contact_sheet(samples, axes, path: Path, cols: int = 8, thumb_w: int = 240):
    from backend.utils import load_image_from_bytes

    tiles = []
    for s in samples:
        img = np.asarray(load_image_from_bytes(s.path.read_bytes()))
        a = axes[s.rel]
        sc = thumb_w / img.shape[1]
        t = cv2.resize(img, (thumb_w, int(img.shape[0] * sc)), interpolation=cv2.INTER_AREA).copy()
        colour = (0, 255, 0) if a["ok"] else (255, 0, 0)
        if "axis_start" in a:
            p0 = tuple(int(v * sc) for v in a["axis_start"])
            p1 = tuple(int(v * sc) for v in a["axis_end"])
            cv2.line(t, p0, p1, colour, 2)
            cv2.circle(t, p0, 4, (255, 255, 0), -1)
        label = f"{s.cls}-{s.index}" + ("" if a["ok"] else " X")
        cv2.rectangle(t, (0, 0), (thumb_w, 14), (0, 0, 0), -1)
        cv2.putText(t, label, (3, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.38, colour, 1, cv2.LINE_AA)
        tiles.append(t)
    th = tiles[0].shape[0]
    rows = math.ceil(len(tiles) / cols)
    sheet = np.zeros((rows * th, cols * thumb_w, 3), np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * th:(r + 1) * th, c * thumb_w:(c + 1) * thumb_w] = t[:th]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="recompute every axis")
    parser.add_argument("--sheets", action="store_true", help="render contact sheets")
    args = parser.parse_args()

    axes = compute_all(force=args.force)
    samples = load_samples()
    ok = [s for s in samples if axes[s.rel]["ok"]]
    print(f"coverage: {len(ok)}/{len(samples)} = {len(ok) / len(samples):.1%}")
    for body in ("tan", "blue"):
        sub = [s for s in samples if s.body == body]
        print(f"  {body:4s}: {sum(axes[s.rel]['ok'] for s in sub)}/{len(sub)}")
    for bg in BACKGROUNDS.values():
        sub = [s for s in samples if background_of(s.index) == bg]
        print(f"  {bg:13s}: {sum(axes[s.rel]['ok'] for s in sub)}/{len(sub)}")

    if args.sheets:
        # one photo per class, rotating through the backgrounds so every background is seen
        picks = [s for s in samples if s.index == 1 + (sum(map(ord, s.cls)) % 10)]
        for n, chunk in enumerate(range(0, len(picks), 64)):
            print("sheet:", contact_sheet(picks[chunk:chunk + 64], axes, OUT / f"axis_sheet_{n}.jpg"))
        failed = [s for s in samples if not axes[s.rel]["ok"]]
        if failed:
            print("failures:", contact_sheet(failed[:96], axes, OUT / "axis_sheet_failed.jpg"))
        one = [s for s in samples if s.cls == "4B-1K-T5"]
        print("one class:", contact_sheet(one, axes, OUT / "axis_sheet_one_class.jpg", cols=5))


if __name__ == "__main__":
    main()
