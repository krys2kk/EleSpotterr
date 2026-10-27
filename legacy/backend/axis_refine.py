"""
Refine the resistor axis the vision model returned, with classical CV.

The vision model points at the right resistor and gets the direction right (median 0.9 deg off
on the archive test photos), but its axis is roughly the diagonal of its own bounding box:
~20 % longer than the body - running onto the end caps' surroundings and the leads - and in
about one photo in eight its whole box sits next to the body. The band reader then samples
background and leads as if they were body or bands.

Division of labour: the model says "about here, about this way", CV says "exactly here".
  1. crop a window around the model's box with a wide margin (the body may lie outside it);
  2. foreground masks from the local background (two cues: lightness-weighted Lab distance
     and chroma only - glossy surfaces are lightness, the body is colour), several thresholds,
     an opening wider than a lead;
  3. every component gets a PCA axis trimmed to its THICK part (lead stubs stick out thin);
  4. candidates must agree with the model's axis in direction, position and length, and look
     like a resistor body (aspect, solid fill, little blown-out glare, colour changing along
     the axis - bands - more than across it);
  5. the best candidate replaces the model's axis; its reading direction is taken from the
     model. Without a convincing candidate the model's axis is kept unchanged.

The same mask / trim / bandiness machinery produces the reference axes of the test fixture
(testing/auto_axis.py), where it was developed and checked on contact sheets.
"""

from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

LEAD_KERNEL_FRAC = 0.03    # opening kernel as a fraction of the work width (wider than a lead)
THICK_FRAC = 0.55          # the axis keeps only the part of the blob at least this thick
END_PULL_IN = 0.04         # axis ends moved inwards by this fraction of the length
# Lightness weight per cue. Lightness-weighted works on matte backgrounds (wood, paper,
# notepad, printed page); chroma-only survives glossy surfaces.
CUES = {"lab": 0.6, "chroma": 0.15}
GLARE_L = 230              # OpenCV 8-bit Lab lightness above which a sample counts as blown out ...
GLARE_CHROMA = 14          # ... when it is also nearly colourless
# Acceptance of the final candidate (same thresholds as the fixture's gate).
GATE = {"aspect": (1.8, 5.0), "fill": 0.6, "bandiness": 1.0, "glare": 0.12}


def foreground_masks(small: np.ndarray, bg_median_frac: float = 0.45):
    """Yield (cue, binary mask) pairs: distance from a median-filtered local background."""
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    k = min(255, int(bg_median_frac * small.shape[1]) | 1)
    bg = np.dstack([cv2.medianBlur(lab[..., c], k) for c in range(3)]).astype(np.float32)
    diff = lab.astype(np.float32) - bg
    kk = max(3, int(round(LEAD_KERNEL_FRAC * small.shape[1])) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk))
    for name, w_l in CUES.items():
        dist = np.sqrt((diff[..., 0] * w_l) ** 2 + diff[..., 1] ** 2 + diff[..., 2] ** 2)
        d8 = np.clip(dist / max(float(np.percentile(dist, 99.5)), 1e-6) * 255, 0, 255).astype(np.uint8)
        otsu, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # several thresholds per cue: glare makes the histogram multimodal and Otsu alone can
        # split at the wrong mode
        for t in (otsu, 0.7 * otsu, 1.3 * otsu):
            fg = np.where(d8 > t, 255, 0).astype(np.uint8)
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
            fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
            yield name, fg


def bandiness(lab: np.ndarray, centre, theta: float, length: float, thick: float):
    """
    (bandiness, glare): how strongly colour changes ALONG the candidate axis compared with
    ACROSS it - bands make a resistor body vary along its axis; glare, letters and background
    patches do not prefer that direction - and the share of blown-out colourless samples.
    """
    cx, cy = centre
    ux, uy = math.cos(theta), math.sin(theta)
    n_along = max(8, int(length * 0.85))
    half_across = max(2, int(thick * 0.25))
    ts = np.linspace(-0.425 * length, 0.425 * length, n_along)
    ss = np.arange(-half_across, half_across + 1)
    xs = cx + ts[:, None] * ux - ss[None, :] * uy
    ys = cy + ts[:, None] * uy + ss[None, :] * ux
    samples = cv2.remap(lab.astype(np.float32), xs.astype(np.float32), ys.astype(np.float32),
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    cols = np.median(samples, axis=1)                       # (n_along, 3)
    along = float(np.mean(np.linalg.norm(np.diff(cols, axis=0), axis=1)))
    rows = np.median(samples, axis=0)                       # (2*half+1, 3)
    across = float(np.mean(np.linalg.norm(np.diff(rows, axis=0), axis=1)))
    spread = float(np.mean(np.std(cols, axis=0)))
    # blown-out, colourless samples = specular glare (glossy covers); a body is never mostly that
    chroma = np.hypot(samples[..., 1] - 128.0, samples[..., 2] - 128.0)
    glare = float(np.mean((samples[..., 0] > GLARE_L) & (chroma < GLARE_CHROMA)))
    return spread * along / (across + 1.0), glare


def thick_axis(blob: np.ndarray):
    """
    Body axis of a blob, trimmed to its THICK part.

    Lead stubs next to the end caps survive the opening on low-contrast bodies and make the
    blob - and a minAreaRect axis - run onto the leads. Along the principal direction the
    body is several times wider than any lead remnant, so the axis is cut to where the blob
    is at least THICK_FRAC of its typical width, then re-fitted on that part.
    Returns (centre, theta, length, thickness) or None.
    """
    ys, xs = np.nonzero(blob)
    if len(xs) < 30:
        return None
    pts = np.column_stack([xs, ys]).astype(np.float64)
    for _ in range(2):  # fit -> trim -> refit on the trimmed body
        c = pts.mean(axis=0)
        _, vecs = np.linalg.eigh(np.cov((pts - c).T))
        u = vecs[:, 1]
        n = np.array([-u[1], u[0]])
        t = (pts - c) @ u
        s = (pts - c) @ n
        bins = np.floor(t - t.min()).astype(int)
        width = np.zeros(bins.max() + 1)
        np.maximum.at(width, bins, s)
        low = np.full(bins.max() + 1, np.inf)
        np.minimum.at(low, bins, s)
        width = np.where(np.isfinite(low), width - low, 0.0)
        typical = float(np.percentile(width[width > 0], 75))
        thick = width >= THICK_FRAC * typical
        # Leads only stick out at the ENDS. A thin stretch inside the body (the waist between
        # the end caps on a low-contrast body) must not split it, so gaps shorter than one
        # body width are bridged; a longer thin stretch is a lead connecting to something else.
        gap_max = int(round(typical))
        idx = np.flatnonzero(thick)
        if len(idx) == 0:
            return None
        runs, run_start = [], idx[0]
        for a, b in zip(idx[:-1], idx[1:]):
            if b - a > gap_max:
                runs.append((run_start, a + 1))
                run_start = b
        runs.append((run_start, idx[-1] + 1))
        mass = [float(width[r0:r1].sum()) for r0, r1 in runs]
        r0, r1 = runs[int(np.argmax(mass))]
        keep = (bins >= r0) & (bins < r1)
        if keep.sum() < 30:
            return None
        pts = pts[keep]
    c = pts.mean(axis=0)
    _, vecs = np.linalg.eigh(np.cov((pts - c).T))
    u = vecs[:, 1]
    t = (pts - c) @ u
    s = (pts - c) @ np.array([-u[1], u[0]])
    centre = c + u * (t.max() + t.min()) / 2.0 + np.array([-u[1], u[0]]) * (s.max() + s.min()) / 2.0
    return (float(centre[0]), float(centre[1])), math.atan2(u[1], u[0]), float(t.max() - t.min()), \
        float(np.percentile(np.abs(s), 95) * 2.0)


def describe_blob(filled: np.ndarray, lab: np.ndarray) -> Optional[dict]:
    """Trimmed axis and resistor-likeness features of one filled blob (work-image pixels)."""
    fit = thick_axis(filled)
    if fit is None:
        return None
    (cx, cy), theta, long_side, short_side = fit
    short_side = max(short_side, 1e-6)
    ux, uy = math.cos(theta), math.sin(theta)
    yy, xx = np.nonzero(filled)
    inside = np.abs((xx - cx) * ux + (yy - cy) * uy) <= long_side / 2.0
    area = float(inside.sum())
    band, glare = bandiness(lab, (cx, cy), theta, long_side, short_side)
    return {
        "centre": (cx, cy), "theta": theta, "long": long_side, "thick": short_side,
        "aspect": long_side / short_side, "fill": area / max(1e-6, long_side * short_side),
        "area": area, "band": band, "glare": glare,
    }


def refine_axis(image_rgb: np.ndarray, axis_start, axis_end, box, cfg) -> dict:
    """
    Replace the vision model's axis by the axis of the resistor body found near it.

    Returns {"refined": bool, "axis_start", "axis_end", "box", "reason", ...}; when refined is
    False the model's axis and box are returned unchanged.
    """
    keep = {"refined": False, "axis_start": tuple(axis_start), "axis_end": tuple(axis_end), "box": tuple(box)}
    s0 = np.array(axis_start, float)
    e0 = np.array(axis_end, float)
    length = float(np.linalg.norm(e0 - s0))
    if length < 8:
        return {**keep, "reason": "model axis too short"}
    u0 = (e0 - s0) / length
    centre0 = (s0 + e0) / 2.0

    h_img, w_img = image_rgb.shape[:2]
    x1, y1, x2, y2 = box
    pad = cfg.refine_pad_frac * max(x2 - x1, y2 - y1, length)
    cx0, cy0 = max(0, int(min(x1, s0[0], e0[0]) - pad)), max(0, int(min(y1, s0[1], e0[1]) - pad))
    cx1, cy1 = min(w_img, int(max(x2, s0[0], e0[0]) + pad)), min(h_img, int(max(y2, s0[1], e0[1]) + pad))
    crop = image_rgb[cy0:cy1, cx0:cx1]
    if crop.shape[0] < 16 or crop.shape[1] < 16:
        return {**keep, "reason": "window too small"}
    scale = cfg.refine_work_width / crop.shape[1]
    small = cv2.resize(crop, (cfg.refine_work_width, max(8, int(round(crop.shape[0] * scale)))),
                       interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (3, 3), 0)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)

    best = None
    for _cue, fg in foreground_masks(small, cfg.refine_bg_median_frac):
        n, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 30:
                continue
            blob = np.where(labels == i, 255, 0).astype(np.uint8)
            contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contour = max(contours, key=cv2.contourArea)
            filled = np.zeros_like(blob)
            cv2.drawContours(filled, [contour], -1, 255, thickness=cv2.FILLED)
            d = describe_blob(filled, lab)
            if d is None:
                continue
            # back to image pixels, compared with the model's axis
            c_img = np.array([cx0 + d["centre"][0] / scale, cy0 + d["centre"][1] / scale])
            u = np.array([math.cos(d["theta"]), math.sin(d["theta"])])
            angle = math.degrees(math.acos(min(1.0, abs(float(u @ u0)))))
            ratio = d["long"] / scale / length
            offset = float(np.linalg.norm(c_img - centre0)) / length
            if angle > cfg.refine_max_angle_deg or not cfg.refine_len_ratio[0] <= ratio <= cfg.refine_len_ratio[1]:
                continue
            score = (
                math.log1p(d["band"])
                + 2.0 * d["fill"]
                - 6.0 * d["glare"]
                - 1.5 * abs(math.log(d["aspect"] / 2.8))
                - 3.0 * offset
                - 0.05 * angle
                + 1.0 * min(ratio / 0.8, 1.0)
            )
            if best is None or score > best["score"]:
                x, y, bw, bh = cv2.boundingRect(contour)
                best = {**d, "score": score, "c_img": c_img, "u": u, "angle": angle, "ratio": ratio,
                        "offset": offset, "bbox": (x, y, bw, bh)}
    if best is None:
        return {**keep, "reason": "no body-like blob agreeing with the model axis"}

    reasons = []
    if not GATE["aspect"][0] <= best["aspect"] <= GATE["aspect"][1]:
        reasons.append(f"aspect {best['aspect']:.2f}")
    if best["fill"] < GATE["fill"]:
        reasons.append(f"fill {best['fill']:.2f}")
    if best["band"] < GATE["bandiness"]:
        reasons.append(f"bandiness {best['band']:.1f}")
    if best["glare"] > GATE["glare"]:
        reasons.append(f"glare {best['glare']:.2f}")
    if reasons:
        return {**keep, "reason": "candidate rejected: " + ", ".join(reasons)}

    u = best["u"] if float(best["u"] @ u0) >= 0 else -best["u"]  # reading direction from the model
    half = 0.5 * best["long"] / scale * (1.0 - END_PULL_IN)
    start = best["c_img"] - half * u
    end = best["c_img"] + half * u
    x, y, bw, bh = best["bbox"]
    new_box = (int(cx0 + x / scale), int(cy0 + y / scale), int(cx0 + (x + bw) / scale), int(cy0 + (y + bh) / scale))
    return {
        "refined": True,
        "axis_start": (round(float(start[0]), 1), round(float(start[1]), 1)),
        "axis_end": (round(float(end[0]), 1), round(float(end[1]), 1)),
        "box": new_box,
        "reason": "",
        "angle_change_deg": round(best["angle"], 2),
        "length_ratio": round(best["ratio"], 3),
        "centre_shift": round(best["offset"], 3),
    }
