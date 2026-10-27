"""
Resistor colour-band reader driven by the axis the vision model provides.

Colour convention - the only one used in this module:
  * images are RGB uint8 (PIL after EXIF transpose -> np.asarray);
  * HSV comes from cv2.cvtColor(rgb, COLOR_RGB2HSV): H in [0, 180) is multiplied by 2 to
    DEGREES [0, 360); S and V stay in 0-255;
  * every threshold and colour parameter is expressed in (hue degrees, S 0-255, V relative to
    the body, where 1.0 means "as bright as the body right there");
  * the model's body-colour prior arrives as [h, s, v] in 0-255 (prompt contract) and is
    converted with h * 360 / 255.

Pipeline:
  1. ribbon of samples along the axis (warpAffine straightens it; column 0 is axis_start, so
     the reading direction the model gave is preserved), one median colour per column;
  2. body estimate (two passes, body columns only) + illumination envelope -> per-column
     values relative to the body;
  3. 1D band/body separation: a "bandness" signal (darker counts more than brighter), several
     threshold candidates, each ranked by geometry, EIA decodability, unexplained signal left
     outside the bands and a soft band-count prior from the measured body colour;
  4. colour classification by a data-fitted model (band_colour_model.json): per colour and
     body family a robust diagonal Gaussian over body-relative features, plus EIA role priors;
  5. decoding in both directions, verified against EIA structure, E-series and value range;
     confidence from the weakest band's classification margin.

Tuned and evaluated on the labelled archive/ photos - see testing/evaluate_bands.py.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from backend.config import BAND_READER_CONFIG, SEGMENTATION_CONFIG, BandReaderConfig
from backend.resistor_detection import decode_bands, format_resistance, is_standard_value

# Colours that may legally sit in the tolerance position (EIA). The first four are by far the
# most common ones and get the positional bonus in classify_band.
TOLERANCE_COLOURS = ("gold", "silver", "brown", "red", "green", "blue", "violet", "gray")
TOLERANCE_BONUS_COLOURS = TOLERANCE_COLOURS[:4]
METALLIC = ("gold", "silver")

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ColourPrototype:
    name: str
    hue_deg: Optional[float]  # None -> achromatic, hue is ignored
    sat: float
    val_rel: float            # brightness relative to the body (1.0 == body)
    w_hue: float = 1.0
    w_sat: float = 1.0
    metallic: bool = False


# Hand-written BOOTSTRAP prototypes. The reader classifies with the data-fitted model in
# band_colour_model.json (see colour_scores); these are used only when that file is absent -
# in particular for the first iteration of fitting it (testing/evaluate_bands.py fit-colours).
BOOTSTRAP_PROTOTYPES: tuple[ColourPrototype, ...] = (
    ColourPrototype("black",  None, 40,  0.30, w_hue=0.0, w_sat=1.5),
    ColourPrototype("brown",  25,   150, 0.60, w_sat=0.3),
    ColourPrototype("red",    5,    210, 0.85, w_sat=0.3),
    ColourPrototype("orange", 25,   230, 1.00, w_sat=0.3),
    ColourPrototype("yellow", 55,   220, 1.10, w_sat=0.3),
    ColourPrototype("green",  120,  180, 0.70, w_sat=0.3),
    ColourPrototype("blue",   220,  200, 0.70, w_sat=0.3),
    ColourPrototype("violet", 280,  160, 0.60, w_sat=0.3),
    ColourPrototype("gray",   None, 30,  0.75, w_hue=0.0),
    ColourPrototype("white",  None, 25,  1.30, w_hue=0.0),
    ColourPrototype("gold",   45,   140, 0.90, w_hue=0.5, w_sat=0.3, metallic=True),
    ColourPrototype("silver", None, 30,  1.00, w_hue=0.0, metallic=True),
)


COLOUR_MODEL_PATH = Path(__file__).with_name("band_colour_model.json")
# Per-segment features of the colour model. hue_rel is the signed hue difference to the body:
# achromatic bands take on the body tint, so for them it is tight while absolute hue is not.
COLOUR_FEATURES = ("hue", "hue_rel", "sat", "sat_ratio", "val_rel", "sheen")
CIRCULAR_FEATURES = ("hue", "hue_rel")


def _load_colour_model() -> Optional[dict]:
    try:
        return json.loads(COLOUR_MODEL_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


_COLOUR_MODEL: Optional[dict] = _load_colour_model()


def set_colour_model(model: Optional[dict]) -> None:
    """Swap the colour model at runtime (used by the fitting harness; None = bootstrap)."""
    global _COLOUR_MODEL
    _COLOUR_MODEL = model


# NIEUZYWANE: nigdzie nie wywolywane (harness uzywa tylko set_colour_model)
# def get_colour_model() -> Optional[dict]:
#     return _COLOUR_MODEL


@dataclass
class BodyEstimate:
    hue_deg: float
    sat: float
    val: float
    chromatic: bool
    prior_agrees: Optional[bool]  # None when the prior is missing or not comparable


@dataclass
class BandSegment:
    start: int
    end: int  # exclusive, in trimmed-column coordinates
    hue_deg: float
    sat: float
    val: float
    val_rel: float
    sat_rel: float
    sheen: float  # std of val_rel inside the segment (metallic bands glitter)
    name: str = ""
    margin: float = 0.0

    @property
    def width(self) -> int:
        return self.end - self.start


@dataclass
class BandReadResult:
    bands: list[str] = field(default_factory=list)
    value_ohms: Optional[float] = None
    value_str: Optional[str] = None
    confidence: float = 0.0
    direction: str = "unknown"
    segments: list[BandSegment] = field(default_factory=list)
    body: Optional[BodyEstimate] = None
    reason: str = ""
    debug_path: Optional[str] = None


# --------------------------------------------------------------------------------------------
# small numeric helpers
# --------------------------------------------------------------------------------------------

def _circ_diff_deg(a, b):
    d = np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) % 360.0
    return np.minimum(d, 360.0 - d)


def _circ_mean_deg(h_deg, weights=None) -> float:
    h = np.deg2rad(np.asarray(h_deg, dtype=np.float64))
    w = np.ones_like(h) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.sum() <= 0:
        w = np.ones_like(h)
    ang = math.atan2(float((w * np.sin(h)).sum()), float((w * np.cos(h)).sum()))
    return math.degrees(ang) % 360.0


def _running_median(x: np.ndarray, window: float) -> np.ndarray:
    n = len(x)
    window = int(window) | 1
    window = max(3, min(window, (n - 1) | 1))
    pad = window // 2
    xp = np.pad(x, pad, mode="reflect")
    return np.median(np.lib.stride_tricks.sliding_window_view(xp, window), axis=1)


def _smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0 or len(x) < 3:
        return x
    radius = max(1, int(round(3 * sigma)))
    radius = min(radius, len(x) - 1)
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(x, radius, mode="reflect"), k, mode="valid")


def _smooth_hue(h_deg: np.ndarray, sigma: float) -> np.ndarray:
    h = np.deg2rad(h_deg)
    return np.degrees(np.arctan2(_smooth(np.sin(h), sigma), _smooth(np.cos(h), sigma))) % 360.0


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) of every True run, end exclusive."""
    runs = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def _clean_mask(mask: np.ndarray, min_len: int, max_gap: Optional[int] = None) -> np.ndarray:
    """
    1D close-then-open: fill interior gaps shorter than max_gap, drop runs shorter than min_len.

    The two are separate on purpose: on densely banded resistors the body gap between two
    bands can be narrower than the narrowest band, and closing it would merge the bands.
    """
    max_gap = min_len if max_gap is None else max_gap
    m = mask.copy()
    for s, e in _runs(~m):
        if e - s < max_gap and s > 0 and e < len(m):
            m[s:e] = True
    for s, e in _runs(m):
        if e - s < min_len:
            m[s:e] = False
    return m


# --------------------------------------------------------------------------------------------
# 1. sampling
# --------------------------------------------------------------------------------------------

def sample_axis_strip(image_rgb: np.ndarray, axis_start, axis_end, half_width: int) -> np.ndarray:
    """
    Straighten the ribbon around the axis into a (2*half_width+1, L, 3) RGB strip.

    Column 0 is axis_start, so the model's reading direction is preserved; rows are the offset
    across the axis.
    """
    x0, y0 = float(axis_start[0]), float(axis_start[1])
    x1, y1 = float(axis_end[0]), float(axis_end[1])
    length = int(round(math.hypot(x1 - x0, y1 - y0)))
    if length < 2:
        raise ValueError(f"axis too short ({length} px)")
    angle = math.degrees(math.atan2(y1 - y0, x1 - x0))
    # Rotating by +angle about axis_start lays the axis along +x with axis_start fixed in place;
    # the extra translation then moves axis_start to (0, half_width).
    matrix = cv2.getRotationMatrix2D((x0, y0), angle, 1.0)
    matrix[0, 2] -= x0
    matrix[1, 2] += half_width - y0
    return cv2.warpAffine(
        image_rgb,
        matrix,
        (length, 2 * half_width + 1),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def column_medians(strip_rgb: np.ndarray) -> np.ndarray:
    """(L, 3) float32: the median RGB of every column across the ribbon."""
    return np.median(strip_rgb.astype(np.float32), axis=0)


def columns_to_hsv(med_rgb: np.ndarray, cfg: BandReaderConfig):
    """One (H deg, S, V) per column from the column medians, lightly smoothed along the axis."""
    rgb = np.clip(np.round(med_rgb), 0, 255).astype(np.uint8).reshape(1, -1, 3)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[0].astype(np.float64)
    h = _smooth_hue(hsv[:, 0] * 2.0, cfg.smooth_sigma_px)
    s = _smooth(hsv[:, 1], cfg.smooth_sigma_px)
    v = _smooth(hsv[:, 2], cfg.smooth_sigma_px)
    return h, s, v


# NIEUZYWANE: nigdzie nie wywolywane
# def strip_columns(strip_rgb: np.ndarray, cfg: BandReaderConfig):
#     """One (H deg, S, V) per column: the median colour across the ribbon, lightly smoothed."""
#     return columns_to_hsv(column_medians(strip_rgb), cfg)


def ribbon_half_width(axis_start, axis_end, box, cfg: BandReaderConfig) -> int:
    """Half-width of the sampling ribbon for a given axis and bounding box."""
    length = math.hypot(axis_end[0] - axis_start[0], axis_end[1] - axis_start[1])
    box_w = abs(box[2] - box[0])
    box_h = abs(box[3] - box[1])
    half = int(round(cfg.ribbon_frac * length))
    return max(cfg.ribbon_min_px, min(half, int(cfg.ribbon_max_box_frac * max(1, min(box_w, box_h)))))


# --------------------------------------------------------------------------------------------
# 2. body and illumination
# --------------------------------------------------------------------------------------------

def estimate_body(h, s, v, cfg: BandReaderConfig, prior_hsv=None):
    """
    Robust body colour and the illumination envelope along the axis.

    Two passes. Globally the bands are a minority of the columns, so plain medians land on
    the body (pass 1). Locally that is not true - three digit bands packed together dominate
    any window around them, and a running median taken over all columns would then follow
    the bands instead of the body. So the envelope and the colour statistics are recomputed
    on body columns only, with the envelope interpolated across the bands (pass 2).
    """
    n = len(v)
    min_band = max(2, int(round(cfg.min_band_frac * n)))

    # pass 1: global baseline with a flat envelope
    s0 = float(np.median(s))
    body0 = BodyEstimate(_circ_mean_deg(h, weights=s), s0, float(np.median(v)), s0 >= cfg.achromatic_sat, None)
    d0, _, _ = _bandness(h, s, v, body0, np.full(n, max(body0.val, 1.0)), cfg)
    band0 = _clean_mask(d0 > _otsu_threshold(d0), min_band)
    body_cols = np.flatnonzero(~band0)
    if len(body_cols) < max(5, n // 5):  # degenerate split - trust every column instead
        body_cols = np.arange(n)

    # pass 2: body-only statistics, envelope interpolated across the bands
    s_body = float(np.median(s[body_cols]))
    h_body = _circ_mean_deg(h[body_cols], weights=s[body_cols])
    env_body = _running_median(v[body_cols], cfg.env_window_frac * len(body_cols))
    v_env = np.interp(np.arange(n), body_cols, env_body)
    chromatic = s_body >= cfg.achromatic_sat

    prior_agrees: Optional[bool] = None
    if prior_hsv is not None:
        prior_h = float(prior_hsv[0]) * 360.0 / 255.0
        prior_s = float(prior_hsv[1])
        # Hue is only comparable when both sides are clearly chromatic.
        if prior_s >= cfg.prior_min_sat and s_body >= cfg.prior_min_sat:
            prior_agrees = bool(_circ_diff_deg(prior_h, h_body) <= cfg.prior_hue_disagree_deg)
            if not prior_agrees:
                print(
                    f"[band_reader] VLM body colour disagrees: prior hue {prior_h:.0f} deg vs "
                    f"measured {h_body:.0f} deg"
                )
    body = BodyEstimate(h_body, s_body, float(np.median(v[body_cols])), chromatic, prior_agrees)
    return body, v_env


# --------------------------------------------------------------------------------------------
# 3. band / body separation
# --------------------------------------------------------------------------------------------

def _bandness(h, s, v, body: BodyEstimate, v_env, cfg: BandReaderConfig):
    v_rel = v / np.maximum(v_env, 1.0)
    s_rel = s - body.sat
    # hue only counts when both the column and the body are saturated enough for it to mean
    # anything; each term is scaled so that 1.0 means "clearly a different colour than the body"
    gate = np.clip(np.minimum(s, body.sat) / cfg.hue_gate_sat, 0.0, 1.0)
    dh = _circ_diff_deg(h, body.hue_deg)
    # Darker than the body is strong evidence of a band; brighter alone is weak - the body
    # bulges between bands and catches the light. Bright bands (white, silver, yellow, gold)
    # also differ in saturation or hue, so they stay visible through the other two terms.
    val_scale = np.where(v_rel < 1.0, cfg.band_val_scale, cfg.band_val_scale_bright)
    d = np.sqrt(
        cfg.w_hue * (gate * dh / cfg.band_hue_scale_deg) ** 2
        + cfg.w_sat * (s_rel / cfg.band_sat_scale) ** 2
        + cfg.w_val * ((1.0 - v_rel) / val_scale) ** 2
    )
    return d, v_rel, s_rel


def _otsu_threshold(d: np.ndarray) -> float:
    top = float(d.max())
    if top <= 0:
        return 0.0
    u8 = np.clip(d / top * 255.0, 0, 255).astype(np.uint8).reshape(1, -1)
    t, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(t) / 255.0 * top


def _make_segment(start: int, end: int, h, s, v, v_rel, s_rel) -> BandSegment:
    sl = slice(start, end)
    return BandSegment(
        start=start,
        end=end,
        hue_deg=_circ_mean_deg(h[sl], weights=s[sl]),
        sat=float(np.median(s[sl])),
        val=float(np.median(v[sl])),
        val_rel=float(np.median(v_rel[sl])),
        sat_rel=float(np.median(s_rel[sl])),
        sheen=float(np.std(v_rel[sl])),
    )


def _body_like(seg: BandSegment, body: BodyEstimate, cfg: BandReaderConfig) -> bool:
    """A segment that passed the threshold but still looks like the body (shadow, highlight)."""
    hue_close = (not body.chromatic) or float(_circ_diff_deg(seg.hue_deg, body.hue_deg)) < cfg.body_like_hue_deg
    val_ok = (1.0 - cfg.body_like_val_rel) < seg.val_rel < (1.0 + cfg.body_like_val_rel_bright)
    return hue_close and abs(seg.sat_rel) < cfg.body_like_sat and val_ok


def _colour_step(h, s, v_rel, i: int, w: int, cfg: BandReaderConfig) -> float:
    """Colour difference between the w columns left of i and the w columns right of it."""
    left, right = slice(i - w, i), slice(i, i + w)
    s_left, s_right = float(np.mean(s[left])), float(np.mean(s[right]))
    gate = min(1.0, min(s_left, s_right) / cfg.hue_gate_sat)
    dh = gate * float(_circ_diff_deg(
        _circ_mean_deg(h[left], weights=s[left]), _circ_mean_deg(h[right], weights=s[right])
    ))
    ds = s_left - s_right
    dv = float(np.mean(v_rel[left]) - np.mean(v_rel[right]))
    return math.sqrt(
        (dh / cfg.band_hue_scale_deg) ** 2
        + (ds / cfg.band_sat_scale) ** 2
        + (dv / cfg.band_val_scale) ** 2
    )


def _split_run(start, end, h, s, v, v_rel, s_rel, body, cfg, min_band, depth=0):
    """
    Bands that touch have no body gap between them and come out of the threshold as one run.
    Split a run at its strongest internal colour step - but only when the two halves classify
    to different colours, so a highlight or shadow inside one band does not split it.
    """
    if depth >= 2 or end - start < 2 * min_band + 2:
        return [(start, end)]
    w = min_band
    best_i, best_step = None, 0.0
    for i in range(start + w, end - w + 1):
        step = _colour_step(h, s, v_rel, i, w, cfg)
        if step > best_step:
            best_i, best_step = i, step
    if best_i is None or best_step < cfg.split_step:
        return [(start, end)]
    # touching bands have similar widths; a lopsided split is a blurred band edge, not a band
    if min(best_i - start, end - best_i) < cfg.split_min_width_ratio * max(best_i - start, end - best_i):
        return [(start, end)]
    left = _make_segment(start, best_i, h, s, v, v_rel, s_rel)
    right = _make_segment(best_i, end, h, s, v, v_rel, s_rel)
    if classify_band(left, body, cfg)[0] == classify_band(right, body, cfg)[0]:
        return [(start, end)]
    return (
        _split_run(start, best_i, h, s, v, v_rel, s_rel, body, cfg, min_band, depth + 1)
        + _split_run(best_i, end, h, s, v, v_rel, s_rel, body, cfg, min_band, depth + 1)
    )


def _hysteresis_mask(d: np.ndarray, hi: float, lo: float) -> np.ndarray:
    """
    Columns above ``hi`` seed a band, which then grows outwards while D stays above ``lo``.

    Without this a weakly contrasting band comes out as narrow as the threshold happens to
    allow, and the width-based structure score punishes it for an artefact of the threshold.
    """
    mask = d > hi
    n = len(d)
    for start, end in _runs(mask):
        i = start
        while i > 0 and d[i - 1] > lo:
            i -= 1
        j = end
        while j < n and d[j] > lo:
            j += 1
        mask[i:j] = True
    return mask


def _structure_score(segs: list[BandSegment], cfg: BandReaderConfig) -> Optional[float]:
    """
    How much a segmentation looks like a resistor: 4-6 bands of similar width, evenly spaced
    except for the one wider gap before the tolerance band. None when the count is impossible.
    """
    k = len(segs)
    if k < cfg.min_bands or k > cfg.max_bands:
        return None
    widths = [sg.width for sg in segs]
    score = -0.3 * (max(widths) / max(1, min(widths)) - 1.0)
    gaps = [segs[i + 1].start - segs[i].end for i in range(k - 1)]
    if len(gaps) >= 3:
        inner = sorted(gaps)[:-1]  # the largest gap is the tolerance spacing
        mean_inner = float(np.mean(inner))
        if mean_inner > 0:
            score -= 1.0 * float(np.std(inner) / mean_inner)
            # a tolerance gap several pitches wide usually means a band was missed inside it
            score -= cfg.tolerance_gap_penalty * max(0.0, max(gaps) / mean_inner - cfg.tolerance_gap_max_ratio)
    score -= {3: 0.6, 6: 0.1}.get(k, 0.0)
    return score


def segment_bands(h, s, v, body: BodyEstimate, v_env, cfg: BandReaderConfig, direction_known: bool = True):
    """
    Split the columns into band segments.

    Several thresholds on the bandness signal generate candidate segmentations (a robust
    noise floor measured on the body columns, Otsu and fractions of it, high percentiles).
    Each distinct candidate is ranked by how much it looks like a resistor - geometry
    (_structure_score), whether its colours decode into a plausible EIA value (_decode) and
    how confidently those colours were classified. Geometry alone prefers four evenly spaced
    bands over five, so the decode and classification evidence is what lets a correct
    five-band split win. Returns (segments, bandness, v_rel, chosen) where chosen is
    (label, threshold) or None when nothing plausible was found.
    """
    d, v_rel, s_rel = _bandness(h, s, v, body, v_env, cfg)
    n = len(d)
    min_band = max(2, int(round(cfg.min_band_frac * n)))
    max_gap = int(round(cfg.close_gap_frac * n))

    otsu = _otsu_threshold(d)
    median = float(np.median(d))
    mad = float(np.median(np.abs(d - median))) * 1.4826
    candidates = [("mad", median + cfg.mad_k * mad), ("otsu", otsu)]
    # noise floor of the body itself: the global MAD is inflated by the bands, which hides
    # weak bands (gold on a tan body)
    body_d = d[d <= otsu]
    b_med = b_mad = 0.0
    if len(body_d) >= 10:
        b_med = float(np.median(body_d))
        b_mad = float(np.median(np.abs(body_d - b_med))) * 1.4826
        candidates += [(f"body+{k:g}mad", b_med + k * b_mad) for k in cfg.body_noise_k]
    candidates += [(f"otsu*{f}", otsu * f) for f in cfg.threshold_otsu_fractions]
    candidates += [(f"p{p}", float(np.percentile(d, p))) for p in cfg.threshold_percentiles]
    top = max(float(d.max()), 1e-6)

    # Signal level the body itself produces; bandness above it is "something there".
    noise = otsu
    if len(body_d) >= 10:
        noise = b_med + cfg.unexplained_noise_k * b_mad
    excess = np.clip(d - noise, 0.0, None)
    total_excess = float(excess.sum())

    best = None
    seen = set()
    for label, thr in candidates:
        if thr <= 0:
            continue
        mask = _clean_mask(_hysteresis_mask(d, thr, thr * cfg.hysteresis_ratio), min_band, max_gap)
        runs = []
        for st, en in _runs(mask):
            runs += _split_run(st, en, h, s, v, v_rel, s_rel, body, cfg, min_band)
        segs = [_make_segment(st, en, h, s, v, v_rel, s_rel) for st, en in runs]
        segs = [sg for sg in segs if not _body_like(sg, body, cfg)]
        key = tuple((sg.start, sg.end) for sg in segs)
        if key in seen:
            continue
        seen.add(key)
        score = _structure_score(segs, cfg)
        if score is None:
            continue
        # a candidate that leaves a clear plateau unexplained (a weak band it ignored) loses
        if total_excess > 0 and cfg.sel_w_unexplained:
            covered = np.zeros(n, bool)
            for sg in segs:
                covered[sg.start:sg.end] = True
            score -= cfg.sel_w_unexplained * float(excess[~covered].sum()) / total_excess
        # Soft industry prior on the band count, from the MEASURED body colour: blue bodies are
        # almost always 1 % metal film (5 bands), tan ones 5 % carbon film (4 bands).
        if (body_family(body), len(segs)) in (("blue", 5), ("tan", 4)):
            score += cfg.sel_body_count_prior
        decoded = _decode(segs, body, cfg, direction_known)
        if decoded is None:
            score -= cfg.sel_decode_fail_penalty
        else:
            score += cfg.sel_w_decode * decoded["score"] + cfg.sel_w_margin * min(decoded["margin"], 1.0)
        score += 0.05 * thr / top  # tie-break towards the stricter threshold
        if best is None or score > best[0]:
            best = (score, (label, thr), segs)
    if best is None:
        return [], d, v_rel, None
    return best[2], d, v_rel, best[1]


# --------------------------------------------------------------------------------------------
# 4. classification
# --------------------------------------------------------------------------------------------

def segment_features(seg: BandSegment, body: BodyEstimate) -> dict:
    """The colour-model features of one band segment, relative to the body where it matters."""
    return {
        "hue": seg.hue_deg,
        "hue_rel": (seg.hue_deg - body.hue_deg + 180.0) % 360.0 - 180.0,
        "sat": seg.sat,
        "sat_ratio": seg.sat / max(body.sat, 1.0),
        "val_rel": seg.val_rel,
        "sheen": seg.sheen,
    }


def body_family(body: BodyEstimate) -> Optional[str]:
    """Body colour family from the MEASURED body hue (never from labels)."""
    if not body.chromatic:
        return None
    if body.hue_deg < 90.0 or body.hue_deg >= 330.0:
        return "tan"
    if 150.0 <= body.hue_deg < 260.0:
        return "blue"
    return None


def _role_term(name: str, role: Optional[str], cfg: BandReaderConfig, model_mode: bool) -> float:
    """EIA structure: what a band may be depends on where it sits (added to the score)."""
    if role == "tolerance" and name in TOLERANCE_BONUS_COLOURS:
        return -(cfg.nll_tolerance_bonus if model_mode else cfg.tolerance_bonus)
    if role == "multiplier" and name in ("gray", "white"):
        return cfg.nll_multiplier_penalty if model_mode else cfg.multiplier_penalty
    if role == "digit" and name in METALLIC:
        return cfg.nll_digit_metallic_penalty if model_mode else cfg.digit_metallic_penalty
    return 0.0


def _model_scores(seg, body, cfg, role, model) -> list[tuple[float, str]]:
    """
    Negative log-likelihood of the segment under each colour's diagonal Gaussian (robust
    centre and spread fitted on labelled data). The log(sigma) term matters: without it a
    broad class would absorb every outlier. z is capped so one wild feature cannot dominate.
    """
    feats = segment_features(seg, body)
    family = model.get("families", {}).get(body_family(body) or "", {})
    scored = []
    for name, pooled in model["colours"].items():
        params = family.get(name, pooled)
        nll = 0.0
        for f in model["features"]:
            centre, sd = params[f]
            diff = feats[f] - centre
            if f in CIRCULAR_FEATURES:
                diff = (diff + 180.0) % 360.0 - 180.0
            # Black is the darkest band and white the brightest: being even darker than a
            # typical black (or brighter than a typical white) is no evidence against it.
            if f == "val_rel" and ((name == "black" and diff < 0) or (name == "white" and diff > 0)):
                diff = 0.0
            z = min(abs(diff) / sd, cfg.z_cap)
            nll += 0.5 * z * z + math.log(sd)
        scored.append((nll + _role_term(name, role, cfg, True), name))
    return scored


def _bootstrap_scores(seg, body, cfg, role) -> list[tuple[float, str]]:
    """Hand-tuned nearest-prototype distance; used only without a fitted model."""
    g_abs = float(np.clip((seg.sat - (cfg.achromatic_sat - 15)) / 30.0, 0.0, 1.0))
    if body.sat <= 0 or float(_circ_diff_deg(seg.hue_deg, body.hue_deg)) >= cfg.body_tint_hue_deg:
        g_rel = 1.0
    else:
        ratio = seg.sat / body.sat
        g_rel = float(np.clip(
            (ratio - cfg.achromatic_rel_lo) / (cfg.achromatic_rel_hi - cfg.achromatic_rel_lo), 0.0, 1.0
        ))
    chroma_gate = g_abs * g_rel
    scored = []
    for p in BOOTSTRAP_PROTOTYPES:
        d = cfg.w_sat * p.w_sat * ((seg.sat - p.sat) / 255.0) ** 2
        d += cfg.w_val * (seg.val_rel - p.val_rel) ** 2
        if p.hue_deg is not None:
            d += cfg.w_hue * p.w_hue * (float(_circ_diff_deg(seg.hue_deg, p.hue_deg)) / cfg.hue_scale_deg) ** 2
            d += 1.0 - chroma_gate
        elif p.name != "black":
            d += chroma_gate
        if p.metallic and seg.sheen > cfg.sheen_threshold:
            d -= cfg.sheen_bonus
        scored.append((d + _role_term(p.name, role, cfg, False), p.name))
    return scored


def colour_scores(seg: BandSegment, body: BodyEstimate, cfg: BandReaderConfig, role: Optional[str] = None):
    """[(score, colour)] sorted best first; lower is better."""
    model = _COLOUR_MODEL
    scored = _model_scores(seg, body, cfg, role, model) if model else _bootstrap_scores(seg, body, cfg, role)
    scored.sort()
    return scored


def classify_band(seg: BandSegment, body: BodyEstimate, cfg: BandReaderConfig, role: Optional[str] = None):
    """
    Returns (colour, margin): margin is the gap to the runner-up, normalised so that 1.0
    means "fully confident" (cfg.margin_ref_nll for the fitted model, cfg.margin_ref for the
    bootstrap prototypes).
    """
    scored = colour_scores(seg, body, cfg, role)
    ref = cfg.margin_ref_nll if _COLOUR_MODEL else cfg.margin_ref
    return scored[0][1], float(scored[1][0] - scored[0][0]) / ref


def _band_roles(n: int) -> list[Optional[str]]:
    """EIA band roles in reading order for an n-band resistor."""
    if n == 3:
        return ["digit", "digit", "multiplier"]
    if n == 4:
        return ["digit", "digit", "multiplier", "tolerance"]
    if n == 5:
        return ["digit", "digit", "digit", "multiplier", "tolerance"]
    if n == 6:
        return ["digit", "digit", "digit", "multiplier", "tolerance", "tempco"]
    return [None] * n


def _classify_all(segments, body, cfg, roles_axis):
    return [classify_band(sg, body, cfg, role=role) for sg, role in zip(segments, roles_axis)]


# --------------------------------------------------------------------------------------------
# 5. decoding
# --------------------------------------------------------------------------------------------

def _decode(segments: list[BandSegment], body: BodyEstimate, cfg: BandReaderConfig, direction_known: bool):
    """
    Try both reading directions (the tolerance bonus moves with the hypothesis) and keep the
    best-scoring one. The model's direction only earns a bonus; it never wins on its own.
    """
    n = len(segments)
    gaps = [segments[i + 1].start - segments[i].end for i in range(n - 1)]
    big_gap = int(np.argmax(gaps)) if gaps else None

    best = None
    for direction in ("forward", "reversed"):
        roles = _band_roles(n)
        labels = _classify_all(segments, body, cfg, roles if direction == "forward" else roles[::-1])
        names_axis = [name for name, _ in labels]
        names = names_axis if direction == "forward" else names_axis[::-1]
        rv = decode_bands(list(names))
        if rv is None:
            continue
        score = 0.0
        if names[-1] in TOLERANCE_COLOURS:
            score += 1.0
        if names[0] not in METALLIC:
            score += 0.5
        if big_gap is not None:
            # the widest gap sits next to the tolerance band
            adjacent = (big_gap == n - 2) if direction == "forward" else (big_gap == 0)
            if adjacent:
                score += 0.5
        series = "E24" if len(names) == 4 else "E96"
        standard = is_standard_value(rv.value_ohms, series) or is_standard_value(rv.value_ohms, "E24")
        if standard:
            score += 0.7
        in_range = cfg.value_min_ohms <= rv.value_ohms <= cfg.value_max_ohms
        score += 0.5 if in_range else -1.0
        if direction == "forward" and direction_known:
            score += 0.3
        cand = {
            "score": score,
            "direction": direction,
            "rv": rv,
            "standard": standard,
            "in_range": in_range,
            "labels": labels,
            "margin": float(np.mean([m for _, m in labels])),
            "min_margin": float(min(m for _, m in labels)),
        }
        if best is None or cand["score"] > best["score"]:
            best = cand
    return best


def _confidence(best: dict, segments, body: BodyEstimate, direction_known: bool, cfg: BandReaderConfig) -> float:
    """
    0-1 reliability of a reading. The base is the WEAKEST band's classification margin - one
    doubtful band is enough to get the value wrong, and on the dev split it separates correct
    from wrong readings far better than the mean margin (AUC 0.75 vs 0.72; the previous
    additive mix scored 0.53). The other signals scale it down.
    """
    conf = float(np.clip(best["min_margin"], 0.0, 1.0))
    if not best["standard"]:
        conf *= cfg.conf_nonstandard_factor
    if not best["in_range"]:
        conf *= cfg.conf_out_of_range_factor
    if body.prior_agrees is False:
        conf *= cfg.conf_prior_disagree_factor
    if direction_known and best["direction"] == "reversed":
        conf *= cfg.conf_reversed_factor
    return conf


# --------------------------------------------------------------------------------------------
# debug output
# --------------------------------------------------------------------------------------------

def _debug_dir(cfg: BandReaderConfig) -> str:
    path = Path(cfg.debug_dir)
    if not path.is_absolute():
        path = _PROJECT_ROOT / path
    os.makedirs(path, exist_ok=True)
    return str(path)


def _write_debug(name, strip, h, s, v, v_env, d, chosen, segments, body, result, cfg) -> str:
    # Written to a file on purpose: plt.show() or cv2.imshow would block the API server.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name) or "strip"
    path = os.path.join(_debug_dir(cfg), f"{safe}_bands.png")
    x = np.arange(len(h))
    fig, axes = plt.subplots(
        5, 1, figsize=(10, 9), sharex=True, gridspec_kw={"height_ratios": [1.3, 1, 1, 1, 1.3]}
    )
    axes[0].imshow(strip, aspect="auto")
    axes[0].set_title(
        f"{name}: {result.bands} -> {result.value_str}  "
        f"(conf {result.confidence:.2f}, {result.direction}) {result.reason}"
    )
    axes[0].set_yticks([])
    axes[1].plot(x, h, lw=1)
    axes[1].axhline(body.hue_deg, color="k", ls="--", lw=0.8)
    axes[1].set_ylabel("H [deg]")
    axes[2].plot(x, s, lw=1)
    axes[2].axhline(body.sat, color="k", ls="--", lw=0.8)
    axes[2].set_ylabel("S")
    axes[3].plot(x, v, lw=1, label="V")
    axes[3].plot(x, v_env, lw=1, label="envelope")
    axes[3].legend(loc="upper right", fontsize=8)
    axes[3].set_ylabel("V")
    axes[4].plot(x, d, lw=1)
    if chosen is not None:
        axes[4].axhline(chosen[1], color="r", ls="--", lw=0.8, label=f"thr {chosen[0]}")
        axes[4].legend(loc="upper right", fontsize=8)
    for sg in segments:
        for ax in axes[1:]:
            ax.axvspan(sg.start, sg.end, color="orange", alpha=0.2)
        axes[4].text((sg.start + sg.end) / 2, float(d.max()) * 0.9, sg.name, ha="center", fontsize=8)
    axes[4].set_ylabel("bandness")
    axes[4].set_xlabel("column along axis (axis_start -> axis_end)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------------------------
# entry points
# --------------------------------------------------------------------------------------------

def read_strip(
    strip_rgb: np.ndarray,
    cfg: Optional[BandReaderConfig] = None,
    prior_hsv=None,
    name: str = "strip",
    direction_known: bool = True,
    debug: Optional[bool] = None,
) -> BandReadResult:
    """
    Read the bands of an already straightened strip (rows across the body, columns along it).

    ``direction_known`` says whether column 0 is the end the bands are read from.
    """
    return read_columns(
        column_medians(strip_rgb), cfg=cfg, prior_hsv=prior_hsv, name=name,
        direction_known=direction_known, debug=debug, strip_rgb=strip_rgb,
    )


def read_columns(
    med_rgb: np.ndarray,
    cfg: Optional[BandReaderConfig] = None,
    prior_hsv=None,
    name: str = "strip",
    direction_known: bool = True,
    debug: Optional[bool] = None,
    strip_rgb: Optional[np.ndarray] = None,
) -> BandReadResult:
    """
    Read the bands from per-column median colours, (L, 3) RGB along the axis.

    Everything after sampling depends only on these medians, so test harnesses can cache
    them and re-run the rest in milliseconds. ``strip_rgb`` is used only for the debug plot.
    """
    cfg = cfg or BAND_READER_CONFIG
    debug = SEGMENTATION_CONFIG.debug if debug is None else debug

    total = len(med_rgb)
    margin = int(round(cfg.end_margin_frac * total))
    if total - 2 * margin < cfg.min_columns:
        return BandReadResult(reason=f"strip too short ({total} px)")
    med = med_rgb[margin:total - margin] if margin else med_rgb
    strip = None
    if strip_rgb is not None:
        strip = strip_rgb[:, margin:total - margin] if margin else strip_rgb

    h, s, v = columns_to_hsv(med, cfg)
    body, v_env = estimate_body(h, s, v, cfg, prior_hsv)
    segments, d, v_rel, chosen = segment_bands(h, s, v, body, v_env, cfg, direction_known)

    result = BandReadResult(segments=segments, body=body)
    if chosen is None or not segments:
        result.reason = f"no plausible band count (found {len(segments)})"
    else:
        best = _decode(segments, body, cfg, direction_known)
        if best is None:
            # keep the forward labels so the debug plot still shows what was seen
            for sg, (nm, mg) in zip(segments, _classify_all(segments, body, cfg, _band_roles(len(segments)))):
                sg.name, sg.margin = nm, mg
            result.bands = [sg.name for sg in segments]
            result.reason = "EIA decode failed for both directions"
        else:
            for sg, (nm, mg) in zip(segments, best["labels"]):
                sg.name, sg.margin = nm, mg
            result.bands = list(best["rv"].bands)
            result.value_ohms = best["rv"].value_ohms
            result.value_str = format_resistance(best["rv"].value_ohms)
            result.direction = best["direction"] if direction_known else f"{best['direction']} (guessed)"
            result.confidence = _confidence(best, segments, body, direction_known, cfg)

    if debug:
        if strip is None:  # no image at hand - show the column colours as a 1-row picture
            strip = np.clip(np.round(med), 0, 255).astype(np.uint8)[None].repeat(20, axis=0)
        try:
            result.debug_path = _write_debug(name, strip, h, s, v, v_env, d, chosen, segments, body, result, cfg)
        except Exception as exc:  # debugging must never break the request
            print(f"[band_reader] debug plot failed: {exc}")
    return result


def read_bands(
    image_rgb: np.ndarray,
    axis_start,
    axis_end,
    box,
    cfg: Optional[BandReaderConfig] = None,
    prior_hsv=None,
    name: str = "resistor",
    debug: Optional[bool] = None,
    direction_known: bool = True,
) -> BandReadResult:
    """
    Read the bands of a resistor whose body axis (axis_start = where reading begins,
    axis_end = the other end) and bounding box are given in pixels of ``image_rgb``.

    ``direction_known=False`` when the axis comes without a reading direction (test fixtures).
    """
    cfg = cfg or BAND_READER_CONFIG
    half = ribbon_half_width(axis_start, axis_end, box, cfg)
    try:
        strip = sample_axis_strip(image_rgb, axis_start, axis_end, half)
    except ValueError as exc:
        return BandReadResult(reason=str(exc))
    return read_strip(strip, cfg=cfg, prior_hsv=prior_hsv, name=name, direction_known=direction_known, debug=debug)
