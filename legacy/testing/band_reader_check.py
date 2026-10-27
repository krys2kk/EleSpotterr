"""
Regression harness for backend/band_reader.py.

    python testing/band_reader_check.py              # labelled photos from testing/samples.json
    python testing/band_reader_check.py --synthetic  # deterministic synthetic resistors
    python testing/band_reader_check.py --all

Every run writes a debug PNG per sample (strip + H/S/V signals + detected bands) to
testing/out/. Exit code 1 when an asserted case fails, so it can run in CI later.

Synthetic cases assert segmentation (band count and positions) only; their colours are
invented RGB, so colour accuracy is measured on archive/ (testing/evaluate_bands.py).

samples.json entries: {image, axis_start, axis_end, box, expected_bands, expected_value}.
Paths are relative to the project root; axis_start is the end the bands are read from.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.band_reader import read_bands  # noqa: E402
from backend.utils import load_image_from_bytes  # noqa: E402

# RGB colours used to paint synthetic resistors (not the classifier's prototypes).
SYNTH_RGB = {
    "black": (20, 20, 20),
    "brown": (120, 60, 20),
    "red": (200, 30, 30),
    "orange": (240, 120, 20),
    "yellow": (240, 220, 40),
    "green": (20, 120, 40),
    "blue": (30, 50, 200),
    "violet": (140, 50, 200),
    "gray": (128, 128, 128),
    "white": (245, 245, 245),
    "gold": (200, 150, 50),
    "silver": (190, 190, 195),
}
SYNTH_BODY = {"beige": (205, 175, 120), "blue": (40, 90, 180)}
SYNTH_POSITION_TOL = 0.03  # band centre vs painted position, as a fraction of the axis length

SYNTH_CASES = [
    {
        "name": "synth_beige_15k",
        "body": "beige",
        "bands": ["brown", "green", "black", "red", "brown"],
        "positions": (0.12, 0.24, 0.36, 0.48, 0.74),
        "expected_value": "15k",
        "assert": True,
    },
    {
        "name": "synth_blue_1R5",
        "body": "blue",
        "bands": ["brown", "green", "black", "silver", "brown"],
        "positions": (0.12, 0.24, 0.36, 0.48, 0.74),
        "expected_value": "1.5",
        "assert": True,
    },
    {
        # gold on a beige body shares its hue with the body - reported, not asserted
        "name": "synth_beige_220_gold",
        "body": "beige",
        "bands": ["red", "red", "brown", "gold"],
        "positions": (0.15, 0.30, 0.45, 0.74),
        "expected_value": "220",
        "assert": False,
    },
]


def synth_resistor(body_rgb, bands, positions, angle_deg=-25.0, length=300, thickness=110,
                   canvas=(320, 420), band_frac=0.06, seed=0):
    """
    Paint a rotated resistor body with bands at known positions, a lighting gradient along the
    axis and sensor noise. Returns (image_rgb, axis_start, axis_end, box).
    """
    height, width = canvas
    img = np.full((height, width, 3), 90, np.float32)
    cx, cy = width / 2.0, height / 2.0
    u = np.array([math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))])
    n = np.array([-u[1], u[0]])
    origin = np.array([cx, cy]) - (length / 2.0) * u

    def poly(t0, t1, half_t):
        a = origin + t0 * length * u
        b = origin + t1 * length * u
        return np.array([a + half_t * n, b + half_t * n, b - half_t * n, a - half_t * n], np.int32)

    cv2.fillPoly(img, [poly(0.0, 1.0, thickness / 2.0)], tuple(float(c) for c in body_rgb))
    for t, name in zip(positions, bands):
        cv2.fillPoly(
            img, [poly(t - band_frac / 2, t + band_frac / 2, thickness / 2.0)],
            tuple(float(c) for c in SYNTH_RGB[name]),
        )
    yy, xx = np.mgrid[0:height, 0:width]
    t = ((xx - cx) * u[0] + (yy - cy) * u[1]) / length + 0.5
    img *= (0.75 + 0.4 * np.clip(t, 0, 1))[..., None]
    img += np.random.default_rng(seed).normal(0, 4, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)

    start = tuple(float(c) for c in origin)
    end = tuple(float(c) for c in origin + length * u)
    body = poly(0.0, 1.0, thickness / 2.0)
    box = (int(body[:, 0].min()), int(body[:, 1].min()), int(body[:, 0].max()), int(body[:, 1].max()))
    return img, start, end, box


def report(name, expected_bands, expected_value, result, asserted):
    ok = result.bands == list(expected_bands) and result.value_str == expected_value
    status = "PASS" if ok else ("FAIL" if asserted else "MISS (not asserted)")
    print(f"[{status}] {name}")
    print(f"    expected: {list(expected_bands)} -> {expected_value}")
    print(f"    got     : {result.bands} -> {result.value_str}  conf={result.confidence:.2f} "
          f"dir={result.direction}  {result.reason}")
    if result.body is not None:
        b = result.body
        print(f"    body    : H={b.hue_deg:.0f} deg S={b.sat:.0f} V={b.val:.0f} chromatic={b.chromatic}")
    for sg in result.segments:
        print(f"      seg [{sg.start:4d},{sg.end:4d}) {sg.name:7s} H={sg.hue_deg:5.0f} S={sg.sat:5.0f} "
              f"Vrel={sg.val_rel:4.2f} Srel={sg.sat_rel:+5.0f} sheen={sg.sheen:.3f} margin={sg.margin:.3f}")
    if result.debug_path:
        print(f"    debug   : {result.debug_path}")
    return ok


def run_synthetic():
    """
    Synthetic resistors are a SEGMENTATION regression test: band count and band positions are
    asserted. Their colours are invented RGB values, not real paint, so since the colour model
    is fitted on real photos (backend/band_colour_model.json) the colour result is only
    reported - colour accuracy is measured on archive/ with testing/evaluate_bands.py.
    """
    from backend.config import BAND_READER_CONFIG as cfg

    failures = 0
    for case in SYNTH_CASES:
        img, start, end, box = synth_resistor(SYNTH_BODY[case["body"]], case["bands"], case["positions"])
        result = read_bands(img, start, end, box, name=case["name"], debug=True)
        total = int(round(math.hypot(end[0] - start[0], end[1] - start[1])))
        margin = int(round(cfg.end_margin_frac * total))
        centres = sorted(((sg.start + sg.end) / 2 + margin) / total for sg in result.segments)
        expected = sorted(case["positions"])
        geometry_ok = len(centres) == len(expected) and all(
            abs(c - e) <= SYNTH_POSITION_TOL for c, e in zip(centres, expected)
        )
        status = "PASS" if geometry_ok else "FAIL"
        print(f"[{status}] {case['name']} segmentation: {len(centres)} bands at "
              f"{[round(c, 3) for c in centres]} (expected {list(expected)})")
        report(case["name"] + " colours (informational)", case["bands"], case["expected_value"], result, False)
        if not geometry_ok:
            failures += 1
    return failures


def run_samples():
    path = ROOT / "testing" / "samples.json"
    samples = json.loads(path.read_text(encoding="utf-8"))
    failures = 0
    for s in samples:
        image_path = ROOT / s["image"]
        image = load_image_from_bytes(image_path.read_bytes())
        result = read_bands(
            np.asarray(image), tuple(s["axis_start"]), tuple(s["axis_end"]), tuple(s["box"]),
            name=Path(s["image"]).stem, debug=True,
        )
        if not report(s["image"], s["expected_bands"], s["expected_value"], result, True):
            failures += 1
    return failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true", help="run the synthetic cases")
    parser.add_argument("--all", action="store_true", help="synthetic cases + samples.json")
    args = parser.parse_args()

    failures = 0
    if args.synthetic or args.all:
        failures += run_synthetic()
    if not args.synthetic or args.all:
        failures += run_samples()
    print(f"\n{failures} asserted failure(s)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
