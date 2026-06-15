"""
Manual detection of color stripes on THT (through-hole) resistors.

Decodes resistor color bands according to EIA color code:
- 4-band: digit1, digit2, multiplier, tolerance
- 5-band: digit1, digit2, digit3, multiplier, tolerance
- 6-band: digit1, digit2, digit3, multiplier, tolerance, temp_coeff
"""

from dataclasses import dataclass
from typing import Optional
import math
import colorsys
from collections import Counter

from PIL import Image
#zmiana
# EIA resistor color code: (digit, multiplier, tolerance%)
# Gold and silver are multipliers only in 4/5-band; gold=0.1, silver=0.01
# HUE SHIFT: -3 (odsuwamy od H=60 w stronę H=57)
RESISTOR_COLORS = {
   "black": {"digit": 0, "multiplier": 1, "tolerance": None, "temp_coeff": 250, "rgb": (0, 0, 0), "hsv": (0, 0, 0)},
    "brown": {"digit": 1, "multiplier": 10, "tolerance": 1, "temp_coeff": 100, "rgb": (139, 69, 19), "hsv": (5, 220, 139)}, # 12 -> 5
    "red": {"digit": 2, "multiplier": 100, "tolerance": 2, "temp_coeff": 50, "rgb": (180, 30, 30), "hsv": (173, 212, 180)}, # 0 -> 173
    "orange": {"digit": 3, "multiplier": 1_000, "tolerance": None, "temp_coeff": 15, "rgb": (255, 140, 0), "hsv": (9, 255, 255)}, # 16 -> 9
    "yellow": {"digit": 4, "multiplier": 10_000, "tolerance": None, "temp_coeff": 25, "rgb": (255, 220, 0), "hsv": (19, 255, 255)}, # 26 -> 19
    "green": {"digit": 5, "multiplier": 100_000, "tolerance": 0.5, "temp_coeff": 20, "rgb": (0, 128, 0), "hsv": (53, 255, 128)}, # 60 -> 53 (zielony jest bardzo "żółty")
    "blue": {"digit": 6, "multiplier": 1_000_000, "tolerance": 0.25, "temp_coeff": 10, "rgb": (0, 0, 180), "hsv": (113, 255, 180)}, # 120 -> 113
    "violet": {"digit": 7, "multiplier": 10_000_000, "tolerance": 0.1, "temp_coeff": 5, "rgb": (138, 43, 226), "hsv": (128, 206, 226)}, # 135 -> 128
    "gray": {"digit": 8, "multiplier": 100_000_000, "tolerance": 0.05, "temp_coeff": 1, "rgb": (128, 128, 128), "hsv": (0, 0, 128)},
    "white": {"digit": 9, "multiplier": 1_000_000_000, "tolerance": None, "temp_coeff": None, "rgb": (245, 245, 245), "hsv": (0, 0, 245)},
    "gold": {"digit": None, "multiplier": 0.1, "tolerance": 5, "temp_coeff": None, "rgb": (218, 165, 32), "hsv": (14, 217, 218)}, # 21 -> 14
    "silver": {"digit": None, "multiplier": 0.01, "tolerance": 10, "temp_coeff": None, "rgb": (192, 192, 192), "hsv": (0, 0, 192)},
}

@dataclass
class ResistorValue:
    """Decoded resistor value."""
    value_ohms: float
    tolerance_percent: Optional[float]
    temp_coeff_ppm: Optional[int]
    bands: list[str]


def _color_distance_hsv(hsv1: tuple[int, int, int], hsv2: tuple[int, int, int]) -> float:
    """Euclidean distance in RGB space (simple color matching)."""

    dh = min(abs(hsv2[0]-hsv1[0]), 255-abs(hsv2[0]-hsv1[0]))
    ds = hsv2[1] - hsv1[1]
    return math.sqrt((dh * 10) ** 2 + ds ** 2)/10


def hsv_to_band_color(h: int, s: int, v: int) -> str:
    """
    Map RGB triple to nearest resistor band color.
    Uses Euclidean distance in RGB space.
    """
    best = None
    best_dist = float("inf")
    hsv = [h, s, v]
    for name, data in RESISTOR_COLORS.items():
        d = _color_distance_hsv(hsv, data["hsv"])
        if d < best_dist:
            best_dist = d
            best = name
    return best


def decode_bands(band_colors: list[str]) -> Optional[ResistorValue]:
    """
    Decode a list of band color names into resistance value.

    Supports 4-, 5-, and 6-band resistors.
    Returns None if invalid band count or colors.
    """
    # Heuristic cleanup: remove the most frequent color as the resistor body color
    # (background of the bands), not a functional band color.
    #
    # We only accept this cleanup if it yields a valid band count (4/5/6),
    # otherwise we keep the original list to avoid breaking already-correct cases.
    if band_colors:
        most_common_color, _ = Counter(band_colors).most_common(1)[0]
        cleaned = [c for c in band_colors if c != most_common_color]
        if len(cleaned) in (4, 5, 6):
            band_colors = cleaned

    n = len(band_colors)
    if n not in (4, 5, 6):
        return None

    digits = []
    multiplier = 1.0
    tolerance = None
    temp_coeff = None

    if n == 4:
        # digit1, digit2, multiplier, tolerance
        if band_colors[0] not in RESISTOR_COLORS or RESISTOR_COLORS[band_colors[0]]["digit"] is None:
            return None
        if band_colors[1] not in RESISTOR_COLORS or RESISTOR_COLORS[band_colors[1]]["digit"] is None:
            return None
        digits = [
            RESISTOR_COLORS[band_colors[0]]["digit"],
            RESISTOR_COLORS[band_colors[1]]["digit"],
        ]
        mult_data = RESISTOR_COLORS.get(band_colors[2])
        tol_data = RESISTOR_COLORS.get(band_colors[3])
        if not mult_data:
            return None
        multiplier = mult_data["multiplier"]
        tolerance = tol_data["tolerance"] if tol_data else None
    elif n == 5:
        # digit1, digit2, digit3, multiplier, tolerance
        for i in range(3):
            d = RESISTOR_COLORS.get(band_colors[i])
            if not d or d["digit"] is None:
                return None
            digits.append(d["digit"])
        mult_data = RESISTOR_COLORS.get(band_colors[3])
        tol_data = RESISTOR_COLORS.get(band_colors[4])
        if not mult_data:
            return None
        multiplier = mult_data["multiplier"]
        tolerance = tol_data["tolerance"] if tol_data else None
    else:  # n == 6
        # digit1, digit2, digit3, multiplier, tolerance, temp_coeff
        for i in range(3):
            d = RESISTOR_COLORS.get(band_colors[i])
            if not d or d["digit"] is None:
                return None
            digits.append(d["digit"])
        mult_data = RESISTOR_COLORS.get(band_colors[3])
        tol_data = RESISTOR_COLORS.get(band_colors[4])
        tc_data = RESISTOR_COLORS.get(band_colors[5])
        if not mult_data:
            return None
        multiplier = mult_data["multiplier"]
        tolerance = tol_data["tolerance"] if tol_data else None
        temp_coeff = tc_data["temp_coeff"] if tc_data and tc_data.get("temp_coeff") else None

    base = sum(d * (10 ** (len(digits) - 1 - i)) for i, d in enumerate(digits))
    value_ohms = base * multiplier
    return ResistorValue(value_ohms, tolerance, temp_coeff, band_colors)


def format_resistance(ohms: float) -> str:
    """Format resistance value for display (e.g. 4700 -> 4.7k, 1000000 -> 1M)."""
    if ohms >= 1_000_000:
        return f"{ohms / 1_000_000:g}M"
    if ohms >= 1_000:
        return f"{ohms / 1_000:g}k"
    return f"{ohms:g}"


def detect_bands_from_pixels(pixels: list[tuple[int, int, int]]) -> list[str]:
    """
    Extract resistor band colors from a sequence of RGB pixels sampled along the resistor body.

    Expects pixels in order from one end of the resistor to the other.
    Groups consecutive similar colors and returns the list of band names.
    """
    if not pixels:
        print("[detect_bands_from_pixels] Empty pixel list.")
        return []

    min_band_width = max(2, len(pixels) // 10)  # minimum pixels per band
    print(f"[detect_bands_from_pixels] pixels={len(pixels)}, min_band_width={min_band_width}")
    bands_hsv: list[tuple[int, int, int]] = []
    current = list(pixels[0])
    count = 1
#########################################
    for i in range(1, len(pixels)):
        hue, s, v = pixels[i]
        avg_h = (current[0] * count + hue) / (count + 1)
        avg_s = (current[1] * count + s) / (count + 1)
        avg_v = (current[2] * count + v) / (count + 1)
        dist = _color_distance_hsv((avg_h, avg_s, avg_v), (hue, s, v))

        if dist < 100 and count < min_band_width * 2:
            current[0] = int((current[0] * count + hue) / (count + 1))
            current[1] = int((current[1] * count + s) / (count + 1))
            current[2] = int((current[2] * count + v) / (count + 1))
            count += 1
        else:
            if count >= max(1, min_band_width // 2):
                bands_hsv.append(tuple(current))
            current = [hue, s, v]
            count = 1

    if count >= max(1, min_band_width // 2):
        bands_hsv.append(tuple(current))

    band_colors = [hsv_to_band_color(h, s, v) for h, s, v in bands_hsv]
    print(f"[detect_bands_from_pixels] bands_hsv={bands_hsv}, band_colors={band_colors}")
    return band_colors


def _apply_vertical_blur(image) -> list[tuple[int, int, int]]:
    """
    Average each column of the image vertically to get one pixel per column.
    Reduces noise for band detection. Returns list of RGB tuples (one per x).
    """
    try:
        import numpy as np
    except ImportError:
        # Fallback: pure PIL
        from PIL import Image
        if hasattr(image, "load"):
            pix = image.load()
            w, height = image.size
        else:
            return []
        pixels = []
        for x in range(w):
            h, s, v = 0, 0, 0
            for y in range(h):
                px = pix[x, y]
                if isinstance(px, int):
                    h += px
                    s += px
                    v += px
                else:
                    h += px[0]
                    s += px[1]
                    v += px[2]
            pixels.append((h // height, s // height, v // height))
        return pixels

    arr = np.array(image)
    if arr.ndim == 2:
        col_avg = np.mean(arr, axis=0).astype(np.uint8)
        return [(int(c), int(c), int(c)) for c in col_avg]
    # RGB: shape (h, w, 3) -> mean axis=0 -> (w, 3)
    col_avg = np.mean(arr, axis=0).astype(np.float64)
    return [tuple(float(col_avg[x, c]) for c in range(3)) for x in range(col_avg.shape[0])]

"""
def detect_resistor_from_image_region(
    image,
    is_reversed: bool = False,
    num_samples: int = 200,
) -> Optional[ResistorValue]:

    Process a cropped, oriented resistor image: apply vertical blur, detect bands, decode.

    Expects image to be already cropped to the resistor and rotated so bands run left-to-right.

    Args:
        image: PIL Image (RGB) or numpy array
        is_reversed: If True, reverse band order before decoding (reading from right end)
        num_samples: Number of horizontal samples (downsampled from blur output)

    Returns:
        ResistorValue if bands decode successfully, else None.

    try:
        from PIL import Image
        import numpy as np
    except ImportError:
        return None

    # Convert PIL to numpy if needed for vertical blur
    if hasattr(image, "size"):
        w, h = image.size
        if image.mode != "RGB":
            image = image.convert("RGB")
        arr = np.array(image)
    elif hasattr(image, "shape"):
        arr = np.asarray(image)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        h, w = arr.shape[:2]
    else:
        return None

    # Vertical blur: average each column
    col_avg = np.mean(arr, axis=0).astype(np.uint8)
    pixels = [tuple(map(int, col_avg[x])) for x in range(col_avg.shape[0])]

    # Downsample if needed
    if len(pixels) > num_samples:
        step = len(pixels) / num_samples
        pixels = [pixels[int(i * step)] for i in range(num_samples)]
    elif len(pixels) < 4:
        return None

    bands = detect_bands_from_pixels(pixels)
    if not bands:
        return None
    if is_reversed:
        bands = bands[::-1]
    return decode_bands(bands)
"""

