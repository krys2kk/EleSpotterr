"""
Decoding of THT resistor colour bands (EIA colour code) and plausibility helpers.

Colour *recognition* lives in backend/band_reader.py; this module only knows what the colour
names mean:
- 4-band: digit1, digit2, multiplier, tolerance
- 5-band: digit1, digit2, digit3, multiplier, tolerance
- 6-band: digit1, digit2, digit3, multiplier, tolerance, temp_coeff
"""

from dataclasses import dataclass
from typing import Optional
import math

# EIA resistor colour code. Gold and silver are multipliers/tolerances only.
RESISTOR_COLORS = {
    "black":  {"digit": 0,    "multiplier": 1,             "tolerance": None, "temp_coeff": 250},
    "brown":  {"digit": 1,    "multiplier": 10,            "tolerance": 1,    "temp_coeff": 100},
    "red":    {"digit": 2,    "multiplier": 100,           "tolerance": 2,    "temp_coeff": 50},
    "orange": {"digit": 3,    "multiplier": 1_000,         "tolerance": None, "temp_coeff": 15},
    "yellow": {"digit": 4,    "multiplier": 10_000,        "tolerance": None, "temp_coeff": 25},
    "green":  {"digit": 5,    "multiplier": 100_000,       "tolerance": 0.5,  "temp_coeff": 20},
    "blue":   {"digit": 6,    "multiplier": 1_000_000,     "tolerance": 0.25, "temp_coeff": 10},
    "violet": {"digit": 7,    "multiplier": 10_000_000,    "tolerance": 0.1,  "temp_coeff": 5},
    "gray":   {"digit": 8,    "multiplier": 100_000_000,   "tolerance": 0.05, "temp_coeff": 1},
    "white":  {"digit": 9,    "multiplier": 1_000_000_000, "tolerance": None, "temp_coeff": None},
    "gold":   {"digit": None, "multiplier": 0.1,           "tolerance": 5,    "temp_coeff": None},
    "silver": {"digit": None, "multiplier": 0.01,          "tolerance": 10,   "temp_coeff": None},
}

# Preferred-number series. E24 is listed explicitly because the standard deviates from the
# 10^(i/24) formula in a few places; E96 follows 10^(i/96) rounded to three significant digits.
E24 = (
    1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
    3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1,
)
E96 = tuple(round(10 ** (i / 96), 2) for i in range(96))
# relative tolerance when matching a decoded value against the series
_SERIES = {"E24": (E24, 0.03), "E96": (E96, 0.012)}


@dataclass
class ResistorValue:
    """Decoded resistor value."""
    value_ohms: float
    tolerance_percent: Optional[float]
    temp_coeff_ppm: Optional[int]
    bands: list[str]


def decode_bands(band_colors: list[str]) -> Optional[ResistorValue]:
    """
    Decode a list of band colour names into a resistance value.

    Supports 4-, 5- and 6-band resistors. Returns None for an invalid band count or colours.
    The caller is responsible for separating bands from the body - this function trusts the
    list it is given.
    """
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
    return ResistorValue(value_ohms, tolerance, temp_coeff, list(band_colors))


def format_resistance(ohms: float) -> str:
    """Format resistance value for display (e.g. 4700 -> 4.7k, 1000000 -> 1M)."""
    if ohms >= 1_000_000:
        return f"{ohms / 1_000_000:g}M"
    if ohms >= 1_000:
        return f"{ohms / 1_000:g}k"
    return f"{ohms:g}"


def is_standard_value(ohms: float, series: str = "E24") -> bool:
    """
    True when the value is (within tolerance) a preferred number of the given series.

    Used as a plausibility signal only - exotic values exist, so a miss lowers confidence but
    never rejects a reading.
    """
    if ohms is None or ohms <= 0:
        return False
    values, tol = _SERIES[series]
    mantissa = ohms / 10 ** math.floor(math.log10(ohms))
    for candidate in values + (10.0,):  # 9.76 -> 10.0 wraps into the next decade
        if abs(mantissa - candidate) / candidate <= tol:
            return True
    return False
