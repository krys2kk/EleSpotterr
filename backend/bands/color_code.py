"""
Band colours -> resistance (IEC 60062).

NN merges gray/silver; resolved by band role: digit -> gray, multiplier/tolerance -> silver, tempco -> invalid.
Direction: valid > plausible > E24/E96 > tolerance band at the end w/ the larger gap > VLM direction
(gap rule 91.4 % vs VLM 71.3 % on train). Per HiRes (AlHamidi et al., 2026, https://arxiv.org/abs/2606.30179).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

GRAY_SILVER = "gray/silver"
# NN classes; index 0 = blank, so colour i is NN index i + 1
CLASSES = ("black", "brown", "red", "orange", "yellow", "green", "blue", "violet", GRAY_SILVER, "white", "gold")

DIGIT = {"black": 0, "brown": 1, "red": 2, "orange": 3, "yellow": 4,
         "green": 5, "blue": 6, "violet": 7, "gray": 8, "white": 9}
MULTIPLIER = {"black": 1, "brown": 10, "red": 100, "orange": 1e3, "yellow": 1e4, "green": 1e5,
              "blue": 1e6, "violet": 1e7, "gray": 1e8, "white": 1e9, "gold": 0.1, "silver": 0.01}
TOLERANCE = {"brown": 1, "red": 2, "green": 0.5, "blue": 0.25, "violet": 0.1,
             "gray": 0.05, "gold": 5, "silver": 10}
TEMPCO = {"black": 250, "brown": 100, "red": 50, "orange": 15, "yellow": 25,
          "green": 20, "blue": 10, "violet": 5}

ROLES = {
    3: ("digit", "digit", "multiplier"),
    4: ("digit", "digit", "multiplier", "tolerance"),
    5: ("digit", "digit", "digit", "multiplier", "tolerance"),
    6: ("digit", "digit", "digit", "multiplier", "tolerance", "tempco"),
}
_TABLE = {"digit": DIGIT, "multiplier": MULTIPLIER, "tolerance": TOLERANCE, "tempco": TEMPCO}
_MERGED_BY_ROLE = {"digit": "gray", "multiplier": "silver", "tolerance": "silver", "tempco": None}

PLAUSIBLE_OHMS = (0.1, 1e8)

# IEC 60063 values as 3-digit mantissas (100..999); a value is standard only if it matches one exactly
E24 = (100, 110, 120, 130, 150, 160, 180, 200, 220, 240, 270, 300,
       330, 360, 390, 430, 470, 510, 560, 620, 680, 750, 820, 910)
E96 = (100, 102, 105, 107, 110, 113, 115, 118, 121, 124, 127, 130, 133, 137, 140, 143,
       147, 150, 154, 158, 162, 165, 169, 174, 178, 182, 187, 191, 196, 200, 205, 210,
       215, 221, 226, 232, 237, 243, 249, 255, 261, 267, 274, 280, 287, 294, 301, 309,
       316, 324, 332, 340, 348, 357, 365, 374, 383, 392, 402, 412, 422, 432, 442, 453,
       464, 475, 487, 499, 511, 523, 536, 549, 562, 576, 590, 604, 619, 634, 649, 665,
       681, 698, 715, 732, 750, 768, 787, 806, 825, 845, 866, 887, 909, 931, 953, 976)


@dataclass
class Reading:
    bands: list[str]            # reading order, gray/silver resolved
    ohms: float
    tolerance: Optional[float]  # %
    tempco: Optional[int]       # ppm/K
    reversed: bool              # read against profile order

    @property
    def value_str(self) -> str:
        return format_resistance(self.ohms)

    @property
    def plausible(self) -> bool:
        return PLAUSIBLE_OHMS[0] <= self.ohms <= PLAUSIBLE_OHMS[1]

    @property
    def standard(self) -> bool:
        return is_standard_value(self.ohms, "E24") or is_standard_value(self.ohms, "E96")


def resolve_roles(colours: list[str]) -> Optional[list[str]]:
    """Merged class -> gray/silver; None if a colour can't play its role."""
    roles = ROLES.get(len(colours))
    if roles is None:
        return None
    resolved = []
    for colour, role in zip(colours, roles):
        if colour == GRAY_SILVER:
            colour = _MERGED_BY_ROLE[role]
        if colour is None or colour not in _TABLE[role]:
            return None
        resolved.append(colour)
    return resolved


def decode(colours: list[str], reversed_: bool = False) -> Optional[Reading]:
    """Colours in reading order -> Reading; None if not a valid 3-6 band code."""
    bands = resolve_roles(colours)
    if bands is None:
        return None
    n = len(bands)
    n_digits = 3 if n >= 5 else 2
    base = 0
    for colour in bands[:n_digits]:
        base = base * 10 + DIGIT[colour]
    ohms = base * MULTIPLIER[bands[n_digits]]
    tolerance = TOLERANCE[bands[n_digits + 1]] if n >= 4 else 20.0  # 3-band: +-20 %
    tempco = TEMPCO[bands[5]] if n == 6 else None
    return Reading(bands, ohms, tolerance, tempco, reversed_)


def tolerance_at_end(centres: Optional[list[float]]) -> Optional[bool]:
    """True/False: last/first band has the larger gap; None if equal/unknown."""
    if centres is None or len(centres) not in (4, 5):
        return None
    gap_first, gap_last = centres[1] - centres[0], centres[-1] - centres[-2]
    return None if gap_first == gap_last else gap_last > gap_first


def choose_direction(colours: list[str], vlm_direction_is_forward: bool = True,
                     centres: Optional[list[float]] = None) -> Optional[Reading]:
    """Reading direction for colours in profile order; `centres` (band positions) for the gap rule."""
    candidates = [r for r in (decode(colours, False), decode(colours[::-1], True)) if r is not None]
    if not candidates:
        return None
    gap = tolerance_at_end(centres)

    def preference(r: Reading):
        agrees_with_gap = gap is not None and r.reversed != gap
        return r.plausible, r.standard, agrees_with_gap, r.reversed != vlm_direction_is_forward

    return max(candidates, key=preference)


def format_resistance(ohms: float) -> str:
    """1500 -> "1.5k", 1e6 -> "1M", 0.47 -> "0.47"."""
    if ohms >= 1e6:
        return f"{ohms / 1e6:g}M"
    if ohms >= 1e3:
        return f"{ohms / 1e3:g}k"
    return f"{ohms:g}"


def mantissa3(ohms: float) -> int:
    """Significant digits as 100..999 (1.5k -> 150); exact for colour codes (<= 3 significant digits)."""
    m = round(ohms / 10 ** math.floor(math.log10(ohms)) * 100)
    return m // 10 if m >= 1000 else m * 10 if m < 100 else m


def is_standard_value(ohms: float, series: str = "E24") -> bool:
    """Exact match with a value of the series (no tolerance): 1.7k is neither E24 nor E96."""
    if ohms <= 0:
        return False
    return mantissa3(ohms) in {"E24": E24, "E96": E96}[series]
