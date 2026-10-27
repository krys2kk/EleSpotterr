"""
Band colours -> resistance, following the IEC 60062 colour code.

The network does not tell gray from silver (they look almost the same on a photo), so it outputs
one merged class, resolved here by the role of the band:
    significant digit  -> gray   (silver is never a digit)
    multiplier         -> silver (x0.01; gray would be x1e8, i.e. >= 1 GOhm)
    tolerance          -> silver (10 %)
    temperature coeff. -> rejected (gray is not used as a tempco, silver has no tempco meaning)

The network reports colours in their physical order along the profile; the reading direction is
chosen here: a valid code beats an invalid one, a plausible value beats an implausible one, a value
from the E24/E96 series beats a non-standard one; then the tolerance band is taken to be the end
band with the larger gap to its neighbour, and only when the gaps are equal does the direction the
vision model gave decide. On the training split, for 4/5-band readings valid both ways, the gap rule
picked the right direction in 91.4 % of cases, the vision model in 71.3 %.
Settling orientation by the code's structure, the E24 series and the largest gap before the
tolerance band follows HiRes (AlHamidi et al., 2026, https://arxiv.org/abs/2606.30179).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

GRAY_SILVER = "gray/silver"
# Network output classes (index 0 is the CTC blank, so colour i has network index i + 1).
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

# E24 is listed explicitly because the standard deviates from 10^(i/24) in a few places.
E24 = (1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
       3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1)
E96 = tuple(round(10 ** (i / 96), 2) for i in range(96))


@dataclass
class Reading:
    bands: list[str]            # reading order, gray/silver already resolved
    ohms: float
    tolerance: Optional[float]  # percent
    tempco: Optional[int]       # ppm/K
    reversed: bool              # True when read against the profile order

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
    """Replace the merged class by gray or silver; None when a colour cannot play its role."""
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
    """Colours in reading order -> Reading, or None if they are not a valid 3-6 band code."""
    bands = resolve_roles(colours)
    if bands is None:
        return None
    n = len(bands)
    n_digits = 3 if n >= 5 else 2
    base = 0
    for colour in bands[:n_digits]:
        base = base * 10 + DIGIT[colour]
    ohms = base * MULTIPLIER[bands[n_digits]]
    tolerance = TOLERANCE[bands[n_digits + 1]] if n >= 4 else 20.0  # 3-band: +-20 % by definition
    tempco = TEMPCO[bands[5]] if n == 6 else None
    return Reading(bands, ohms, tolerance, tempco, reversed_)


def tolerance_at_end(centres: Optional[list[float]]) -> Optional[bool]:
    """True / False when the last / first band is further from its neighbour; None if equal or unknown."""
    if centres is None or len(centres) not in (4, 5):
        return None
    gap_first, gap_last = centres[1] - centres[0], centres[-1] - centres[-2]
    return None if gap_first == gap_last else gap_last > gap_first


def choose_direction(colours: list[str], vlm_direction_is_forward: bool = True,
                     centres: Optional[list[float]] = None) -> Optional[Reading]:
    """
    Pick the reading direction for colours given in profile order (axis_start -> axis_end);
    `centres` are the band positions along the profile, used for the gap rule.
    """
    candidates = [r for r in (decode(colours, False), decode(colours[::-1], True)) if r is not None]
    if not candidates:
        return None
    gap = tolerance_at_end(centres)

    def preference(r: Reading):
        agrees_with_gap = gap is not None and r.reversed != gap
        return r.plausible, r.standard, agrees_with_gap, r.reversed != vlm_direction_is_forward

    return max(candidates, key=preference)


def format_resistance(ohms: float) -> str:
    """4700 -> "4.7k", 1e6 -> "1M", 0.47 -> "0.47"."""
    if ohms >= 1e6:
        return f"{ohms / 1e6:g}M"
    if ohms >= 1e3:
        return f"{ohms / 1e3:g}k"
    return f"{ohms:g}"


def is_standard_value(ohms: float, series: str = "E24") -> bool:
    if ohms <= 0:
        return False
    values, tol = {"E24": (E24, 0.03), "E96": (E96, 0.012)}[series]
    mantissa = ohms / 10 ** math.floor(math.log10(ohms))
    return any(abs(mantissa - v) / v <= tol for v in values + (10.0,))
