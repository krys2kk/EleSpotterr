import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.bands.color_code import GRAY_SILVER, choose_direction, decode  # noqa: E402
from training.datasets import archive_samples  # noqa: E402

GS = GRAY_SILVER


@pytest.mark.parametrize("colours, ohms, bands", [
    (["brown", "green", "black", GS, "brown"], 1.5, ["brown", "green", "black", "silver", "brown"]),
    ([GS, "red", "red", "gold"], 8200, ["gray", "red", "red", "gold"]),
    (["brown", "black", "red", GS], 1000, ["brown", "black", "red", "silver"]),
    (["green", "brown", "black", "brown", "brown"], 5100, None),
    (["brown", "black", "black", "yellow", "brown"], 1e6, None),
])
def test_merged_class_resolved_by_role(colours, ohms, bands):
    r = decode(colours)
    assert r is not None and r.ohms == pytest.approx(ohms)
    if bands:
        assert r.bands == bands


def test_merged_class_as_tempco_is_rejected():
    assert decode(["brown", "black", "black", "brown", "brown", GS]) is None


def test_gold_cannot_be_a_digit():
    assert decode(["gold", "red", "black", "brown"]) is None


def test_direction_follows_the_code_structure():
    r = choose_direction(["gold", "red", "violet", "yellow"])  # profile order, read reversed
    assert r is not None and r.reversed and r.ohms == pytest.approx(4700)


def test_every_archive_label_decodes_with_merged_gray_silver():
    for s in archive_samples():
        merged = [GS if c in ("gray", "silver") else c for c in s.bands]
        r = decode(merged)
        assert r is not None, s.rel
        assert r.ohms == pytest.approx(s.ohms, rel=1e-6), (s.rel, s.bands, r.bands)


def test_gap_before_tolerance_band_decides_when_both_directions_are_valid():
    profile_order = ["brown", "black", "black", "red", "brown"]  # 10 kOhm forwards, 120 Ohm backwards
    tolerance_last = [10, 20, 30, 40, 60]   # widest gap at the end
    tolerance_first = [10, 30, 40, 50, 60]  # widest gap at the start
    assert choose_direction(profile_order, centres=tolerance_last).ohms == pytest.approx(10000)
    assert choose_direction(profile_order, centres=tolerance_first).ohms == pytest.approx(120)
    # equal gaps: the vision model's direction decides
    assert choose_direction(profile_order, centres=[10, 20, 30, 40, 50]).ohms == pytest.approx(10000)
    assert choose_direction(profile_order, vlm_direction_is_forward=False, centres=[10, 20, 30, 40, 50]).ohms == pytest.approx(120)
