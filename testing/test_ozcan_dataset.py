import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.bands.color_code import decode  # noqa: E402
from training.annotate_bands import candidate_codes, validate, value_only_label  # noqa: E402
from training.crops import CropRecord  # noqa: E402
from training import datasets  # noqa: E402
from training.datasets import OZCAN_PER_CLASS, OZCAN_SPLIT, OZCAN_VALUES, ozcan_samples  # noqa: E402
from training.profiles import Item  # noqa: E402


@pytest.mark.parametrize("folder", sorted(f for f, ohms in OZCAN_VALUES.items() if ohms is not None))
def test_every_folder_value_has_colour_codes_that_read_back(folder):
    ohms = OZCAN_VALUES[folder]
    codes = candidate_codes(ohms)
    assert {len(c) for c in codes} <= {4, 5} and codes
    for code in codes:
        assert decode(code).ohms == pytest.approx(ohms)


def test_candidate_codes_of_4k7():
    codes = candidate_codes(4700)
    assert codes[0] == ["yellow", "violet", "red", "gold"]  # the commonest first
    assert ["yellow", "violet", "black", "brown", "brown"] in codes
    assert ["brown", "black", "gold", "gold"] in candidate_codes(1)  # multiplier below one


def test_value_only_label_prefers_the_network_reading_of_the_folder_value():
    colours, origin = value_only_label(4700, ["gold", "red", "violet", "yellow"])  # read from the other end
    assert origin == "network" and colours == ["yellow", "violet", "red", "gold"]
    colours, origin = value_only_label(4700, ["yellow", "violet", "orange", "gold"])  # 47k: wrong multiplier
    assert origin == "nearest" and colours == ["yellow", "violet", "red", "gold"]
    assert value_only_label(None, ["yellow", "violet", "red", "gold"])[1] == "network_only"
    assert value_only_label(None, ["gold"]) == ([], "none")


def _ozcan_item() -> Item:
    record = CropRecord("ozcan", "4K7_1-4W/a.jpg", 0, "c.jpg", [[0.0, 0.0], [100.0, 0.0]], [0, 0, 100, 10], 100.0, 1.0)
    return Item(record, (), 4700.0, "train", "4K7_1-4W", "other", "ozcan")


def test_validate_accepts_any_valid_code_for_ozcan_and_rejects_invalid_ones():
    bands = lambda colours: [{"colour": c, "start": 0.1 + 0.2 * k, "end": 0.2 + 0.2 * k} for k, c in enumerate(colours)]
    entry = validate(_ozcan_item(), {"status": "ok", "reversed": True,
                                     "bands": bands(["gold", "orange", "violet", "yellow"])}, 0.1)  # 47k, not 4.7k
    assert entry["reversed"] and [b["colour"] for b in entry["bands"]] == ["gold", "orange", "violet", "yellow"]
    with pytest.raises(ValueError):
        validate(_ozcan_item(), {"status": "ok", "reversed": False, "bands": bands(["gold", "gold"])}, 0.1)


def test_ozcan_sample_is_fixed_and_split_10_2_8(monkeypatch):
    samples = ozcan_samples()
    if not samples:
        pytest.skip("datasets/ozcan/ is not unpacked")
    assert samples == ozcan_samples()
    assert len({s.rel for s in samples}) == len(samples)
    monkeypatch.setattr(datasets, "OZCAN_EXTRA_PER_CLASS", 0)
    first = datasets.ozcan_samples()
    # the extra draw leaves the first sample and its split untouched and only adds training photos
    assert set(first) <= set(samples)
    assert all(s.split == "train" for s in set(samples) - set(first))
    per_folder = Counter(s.cls for s in first)
    assert set(per_folder.values()) == {OZCAN_PER_CLASS}
    for cls in per_folder:
        parts = Counter(s.split for s in first if s.cls == cls)
        assert (parts["train"], parts["val"], parts["test"]) == OZCAN_SPLIT
