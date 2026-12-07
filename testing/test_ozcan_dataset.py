# Praca: podrozdz. 6.2 „Testy jednostkowe”; pkt 5.3.1 „Zdjęcia pojedynczych rezystorów”; pkt 5.3.3 „Podział na zbiory”
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from training import datasets
from training.datasets import OZCAN_PER_CLASS, OZCAN_SPLIT, ozcan_samples


def test_ozcan_sample_is_fixed_and_split_10_2_8(monkeypatch):
    samples = ozcan_samples()
    if not samples:
        pytest.skip("datasets/ozcan/ is not unpacked")
    assert samples == ozcan_samples()
    assert len({s.rel for s in samples}) == len(samples)
    monkeypatch.setattr(datasets, "OZCAN_EXTRA_PER_CLASS", 0)
    first = datasets.ozcan_samples()
    assert set(first) <= set(samples)
    assert all(s.split == "train" for s in set(samples) - set(first))
    per_folder = Counter(s.cls for s in first)
    assert set(per_folder.values()) == {OZCAN_PER_CLASS}
    for cls in per_folder:
        parts = Counter(s.split for s in first if s.cls == cls)
        assert (parts["train"], parts["val"], parts["test"]) == OZCAN_SPLIT
