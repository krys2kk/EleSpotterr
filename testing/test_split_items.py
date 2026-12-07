"""split_items keeps only the requested photo sets. Run by pytest."""
# Praca: podrozdz. 6.2 „Testy jednostkowe”; pkt 5.3.3 „Podział na zbiory”
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from training.train import split_items


def _item(source, split, flagged=False):
    return SimpleNamespace(record=SimpleNamespace(source=source), split=split, detected=True, flagged=flagged,
                           bands=("brown", "black", "red", "gold"))


ITEMS = [_item("archive", "train"), _item("archive", "val"), _item("ozcan", "train"), _item("ozcan", "val"),
         _item("ozcan", "test"), _item("ozcan", "train", flagged=True), _item("emulator", "emulator")]


def test_default_uses_both_photo_sets_and_the_emulator():
    train, val = split_items(ITEMS)
    assert sorted(it.record.source for it in train) == ["archive", "emulator", "ozcan"]
    assert sorted(it.record.source for it in val) == ["archive", "ozcan"]


def test_ozcan_only():
    train, val = split_items(ITEMS, sources=("ozcan",))
    assert [it.record.source for it in train] == ["ozcan", "emulator"]
    assert [it.record.source for it in val] == ["ozcan"]
    train, _ = split_items(ITEMS, use_emulator=False, sources=("ozcan",))
    assert [it.record.source for it in train] == ["ozcan"]
