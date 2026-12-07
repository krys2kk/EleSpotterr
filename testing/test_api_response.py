# Praca: podrozdz. 6.2 „Testy jednostkowe”; podrozdz. 3.6 „Model danych”; pkt 4.2.1 „Konstrukcja promptu”
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pytest

from backend.pipeline import _to_response
from backend.utils import format_value
from backend.vlm import Detection


def test_location_is_x_y_width_height():
    d = Detection("IC", "LM358", "THT", (10, 20, 110, 60), None)
    assert _to_response(d, None).location == (10, 20, 100, 40)


@pytest.mark.parametrize("raw, shown", [
    ("1500", "1.5k"), ("0.0001", "100µ"), ("0.00000022", "220n"), ("1e-11", "10p"), ("3.3", "3.3"),
    ("1000000", "1M"), ("2200000000", "2.2G"), ("0.47", "470m"), ("999999", "1M"), ("4,7", "4.7"),
    ("LM358", "LM358"), ("TO-92", "TO-92"), ("", ""),
])
def test_vlm_value_shown_with_si_prefix(raw, shown):
    assert format_value(raw) == shown
    d = Detection("Capacitor", raw, "THT", (0, 0, 10, 10), None)
    assert _to_response(d, None).value == shown
