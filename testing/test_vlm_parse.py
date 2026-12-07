# Praca: podrozdz. 6.2 „Testy jednostkowe”; pkt 4.2.3 „Parsowanie i przeliczanie współrzędnych”
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.vlm import parse


def test_line_format():
    (d,) = parse("Resistor|1500|THT|120 340 260 395|125 368 255 366", 1000, 1000)
    assert d.box == (120, 340, 260, 395) and d.axis == ((125, 368), (255, 366)) and d.is_banded_resistor


def test_box_written_y_first_is_transposed():
    (d,) = parse("Resistor|100000|THT|287 234|484 718|348 421 685 332", 1000, 1000)
    assert d.box == (234, 287, 718, 484)
    assert d.axis == ((348, 421), (685, 332))


def test_json_answer_is_accepted():
    text = '```json\n[{"type": "Resistor", "value": 270, "tech": "THT", "box": [228, 448, 762, 650], ' \
           '"axis": [624, 640, 237, 532]}]\n```'
    (d,) = parse(text, 1000, 1000)
    assert d.value == "270" and d.axis == ((624, 640), (237, 532))


def test_marking_or_package_in_value_field():
    text = "IC|LM358|THT|500 200 640 300\nTransistor|TO-92|SMD|700 420 740 470\nIC|DIP-8|THT|10 20 110 60"
    ic, tr, pkg = parse(text, 1000, 1000)
    assert ic.value == "LM358" and ic.axis is None and not ic.is_banded_resistor
    assert tr.value == "TO-92" and tr.technology == "SMD" and tr.box == (700, 420, 740, 470)
    assert pkg.value == "DIP-8" and pkg.box == (10, 20, 110, 60)


def test_axis_far_outside_its_box_is_dropped():
    (d,) = parse("Resistor|220|THT|100 100 200 150|100 120 400 130", 1000, 1000)
    assert d.axis is None
