import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from training.datasets import _reading_order, read_label_rows, write_label_rows  # noqa: E402

# what Excel with a Polish locale wrote back: Windows-1250, a ";" appended, whole lines quoted
EXCEL_SAVED = (
    "no,photo,detection,bands,use,group,note;\r\n"
    "13,a.jpg,1,red violet orange gold,1,bezowe, zła oś; pewnosc srednia\r\n"
    "14,a.jpg,2,gold red orange brown,1,bezowe,odwrócona oś;\r\n"
    '"58,b.jpg,1,,0,niebieskie,""za male, niejednoznaczne przypisanie""";\r\n'
).encode("cp1250")


def test_reads_excel_saved_file(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_bytes(EXCEL_SAVED)
    rows = read_label_rows(path)
    assert [r["no"] for r in rows] == ["13", "14", "58"]
    assert rows[0]["note"] == "zła oś; pewnosc srednia"
    assert rows[2]["note"] == "za male, niejednoznaczne przypisanie" and rows[2]["bands"] == ""


def test_round_trip_in_excel_friendly_format(tmp_path):
    path = tmp_path / "labels.csv"
    rows = [{"no": "0", "photo": "a.jpg", "detection": "3", "bands": "red red red gold", "use": "1",
             "group": "bezowe", "note": "2,2k; zła oś"}]
    write_label_rows(rows, path)
    assert path.read_bytes().startswith(b"\xef\xbb\xbf") and b";" in path.read_bytes().splitlines()[0]
    assert read_label_rows(path) == rows


def test_labels_written_along_a_reversed_axis_are_put_in_reading_order():
    assert _reading_order(("gold", "red", "orange", "brown"), "") == ("brown", "orange", "red", "gold")
    assert _reading_order(("green", "brown", "black", "brown", "brown"), "5100") == ("green", "brown", "black", "brown", "brown")
    # both directions valid, the value in the note decides
    assert _reading_order(("brown", "brown", "black", "brown", "green"), "5100") == ("green", "brown", "black", "brown", "brown")
