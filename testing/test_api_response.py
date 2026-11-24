import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.pipeline import _to_response  # noqa: E402
from backend.vlm import Detection  # noqa: E402


def test_location_is_x_y_width_height():
    # a part without bands needs no image
    d = Detection("IC", "LM358", "THT", (10, 20, 110, 60), None)
    assert _to_response(d, None).location == (10, 20, 100, 40)
