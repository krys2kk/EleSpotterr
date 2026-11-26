import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.bands.features import ProfileParams, column_of, fraction_of, profile, profile_luv  # noqa: E402
from training.datasets import EXCLUDED_CLASSES, archive_samples  # noqa: E402
from training.model import frame_loss  # noqa: E402
from training.positions import frame_targets, load_positions, reproject, save_position, spans_array  # noqa: E402


@pytest.mark.parametrize("params", [ProfileParams(), ProfileParams(length=96, extend=0.2)])
def test_axis_fraction_and_profile_column_are_inverse(params):
    # the axis ends sit `extend` inside the profile; the extended ends are its first and last column edge
    assert column_of(-params.extend, params) == pytest.approx(0)
    assert column_of(1 + params.extend, params) == pytest.approx(params.length)
    for f in (-0.05, 0.0, 0.37, 1.0, 1.08):
        assert fraction_of(column_of(f, params), params) == pytest.approx(f)


def test_profile_is_the_normalised_profile_luv():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, size=(80, 200, 3), dtype=np.uint8)
    params = ProfileParams()
    luv = profile_luv(image, (30, 40), (170, 42), params)
    out = profile(image, (30, 40), (170, 42), params)
    assert luv.shape == (params.length, 3) and out.shape == (3, params.length)
    assert np.allclose(out[1], luv[:, 1] / 100) and np.allclose(out[2], luv[:, 2] / 100)
    assert np.allclose(out[0], luv[:, 0] / max(1.0, float(np.median(luv[:, 0]))))


def test_save_position_round_trip(tmp_path):
    path = tmp_path / "band_positions.json"
    first = {"status": "ok", "axis": [[1, 2], [3, 4]], "reversed": False,
             "bands": [{"colour": "brown", "start": 0.1, "end": 0.2}], "time": "t"}
    save_position("archive/a.jpg#0", first, path)
    save_position("archive/b.jpg#0", {**first, "status": "bad_axis"}, path)
    save_position("archive/a.jpg#0", {**first, "reversed": True}, path)  # replaces, does not duplicate
    data = load_positions(path)
    assert set(data) == {"archive/a.jpg#0", "archive/b.jpg#0"}
    assert data["archive/a.jpg#0"]["reversed"] is True
    assert json.loads(path.read_text(encoding="utf-8")) == data
    assert not path.with_suffix(".json.tmp").exists()


AXIS = [[10.0, 20.0], [110.0, 20.0]]
MARKED = [(2, 0.1, 0.2), (5, 0.4, 0.5)]


def test_reproject_same_axis_is_identity():
    assert reproject(MARKED, AXIS, (10, 20), (110, 20)) == pytest.approx(MARKED)


def test_reproject_reversed_axis_mirrors_and_keeps_physical_order():
    out = reproject(MARKED, AXIS, (110, 20), (10, 20))
    assert [c for c, _, _ in out] == [5, 2]  # sorted along the new axis
    assert out[0][1:] == pytest.approx((0.5, 0.6)) and out[1][1:] == pytest.approx((0.8, 0.9))


def test_reproject_moved_ends_and_shrunk_crop():
    # crop halved; the new axis starts 10 px (scaled) later and is 40 px long: f' = (f * 100 - 20) / 80
    out = reproject(MARKED, AXIS, (15.0, 10.0), (55.0, 10.0), scale=0.5)
    assert out[0][1:] == pytest.approx(((10 - 20) / 80, (20 - 20) / 80))
    assert out[1][1:] == pytest.approx(((40 - 20) / 80, (50 - 20) / 80))
    # a sideways shift does not change positions along the axis
    assert reproject(MARKED, AXIS, (10, 25), (110, 25)) == pytest.approx(MARKED)


def test_frame_targets_cover_marked_columns():
    spans = spans_array([(3, 2.0, 4.0), (7, 6.5, 8.25)])
    t = frame_targets(spans, 10, 12)
    assert t.shape == (10, 12)
    assert np.allclose(t.sum(-1), 1)
    assert np.allclose(t[2:4, 3], 1) and np.allclose(t[[0, 1, 4, 5, 9], 0], 1)
    assert t[6, 7] == pytest.approx(0.5) and t[6, 0] == pytest.approx(0.5)   # band starts mid-column
    assert t[7, 7] == pytest.approx(1.0)
    assert t[8, 7] == pytest.approx(0.25) and t[8, 0] == pytest.approx(0.75)
    batched = frame_targets(np.stack([spans, spans_array([])]), 10, 12)
    assert np.allclose(batched[0], t) and np.allclose(batched[1, :, 0], 1)  # no marks: all blank


def test_frame_loss_is_zero_for_a_perfect_prediction_and_grows_otherwise():
    t = torch.from_numpy(frame_targets(spans_array([(3, 2.0, 4.0)]), 10, 12))[None]
    perfect = torch.log(t.clamp_min(1e-12))
    assert frame_loss(perfect, t).item() == pytest.approx(0, abs=1e-9)
    uniform = torch.full_like(t, -np.log(12))
    assert frame_loss(uniform, t).item() == pytest.approx(np.log(12))


def test_excluded_class_is_gone_and_other_splits_are_unchanged():
    samples = archive_samples()
    assert not any(s.cls in EXCLUDED_CLASSES for s in samples)
    before = {s.rel: s.split for s in archive_samples(excluded=())}
    assert all(before[s.rel] == s.split for s in samples)
    per_class = Counter((s.cls, s.split) for s in samples)
    for cls in {s.cls for s in samples}:
        assert (per_class[(cls, "train")], per_class[(cls, "val")], per_class[(cls, "test")]) == (5, 1, 4)
