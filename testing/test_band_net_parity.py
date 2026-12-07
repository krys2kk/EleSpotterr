"""ONNX export gives the same output as the PyTorch model. Run by pytest."""
# Praca: podrozdz. 6.2 „Testy jednostkowe”; podrozdz. 5.9 „Eksport i wdrożenie modelu”

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
torch = pytest.importorskip("torch")
from backend.bands.band_net import BandNetModel
from backend.bands.features import ProfileParams
from training.model import BandNet, ModelParams
from training.train import RunConfig, export


@pytest.mark.parametrize("gru", [0, 32])
def test_onnx_matches_torch(tmp_path, gru):
    torch.manual_seed(0)
    config = RunConfig(model=ModelParams(gru=gru), profile=ProfileParams(length=96))
    model = BandNet(config.model).eval()
    export(model, config, metrics={}, thresholds={}, model_dir=tmp_path)

    x = np.random.default_rng(0).normal(size=(4, 3, 96)).astype(np.float32)
    with torch.no_grad():
        expected = model(torch.from_numpy(x)).numpy()
    actual = BandNetModel(tmp_path).log_probs(x)
    assert actual.shape == expected.shape == (4, 96, 12)
    assert np.abs(actual - expected).max() < 1e-4
