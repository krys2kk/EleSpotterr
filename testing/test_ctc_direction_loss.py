# Praca: podrozdz. 6.2 „Testy jednostkowe”; pkt 5.5.3 „Porównanie z funkcją straty CTC”; pkt 5.2.5 „Inicjalizacja warstwy wyjściowej”
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
torch = pytest.importorskip("torch")
from training.model import ctc_loss_either_direction


def test_mixture_lies_between_min_and_min_plus_log2():
    torch.manual_seed(0)
    log_probs = torch.log_softmax(torch.randn(6, 64, 12), dim=2)
    targets = [torch.tensor([2, 1, 9, 11]), torch.tensor([6, 1, 1, 3, 2]), torch.tensor([4, 8, 3, 11]),
               torch.tensor([1, 1, 1, 2, 2]), torch.tensor([3, 3, 2, 11]), torch.tensor([5, 2, 1, 2, 2])]
    hard = ctc_loss_either_direction(log_probs, targets, mode="min")
    soft = ctc_loss_either_direction(log_probs, targets, mode="mixture")
    assert hard.item() - 1e-5 <= soft.item() <= hard.item() + math.log(2) / min(len(t) for t in targets) + 1e-5


def test_mixture_is_symmetric_in_reading_direction():
    torch.manual_seed(1)
    log_probs = torch.log_softmax(torch.randn(2, 64, 12), dim=2)
    targets = [torch.tensor([2, 7, 4, 11]), torch.tensor([6, 1, 1, 3, 2])]
    a = ctc_loss_either_direction(log_probs, targets)
    b = ctc_loss_either_direction(log_probs, [t.flip(0) for t in targets])
    assert a.item() == pytest.approx(b.item(), rel=1e-6)


def test_zero_init_head_starts_uniform_for_any_seed():
    from training.model import BandNet, ModelParams

    for seed in range(3):
        torch.manual_seed(seed)
        model = BandNet(ModelParams(zero_init_head=True)).eval()
        out = model(torch.randn(2, 3, 128))
        assert torch.allclose(out, torch.full_like(out, -math.log(12)), atol=1e-6)
