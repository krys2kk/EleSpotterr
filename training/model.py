"""
BandNet: small 1-D NN over the colour profile.
In (batch, 3, T): L*/median, u*/100, v*/100. Out (batch, T, 12): log-probs of 11 colours + blank.

Loss "frames": per-column CE vs the hand-marked band shares (training/positions.py).
Loss "ctc" (older models, colour sequence only): Graves et al., ICML 2006,
https://www.cs.toronto.edu/~graves/icml_2006.pdf; torch.nn.CTCLoss.
Conv + BiGRU + CTC per CRNN (Shi, Bai, Yao, 2015, https://arxiv.org/abs/1507.05717); dilated residual
blocks per TCN (Bai, Kolter, Koltun, 2018, https://arxiv.org/abs/1803.01271).
"""

from __future__ import annotations

import math

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ModelParams:
    channels: int = 48
    blocks: int = 3          # dilations 1, 2, 4, ...
    kernel: int = 5          # 3 often merged adjacent bands (black black)
    gru: int = 0             # BiGRU hidden size, 0 = conv only
    dropout: float = 0.2
    in_channels: int = 3
    classes: int = 12        # 11 colours + blank
    # standardise inputs on train profiles: raw u*, v* vary 3.4x less than L*; w/o it ~1 seed in 3
    # learned only the 4 commonest colours
    standardise_inputs: bool = True
    # zero-init output layer -> all classes equally likely at start; fixes seeds stuck on the commonest
    # colours (init seed 2: 3.1 % -> 92.1 % val; LR, dropout, batch, colour balancing didn't help)
    zero_init_head: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        padding = dilation * (kernel - 1) // 2
        self.body = nn.Sequential(
            nn.Conv1d(channels, channels, kernel, padding=padding, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel, padding=padding, dilation=dilation),
            nn.BatchNorm1d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x + self.body(x))


class BandNet(nn.Module):
    def __init__(self, p: ModelParams):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(p.in_channels, p.channels, 5, padding=2),
                                  nn.BatchNorm1d(p.channels), nn.ReLU())
        self.blocks = nn.Sequential(*[ResidualBlock(p.channels, p.kernel, 2 ** i, p.dropout) for i in range(p.blocks)])
        self.gru = nn.GRU(p.channels, p.gru, batch_first=True, bidirectional=True) if p.gru else None
        self.head = nn.Conv1d(2 * p.gru if p.gru else p.channels, p.classes, 1)
        if p.zero_init_head:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
        # fixed input scaling, saved w/ weights and in ONNX
        self.register_buffer("input_mean", torch.zeros(1, p.in_channels, 1))
        self.register_buffer("input_std", torch.ones(1, p.in_channels, 1))

    def set_input_scaling(self, profiles) -> None:
        """Per-channel mean/std of train profiles (..., C, T)."""
        x = torch.as_tensor(profiles).float().transpose(-2, -1).reshape(-1, self.input_mean.shape[1])
        self.input_mean.copy_(x.mean(0).view(1, -1, 1))
        self.input_std.copy_(x.std(0).clamp_min(1e-6).view(1, -1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, C, T) -> (batch, T, classes) log-probs."""
        h = self.blocks(self.stem((x - self.input_mean) / self.input_std))
        if self.gru is not None:
            h, _ = self.gru(h.transpose(1, 2))
            h = h.transpose(1, 2)
        return torch.log_softmax(self.head(h), dim=1).transpose(1, 2)


def frame_loss(log_probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Soft-target CE -sum t log p, mean over columns and resistors; (batch, T, classes), rows sum to 1."""
    return -(targets * log_probs).sum(-1).mean()


def ctc_loss_either_direction(log_probs: torch.Tensor, targets: list[torch.Tensor], mode: str = "mixture") -> torch.Tensor:
    """
    CTC vs the label read forwards or backwards (direction unknown):
    "mixture" -log(p(label)/2 + p(reversed)/2), smooth; "min" better direction only (noisy early on).
    """
    ctc = nn.CTCLoss(blank=0, reduction="none", zero_infinity=(mode == "min"))
    lp = log_probs.transpose(0, 1)  # (T, batch, classes) for CTCLoss
    batch, steps = log_probs.shape[0], log_probs.shape[1]
    input_lengths = torch.full((batch,), steps, dtype=torch.long)
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    forward = ctc(lp, torch.cat(targets), input_lengths, target_lengths)
    backward = ctc(lp, torch.cat([t.flip(0) for t in targets]), input_lengths, target_lengths)
    if mode == "min":
        nll = torch.minimum(forward, backward)
    else:
        nll = math.log(2) - torch.logsumexp(torch.stack([-forward, -backward]), dim=0)
    return (nll / target_lengths).mean()
