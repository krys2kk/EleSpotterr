"""
BandNet: a small 1-D network over the axial colour profile of a resistor.

Input (batch, 3, T): L*/median, u*/100, v*/100 along the body (backend/bands/features.py).
Output (batch, T, 12): per-column log-probabilities of 11 band colours + the blank
("no band here": body, gap or background).

Trained per column (frame_loss): the band edges were marked by hand (training/positions.py), so
every column has a known share of each band colour and of the blank, and the loss is the cross
entropy between that and what the network outputs. The model is thus judged by how well the
probability it gives each column of belonging to a band agrees with the marks.
Earlier models were trained with Connectionist Temporal Classification, which needs only the
colour sequence, not where the bands are (still available as TrainParams.loss = "ctc"):
Graves et al., "Connectionist Temporal Classification", ICML 2006,
https://www.cs.toronto.edu/~graves/icml_2006.pdf (loss: torch.nn.CTCLoss,
https://pytorch.org/docs/stable/generated/torch.nn.CTCLoss.html). The output is decoded the same
way either way (backend/bands/band_net.greedy_decode).
Convolutional feature extractor + optional bidirectional recurrent layer + CTC follows CRNN
(Shi, Bai, Yao, 2015, https://arxiv.org/abs/1507.05717); the residual blocks with growing dilation
follow temporal convolutional networks (Bai, Kolter, Koltun, 2018, https://arxiv.org/abs/1803.01271).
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
    kernel: int = 5          # with 3, adjacent bands (e.g. black black) were often merged
    gru: int = 0             # hidden size of the BiGRU, 0 = convolutions only
    dropout: float = 0.2
    in_channels: int = 3
    classes: int = 12        # 11 colours + blank
    # Scale every input channel to zero mean / unit variance of the training profiles. Raw u*, v* vary
    # 3.4x less than L*/median, and without this about one seed in three settled in a minimum that
    # tells apart only the four commonest colours (black, brown, red, gold).
    standardise_inputs: bool = True
    # Start the output layer at zero, so every class (and the blank) starts equally likely whatever
    # the seed: a random start fixed some seeds in a minimum that uses only the commonest colours
    # (init seed 2: 3.1 % -> 92.1 % archive validation; LR, dropout, batch size and colour-balanced
    # sampling did not help).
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
        # fixed (not trained) input scaling, saved with the weights and exported to ONNX
        self.register_buffer("input_mean", torch.zeros(1, p.in_channels, 1))
        self.register_buffer("input_std", torch.ones(1, p.in_channels, 1))

    def set_input_scaling(self, profiles) -> None:
        """Per-channel mean and std of training profiles, any shape (..., C, T)."""
        x = torch.as_tensor(profiles).float().transpose(-2, -1).reshape(-1, self.input_mean.shape[1])
        self.input_mean.copy_(x.mean(0).view(1, -1, 1))
        self.input_std.copy_(x.std(0).clamp_min(1e-6).view(1, -1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, C, T) -> (batch, T, classes) log-probabilities."""
        h = self.blocks(self.stem((x - self.input_mean) / self.input_std))
        if self.gru is not None:
            h, _ = self.gru(h.transpose(1, 2))
            h = h.transpose(1, 2)
        return torch.log_softmax(self.head(h), dim=1).transpose(1, 2)


def frame_loss(log_probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Cross entropy with soft targets, -sum_k t_k log p_k, averaged over columns and resistors.
    log_probs and targets are (batch, T, classes); every target row sums to 1
    (training.positions.frame_targets). The marks give the colours in their physical order along
    the axis, so unlike CTC there is no reading direction to guess.
    """
    return -(targets * log_probs).sum(-1).mean()


def ctc_loss_either_direction(log_probs: torch.Tensor, targets: list[torch.Tensor], mode: str = "mixture") -> torch.Tensor:
    """
    CTC loss against the label read forwards or backwards.

    The network names colours in their physical order along the profile; the label is in reading
    order, and the vision model's reading direction is sometimes wrong (and the profiles are flipped
    on purpose during augmentation), so the direction is a hidden variable:
      "mixture" - marginalise over it: -log(p(label) / 2 + p(reversed label) / 2). Both directions get
                  gradient in proportion to how likely they are, so the choice settles smoothly;
      "min"     - only the better direction counts. Early in training both are equally bad, which
                  one wins is decided by noise, and similar profiles get contradictory targets.
    """
    ctc = nn.CTCLoss(blank=0, reduction="none", zero_infinity=(mode == "min"))
    lp = log_probs.transpose(0, 1)  # (T, batch, classes) as CTCLoss expects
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
