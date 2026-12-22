"""Losses: class-weighted focal, CORAL ordinal, and their hybrid. All take raw logits.

Model output layout (see models.py): logits[:, :K] are class logits, logits[:, K:] the K-1 CORAL
threshold logits (P(y > k)); the latter exist only when the loss is ordinal-aware.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits, y):
        logp = F.log_softmax(logits.float(), dim=-1).gather(1, y[:, None]).squeeze(1)
        loss = -((1 - logp.exp()) ** self.gamma) * logp
        if self.weight is not None:
            loss = loss * self.weight[y]
        return loss.mean()


class CoralLoss(nn.Module):
    """Cumulative binary targets t_k = 1[y > k], k = 0..K-2, BCE over the K-1 thresholds."""

    def forward(self, ord_logits, y):
        k = ord_logits.size(1)
        t = (y[:, None] > torch.arange(k, device=y.device)[None]).float()
        return F.binary_cross_entropy_with_logits(ord_logits.float(), t, reduction="none").sum(1).mean()


class HybridOrdinalFocalLoss(nn.Module):
    def __init__(self, n_classes=5, gamma=2.0, lam=1.0, class_weight=None):
        super().__init__()
        self.K, self.lam = n_classes, lam
        self.focal, self.coral = FocalLoss(gamma, class_weight), CoralLoss()

    def forward(self, logits, y):
        return self.focal(logits[:, :self.K], y) + self.lam * self.coral(logits[:, self.K:], y)


class CELoss(nn.Module):
    def __init__(self, n_classes=5, class_weight=None):
        super().__init__()
        self.K = n_classes
        self.register_buffer("weight", class_weight if class_weight is not None else None)

    def forward(self, logits, y):
        return F.cross_entropy(logits[:, :self.K].float(), y, weight=self.weight)


def build_loss(name: str, class_weight, gamma=2.0, lam=1.0, n_classes=5) -> nn.Module:
    if name == "ce":
        return CELoss(n_classes, None)  # plain CE: unweighted unless --ce-weighted is given
    if name == "ce_w":
        return CELoss(n_classes, class_weight)
    if name == "focal":
        return FocalLoss(gamma, class_weight)
    if name == "hybrid":
        return HybridOrdinalFocalLoss(n_classes, gamma, lam, class_weight)
    raise ValueError(name)


def head_dim(loss: str, n_classes=5) -> int:
    return n_classes + (n_classes - 1 if loss == "hybrid" else 0)


def coral_decode(ord_logits):
    """Predicted grade = number of thresholds with P(y>k) > 0.5."""
    return (torch.sigmoid(ord_logits.float()) > 0.5).sum(1)
