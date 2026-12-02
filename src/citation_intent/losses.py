"""Predeclared imbalance-aware objectives shared by every model condition."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F


def class_weights(labels: np.ndarray, num_classes: int) -> np.ndarray:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError("Every class must occur in the fitting partition.")
    return len(labels) / (num_classes * counts)


class ClassificationLoss:
    VALID = {"cross_entropy", "class_weight", "logit_adjustment"}

    def __init__(
        self,
        name: str,
        labels: np.ndarray,
        *,
        num_classes: int,
        device: torch.device,
        logit_tau: float = 1.0,
    ) -> None:
        if name not in self.VALID:
            raise ValueError(f"Unknown loss {name!r}; choose from {sorted(self.VALID)}")
        self.name = name
        self.weight: torch.Tensor | None = None
        self.adjustment: torch.Tensor | None = None
        if name == "class_weight":
            self.weight = torch.tensor(
                class_weights(labels, num_classes), dtype=torch.float32, device=device
            )
        elif name == "logit_adjustment":
            counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
            priors = counts / counts.sum()
            self.adjustment = torch.tensor(
                logit_tau * np.log(priors + 1e-12), dtype=torch.float32, device=device
            )

    def __call__(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        training_logits = logits
        if self.adjustment is not None:
            training_logits = training_logits + self.adjustment
        return F.cross_entropy(training_logits, targets, weight=self.weight)

