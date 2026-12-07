"""Class imbalance helpers."""

from __future__ import annotations

from collections import Counter
from typing import Any

import torch
from torch.utils.data import WeightedRandomSampler

from torchmine import _console
from torchmine.data.split import labels_of


def _counts(ds: Any, num_classes: int | None = None) -> torch.Tensor:
    labels = labels_of(ds)
    if labels is None:
        raise ValueError("dataset has no labels (need `.targets` or (x, y) items)")
    c = Counter(int(y) for y in labels)
    n = max(num_classes or 0, max(c) + 1)
    return torch.tensor([c.get(i, 0) for i in range(n)], dtype=torch.float64)


def class_weights(
    ds: Any, method: str = "inverse", beta: float = 0.999, num_classes: int | None = None
) -> torch.Tensor:
    """Per-class weights normalized to mean 1, for `CrossEntropyLoss(weight=...)`.

    Args:
        method: "inverse" (1/n), "sqrt_inverse" (1/sqrt(n)) or "effective" ((1-beta)/(1-beta^n),
            Cui et al. 2019).
    """
    counts = _counts(ds, num_classes)
    safe = counts.clamp(min=1)
    if method == "inverse":
        w = 1.0 / safe
    elif method == "sqrt_inverse":
        w = 1.0 / safe.sqrt()
    elif method == "effective":
        w = (1 - beta) / (1 - beta**safe)
    else:
        raise ValueError("method must be 'inverse', 'sqrt_inverse' or 'effective'")
    w = torch.where(counts > 0, w, torch.zeros_like(w))
    present = counts > 0
    w = w / w[present].mean()
    return w.float()


def balanced_sampler(
    ds: Any, replacement: bool = True, num_samples: int | None = None
) -> WeightedRandomSampler:
    """Sampler drawing every class equally often (weights 1/count per sample)."""
    labels = [int(y) for y in labels_of(ds)]
    c = Counter(labels)
    weights = torch.tensor([1.0 / c[y] for y in labels], dtype=torch.double)
    return WeightedRandomSampler(weights, num_samples or len(labels), replacement=replacement)


def suggest_loss(ds_or_stats: Any, task: str = "auto", verbose: bool = True) -> torch.nn.Module:
    """Recommend and instantiate a loss from class balance; prints the rationale."""
    import torch.nn as nn

    from torchmine.nn import AsymmetricLoss, ClassBalancedLoss, DiceCELoss, FocalLoss

    stats = ds_or_stats
    if not hasattr(stats, "class_counts"):
        from torchmine.data.stats import describe

        stats = describe(ds_or_stats, plots=False, verbose=False)
    if task == "auto":
        if stats.target and not stats.class_counts:
            task = "regression"
        else:
            task = "multiclass"
    if task == "multilabel":
        why = "multi-label: AsymmetricLoss down-weights the many easy negatives"
        loss: nn.Module = AsymmetricLoss()
    elif task == "segmentation":
        why = "segmentation: Dice handles small foreground regions, CE keeps gradients smooth"
        loss = DiceCELoss()
    elif task == "regression":
        why = "regression targets: MSELoss (try SmoothL1Loss if outliers)"
        loss = nn.MSELoss()
    else:
        counts = list(stats.class_counts.values())
        ratio = stats.imbalance_ratio or 1.0
        if ratio < 3:
            why = f"imbalance ratio {ratio:.1f} < 3: plain CrossEntropyLoss is fine"
            loss = nn.CrossEntropyLoss()
        elif ratio <= 20:
            why = (
                f"imbalance ratio {ratio:.1f} (3–20): FocalLoss(gamma=2) focuses on hard/rare "
                "examples; CrossEntropyLoss(weight=tm.data.class_weights(ds)) also works"
            )
            loss = FocalLoss(gamma=2.0)
        else:
            why = (
                f"imbalance ratio {ratio:.1f} > 20: ClassBalancedLoss (effective-number "
                "weights + focal); also consider tm.data.balanced_sampler(ds) or LDAMLoss"
            )
            loss = ClassBalancedLoss(counts, beta=0.999, base="focal")
    _console.echo(f"suggest_loss → {type(loss).__name__}: {why}", verbose=verbose)
    return loss
