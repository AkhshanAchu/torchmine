"""Dataset splitting and label extraction."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch
from torch.utils.data import Subset


def labels_of(ds: Any, max_samples: int | None = None) -> list | None:
    """Labels from `ds.targets` (through Subsets) or by iterating once. None if unlabeled."""
    if isinstance(ds, Subset):
        base = labels_of(ds.dataset, None)
        if base is None:
            return None
        idx = list(ds.indices)[:max_samples] if max_samples else list(ds.indices)
        return [base[int(i)] for i in idx]
    t = getattr(ds, "targets", None)
    if t is None and hasattr(ds, "tensors") and len(ds.tensors) >= 2:
        t = ds.tensors[1]
    if t is not None:
        t = t.tolist() if isinstance(t, torch.Tensor) else list(t)
        return t[:max_samples] if max_samples else t
    n = len(ds) if max_samples is None else min(len(ds), max_samples)
    out = []
    for i in range(n):
        item = ds[i]
        if not isinstance(item, (tuple, list)) or len(item) < 2:
            return None
        y = item[1]
        out.append(y.item() if isinstance(y, torch.Tensor) and y.numel() == 1 else y)
    return out


def _counts(n: int, fractions: tuple[float, ...]) -> list[int]:
    raw = [n * f for f in fractions]
    counts = [int(r) for r in raw]
    rem = n - sum(counts) if abs(sum(fractions) - 1) < 1e-6 else 0
    order = sorted(range(len(raw)), key=lambda i: raw[i] - counts[i], reverse=True)
    for i in order[:rem]:
        counts[i] += 1
    return counts


def split(
    ds: Any, fractions: tuple[float, ...] = (0.8, 0.1, 0.1), stratify: bool = True, seed: int = 0
) -> list[Subset]:
    """Split into `torch.utils.data.Subset`s, stratified by label when possible."""
    fractions = tuple(fractions)
    if sum(fractions) > 1 + 1e-6:
        raise ValueError(f"fractions sum to {sum(fractions)} > 1")
    g = torch.Generator().manual_seed(seed)
    labels = labels_of(ds) if stratify else None
    hashable = labels is not None and all(isinstance(y, (int, str)) for y in labels[:100])
    parts: list[list[int]] = [[] for _ in fractions]
    if hashable:
        by_cls: dict[Any, list[int]] = defaultdict(list)
        for i, y in enumerate(labels):
            by_cls[y].append(i)
        for cls in sorted(by_cls, key=str):
            idx = by_cls[cls]
            perm = torch.randperm(len(idx), generator=g).tolist()
            start = 0
            for k, c in enumerate(_counts(len(idx), fractions)):
                parts[k].extend(idx[j] for j in perm[start : start + c])
                start += c
        for k in range(len(parts)):
            p = torch.randperm(len(parts[k]), generator=g).tolist()
            parts[k] = [parts[k][j] for j in p]
    else:
        perm = torch.randperm(len(ds), generator=g).tolist()
        start = 0
        for k, c in enumerate(_counts(len(ds), fractions)):
            parts[k] = perm[start : start + c]
            start += c
    return [Subset(ds, p) for p in parts]
