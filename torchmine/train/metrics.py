"""Pure-torch accumulating metrics."""

from __future__ import annotations

from typing import Any, Callable

import torch

IGNORE_INDEX = -100


def _flatten_cls(preds: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Bring segmentation-like (N,C,*) / (N,*) to (M,C) / (M,)."""
    if preds.dim() > 2:
        c = preds.shape[1]
        preds = preds.movedim(1, -1).reshape(-1, c)
        targets = targets.reshape(-1)
    targets = targets.reshape(-1)
    keep = (targets != IGNORE_INDEX) & (targets >= 0)
    return preds[keep], targets[keep]


def to_labels(preds: torch.Tensor) -> torch.Tensor:
    """Logits/probs (N,C) → argmax; (N,) or (N,1) → threshold 0 on logits."""
    if preds.dim() == 1 or (preds.dim() == 2 and preds.shape[1] == 1):
        return (preds.reshape(-1) > 0).long()
    return preds.argmax(dim=1)


def to_scores(preds: torch.Tensor) -> torch.Tensor:
    """Logits → probabilities (sigmoid for one column, else softmax)."""
    preds = preds.float()
    if preds.dim() == 1 or preds.shape[1] == 1:
        p = torch.sigmoid(preds.reshape(-1))
        return torch.stack([1 - p, p], dim=1)
    return torch.softmax(preds, dim=1)


def confusion_matrix(
    preds: torch.Tensor, targets: torch.Tensor, num_classes: int | None = None
) -> torch.Tensor:
    """Confusion matrix `cm[true, pred]` from logits or label tensors."""
    if preds.dim() >= 2 and preds.dtype.is_floating_point:
        preds, targets = _flatten_cls(preds, targets)
        num_classes = num_classes or max(preds.shape[1], 2)
        labels = to_labels(preds)
    else:
        targets = targets.reshape(-1)
        labels = preds.reshape(-1).long()
        keep = (targets != IGNORE_INDEX) & (targets >= 0)
        labels, targets = labels[keep], targets[keep]
    targets = targets.long()
    n = int(
        max(
            num_classes or 0,
            int(labels.max()) + 1 if labels.numel() else 0,
            int(targets.max()) + 1 if targets.numel() else 0,
        )
    )
    idx = targets * n + labels
    return torch.bincount(idx.cpu(), minlength=n * n).reshape(n, n)


def precision_recall_f1(cm: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-class precision, recall, F1 and support from a confusion matrix."""
    cm = cm.double()
    tp = cm.diag()
    pred_pos = cm.sum(0)
    support = cm.sum(1)
    precision = torch.where(pred_pos > 0, tp / pred_pos.clamp(min=1), torch.zeros_like(tp))
    recall = torch.where(support > 0, tp / support.clamp(min=1), torch.zeros_like(tp))
    denom = precision + recall
    f1 = torch.where(
        denom > 0, 2 * precision * recall / denom.clamp(min=1e-12), torch.zeros_like(tp)
    )
    return {"precision": precision, "recall": recall, "f1": f1, "support": support}


def binary_auroc(scores: torch.Tensor, targets: torch.Tensor) -> float:
    """AUROC via the rank (Mann–Whitney U) method with tie averaging."""
    scores = scores.double().reshape(-1)
    targets = targets.reshape(-1).bool()
    n_pos = int(targets.sum())
    n_neg = targets.numel() - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = scores.argsort()
    s_sorted = scores[order]
    ranks = torch.empty_like(scores)
    ranks[order] = torch.arange(1, scores.numel() + 1, dtype=torch.float64)
    uniq, inv, counts = torch.unique(s_sorted, return_inverse=True, return_counts=True)
    if uniq.numel() < scores.numel():
        sums = torch.zeros(uniq.numel(), dtype=torch.float64).index_add_(
            0, inv, torch.arange(1, scores.numel() + 1, dtype=torch.float64)
        )
        avg = sums / counts
        ranks[order] = avg[inv]
    u = ranks[targets].sum() - n_pos * (n_pos + 1) / 2
    return float(u / (n_pos * n_neg))


class Metric:
    """Accumulating metric: `update(preds, targets)`, `compute()`, `reset()`."""

    name = "metric"
    higher_is_better = True

    def reset(self) -> None:
        raise NotImplementedError

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        raise NotImplementedError

    def compute(self) -> float:
        raise NotImplementedError

    def __init__(self) -> None:
        self.reset()


class _ConfusionMetric(Metric):
    def __init__(self, num_classes: int | None = None, multilabel: bool = False) -> None:
        self.num_classes = num_classes
        self.multilabel = multilabel
        super().__init__()

    def reset(self) -> None:
        self.cm: torch.Tensor | None = None
        self.ml_correct = 0.0
        self.ml_total = 0

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        preds, targets = preds.detach(), targets.detach()
        if self.multilabel or (targets.dtype.is_floating_point and targets.shape == preds.shape):
            pl = (preds > 0).long().reshape(-1)
            tl = (targets > 0.5).long().reshape(-1)
            self.ml_correct += float((pl == tl).sum())
            self.ml_total += pl.numel()
            cm = confusion_matrix(pl, tl, 2)
        else:
            cm = confusion_matrix(preds, targets, self.num_classes)
        if self.cm is None:
            self.cm = cm
        else:
            n = max(self.cm.shape[0], cm.shape[0])
            self.cm = _pad(self.cm, n) + _pad(cm, n)


def _pad(cm: torch.Tensor, n: int) -> torch.Tensor:
    if cm.shape[0] == n:
        return cm
    out = torch.zeros(n, n, dtype=cm.dtype)
    out[: cm.shape[0], : cm.shape[1]] = cm
    return out


class Accuracy(_ConfusionMetric):
    name = "acc"

    def compute(self) -> float:
        if self.ml_total:
            return self.ml_correct / self.ml_total
        if self.cm is None or self.cm.sum() == 0:
            return float("nan")
        return float(self.cm.diag().sum() / self.cm.sum())


class _PRF(_ConfusionMetric):
    key = "f1"
    average = "macro"

    def compute(self) -> float:
        if self.cm is None or self.cm.sum() == 0:
            return float("nan")
        if self.average == "micro":
            tp = self.cm.diag().sum().double()
            return float(tp / self.cm.sum())
        stats = precision_recall_f1(self.cm)
        present = (stats["support"] > 0) | (self.cm.sum(0) > 0)
        if self.cm.shape[0] == 2 and not self.ml_total:
            return float(stats[self.key][1])
        return float(stats[self.key][present].mean())


class Precision(_PRF):
    name, key = "precision", "precision"


class Recall(_PRF):
    name, key = "recall", "recall"


class F1(_PRF):
    name, key = "f1", "f1"


class F1Micro(_PRF):
    name, key, average = "f1_micro", "f1", "micro"


class IoU(_ConfusionMetric):
    name = "iou"
    dice = False

    def compute(self) -> float:
        if self.cm is None:
            return float("nan")
        cm = self.cm.double()
        tp = cm.diag()
        fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
        denom = (2 * tp + fp + fn) if self.dice else (tp + fp + fn)
        num = 2 * tp if self.dice else tp
        valid = denom > 0
        return float((num[valid] / denom[valid]).mean()) if valid.any() else float("nan")


class Dice(IoU):
    name = "dice"
    dice = True


class TopK(Metric):
    def __init__(self, k: int = 5) -> None:
        self.k = k
        self.name = f"top{k}"
        super().__init__()

    def reset(self) -> None:
        self.correct = 0
        self.total = 0

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        preds, targets = _flatten_cls(preds.detach(), targets.detach())
        k = min(self.k, preds.shape[1])
        top = preds.topk(k, dim=1).indices
        self.correct += int((top == targets.long().unsqueeze(1)).any(1).sum())
        self.total += targets.numel()

    def compute(self) -> float:
        return self.correct / self.total if self.total else float("nan")


class AUROC(Metric):
    name = "auroc"

    def reset(self) -> None:
        self.scores: list[torch.Tensor] = []
        self.targets: list[torch.Tensor] = []

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        self.scores.append(preds.detach().float().cpu())
        self.targets.append(targets.detach().cpu())

    def compute(self) -> float:
        if not self.scores:
            return float("nan")
        preds = torch.cat(self.scores)
        targets = torch.cat(self.targets)
        if targets.dtype.is_floating_point and targets.shape == preds.shape and preds.dim() == 2:
            vals = [binary_auroc(preds[:, c], targets[:, c] > 0.5) for c in range(preds.shape[1])]
        else:
            preds, targets = _flatten_cls(preds, targets.long())
            probs = to_scores(preds)
            if probs.shape[1] == 2:
                return binary_auroc(probs[:, 1], targets == 1)
            vals = [binary_auroc(probs[:, c], targets == c) for c in range(probs.shape[1])]
        vals = [v for v in vals if v == v]
        return sum(vals) / len(vals) if vals else float("nan")


class _Regression(Metric):
    higher_is_better = False

    def reset(self) -> None:
        self.n = 0
        self.se = 0.0
        self.ae = 0.0
        self.sum_t = 0.0
        self.sum_t2 = 0.0

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        p = preds.detach().double().reshape(-1)
        t = targets.detach().double().reshape(-1)
        if p.numel() != t.numel():
            p = p.reshape(targets.shape) if p.numel() == t.numel() else p[: t.numel()]
        d = p - t
        self.n += t.numel()
        self.se += float((d * d).sum())
        self.ae += float(d.abs().sum())
        self.sum_t += float(t.sum())
        self.sum_t2 += float((t * t).sum())


class MSE(_Regression):
    name = "mse"

    def compute(self) -> float:
        return self.se / self.n if self.n else float("nan")


class MAE(_Regression):
    name = "mae"

    def compute(self) -> float:
        return self.ae / self.n if self.n else float("nan")


class RMSE(_Regression):
    name = "rmse"

    def compute(self) -> float:
        return (self.se / self.n) ** 0.5 if self.n else float("nan")


class R2(_Regression):
    name = "r2"
    higher_is_better = True

    def compute(self) -> float:
        if not self.n:
            return float("nan")
        ss_tot = self.sum_t2 - self.sum_t**2 / self.n
        return 1 - self.se / ss_tot if ss_tot > 0 else float("nan")


class CallableMetric(Metric):
    """Wraps `fn(preds, targets) -> float`, averaged per batch weighted by batch size."""

    def __init__(self, fn: Callable, name: str | None = None) -> None:
        self.fn = fn
        self.name = name or getattr(fn, "__name__", "metric")
        super().__init__()

    def reset(self) -> None:
        self.total = 0.0
        self.n = 0

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        bs = preds.shape[0] if preds.dim() else 1
        v = self.fn(preds.detach(), targets.detach())
        self.total += float(v) * bs
        self.n += bs

    def compute(self) -> float:
        return self.total / self.n if self.n else float("nan")


METRICS: dict[str, Callable[[], Metric]] = {
    "acc": Accuracy,
    "accuracy": Accuracy,
    "top5": lambda: TopK(5),
    "top1": lambda: TopK(1),
    "precision": Precision,
    "recall": Recall,
    "f1": F1,
    "f1_macro": F1,
    "f1_micro": F1Micro,
    "mse": MSE,
    "mae": MAE,
    "rmse": RMSE,
    "r2": R2,
    "iou": IoU,
    "dice": Dice,
    "auroc": AUROC,
}

DEFAULT_METRICS = {
    "multiclass": ["acc", "f1"],
    "binary": ["acc", "f1", "auroc"],
    "multilabel": ["acc", "f1_micro"],
    "regression": ["mae", "rmse"],
    "segmentation": ["acc", "iou", "dice"],
}


def build_metric(m: Any) -> Metric:
    """Name, Metric instance, or callable → Metric."""
    if isinstance(m, Metric):
        return m
    if isinstance(m, str):
        key = m.lower()
        if key.startswith("top") and key[3:].isdigit():
            return TopK(int(key[3:]))
        if key not in METRICS:
            raise ValueError(f"unknown metric {m!r}; available: {sorted(METRICS)}")
        return METRICS[key]()
    if callable(m):
        return CallableMetric(m)
    raise TypeError(f"metric must be a name, Metric or callable, got {type(m).__name__}")


class MetricCollection:
    """A set of metrics updated together."""

    def __init__(self, metrics: list | None = None) -> None:
        self.metrics = [build_metric(m) for m in (metrics or [])]

    def reset(self) -> None:
        for m in self.metrics:
            m.reset()

    def update(self, preds: Any, targets: Any) -> None:
        if targets is None or not isinstance(preds, torch.Tensor):
            return
        for m in self.metrics:
            m.update(preds, targets)

    def compute(self) -> dict[str, float]:
        return {m.name: m.compute() for m in self.metrics}

    def __len__(self) -> int:
        return len(self.metrics)


def infer_task(outputs: Any, targets: Any) -> str:
    """Guess task from a batch's outputs and targets (SPEC §2.1)."""
    if not isinstance(outputs, torch.Tensor) or not isinstance(targets, torch.Tensor):
        return "unknown"
    if not targets.dtype.is_floating_point:
        if targets.dim() == 3 and outputs.dim() == 4:
            return "segmentation"
        return "multiclass"
    if targets.shape == outputs.shape:
        uniq = torch.unique(targets)
        if uniq.numel() <= 2 and bool(((uniq == 0) | (uniq == 1)).all()):
            return "binary" if targets.dim() == 1 or targets.shape[-1] == 1 else "multilabel"
    return "regression"


def accuracy(preds: torch.Tensor, targets: torch.Tensor) -> float:
    """One-shot accuracy for logits or labels."""
    m = Accuracy()
    m.update(preds, targets)
    return m.compute()
