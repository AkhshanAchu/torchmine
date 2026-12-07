"""evaluate: confusion matrix, per-class metrics, PR/ROC curves, worst samples."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchmine import _console
from torchmine.inspection._common import collect
from torchmine.train.metrics import (
    binary_auroc,
    confusion_matrix,
    infer_task,
    precision_recall_f1,
    to_scores,
)


def pr_curve(scores: torch.Tensor, labels: torch.Tensor) -> tuple[list, list, float]:
    """(recall, precision, average precision) for binary labels."""
    order = scores.double().argsort(descending=True)
    y = labels.reshape(-1)[order].double()
    tp = y.cumsum(0)
    fp = (1 - y).cumsum(0)
    p_total = float(y.sum())
    if p_total == 0:
        return [0.0, 1.0], [1.0, 0.0], float("nan")
    precision = tp / (tp + fp)
    recall = tp / p_total
    ap = float(((recall - torch.cat([recall.new_zeros(1), recall[:-1]])) * precision).sum())
    return [0.0, *recall.tolist()], [1.0, *precision.tolist()], ap


def roc_curve(scores: torch.Tensor, labels: torch.Tensor) -> tuple[list, list, float]:
    """(fpr, tpr, AUROC) for binary labels."""
    order = scores.double().argsort(descending=True)
    y = labels.reshape(-1)[order].double()
    p, n = float(y.sum()), float((1 - y).sum())
    if p == 0 or n == 0:
        return [0.0, 1.0], [0.0, 1.0], float("nan")
    tpr = (y.cumsum(0) / p).tolist()
    fpr = ((1 - y).cumsum(0) / n).tolist()
    return [0.0, *fpr], [0.0, *tpr], binary_auroc(scores, labels)


@dataclass
class EvalResult:
    task: str
    logits: torch.Tensor
    targets: torch.Tensor | None
    losses: torch.Tensor | None
    metrics: dict = field(default_factory=dict)
    confusion: torch.Tensor | None = None
    per_class: list[dict] = field(default_factory=list)
    pr: dict = field(default_factory=dict)
    roc: dict = field(default_factory=dict)
    classes: list | None = None

    def worst(self, k: int = 10) -> list[dict]:
        """k samples with the highest loss (indices in loader order; use shuffle=False)."""
        if self.losses is None:
            return []
        vals, idx = self.losses.topk(min(k, self.losses.numel()))
        out = []
        for v, i in zip(vals.tolist(), idx.tolist()):
            row = {"index": i, "loss": v}
            if self.task in ("multiclass", "binary") and self.logits.dim() == 2:
                row["pred"] = (
                    int(self.logits[i].argmax())
                    if self.logits.shape[1] > 1
                    else int(self.logits[i, 0] > 0)
                )
                row["target"] = int(self.targets[i])
            out.append(row)
        return out

    def plot_confusion(self, save: str | os.PathLike | None = None, normalize: bool = True):
        from torchmine.viz.plots import plot_confusion

        return plot_confusion(self.confusion, self.classes, normalize, save)

    def plot_pr(self, save: str | os.PathLike | None = None):
        from torchmine.viz.plots import plot_pr

        return plot_pr(self.pr, save)

    def plot_roc(self, save: str | os.PathLike | None = None):
        from torchmine.viz.plots import plot_roc

        return plot_roc(self.roc, save)

    def to_dict(self) -> dict:
        from torchmine.utils.run_dir import to_jsonable

        return to_jsonable(
            {
                "task": self.task,
                "metrics": self.metrics,
                "per_class": self.per_class,
                "confusion": self.confusion.tolist() if self.confusion is not None else None,
                "worst": self.worst(10),
            }
        )

    def __str__(self) -> str:
        lines = [f"== Evaluation ({self.task}) =="]
        lines += [f"{k}: {v:.4f}" for k, v in self.metrics.items() if isinstance(v, float)]
        if self.per_class:
            lines.append(_console.table(self.per_class[:50]))
        return "\n".join(lines)

    __repr__ = __str__


def evaluate(
    model: nn.Module,
    dl: Any = None,
    num_classes: int | None = None,
    task: str = "auto",
    classes: list | None = None,
    device: str = "auto",
    batch_fn: Callable | None = None,
    max_batches: int | None = None,
    logits: torch.Tensor | None = None,
    targets: torch.Tensor | None = None,
    verbose: bool = True,
) -> EvalResult:
    """Predictions vs targets: confusion matrix, per-class P/R/F1, PR/ROC, worst samples."""
    if logits is None:
        out = collect(model, dl, device, batch_fn, max_batches)
        logits, targets = out["logits"], out["targets"]
    classes = classes or getattr(getattr(dl, "dataset", None), "classes", None)
    if task == "auto":
        task = infer_task(logits, targets) if targets is not None else "unknown"
    res = EvalResult(task, logits, targets, None, classes=classes)
    if targets is None:
        return res
    if task in ("multiclass", "binary") and logits.dim() == 2 and not targets.is_floating_point():
        valid = targets >= 0
        lg, tg = logits[valid], targets[valid].long()
        if lg.shape[1] == 1:
            res.losses = F.binary_cross_entropy_with_logits(lg[:, 0], tg.float(), reduction="none")
        else:
            res.losses = F.cross_entropy(lg, tg, reduction="none")
        cm = confusion_matrix(lg, tg, num_classes)
        res.confusion = cm
        stats = precision_recall_f1(cm)
        n = cm.shape[0]
        names = classes if classes and len(classes) >= n else [str(i) for i in range(n)]
        res.per_class = [
            {
                "class": names[i],
                "precision": float(stats["precision"][i]),
                "recall": float(stats["recall"][i]),
                "f1": float(stats["f1"][i]),
                "support": int(stats["support"][i]),
            }
            for i in range(n)
        ]
        present = stats["support"] > 0
        res.metrics = {
            "acc": float(cm.diag().sum() / cm.sum().clamp(min=1)),
            "f1_macro": float(stats["f1"][present].mean()),
            "precision_macro": float(stats["precision"][present].mean()),
            "recall_macro": float(stats["recall"][present].mean()),
        }
        probs = to_scores(lg)
        targets_cls = range(1, 2) if probs.shape[1] == 2 else range(probs.shape[1])
        for c in list(targets_cls)[:20]:
            lab = (tg == c).long()
            name = names[c] if c < len(names) else str(c)
            res.pr[name] = pr_curve(probs[:, c], lab)
            res.roc[name] = roc_curve(probs[:, c], lab)
        aucs = [v[2] for v in res.roc.values() if v[2] == v[2]]
        if aucs:
            res.metrics["auroc"] = sum(aucs) / len(aucs)
    elif task == "multilabel":
        t = targets.float()
        res.losses = F.binary_cross_entropy_with_logits(logits, t, reduction="none").mean(1)
        pred = (logits > 0).float()
        res.metrics = {"acc": float((pred == t).float().mean())}
        for c in range(min(20, logits.shape[1])):
            name = classes[c] if classes and c < len(classes) else str(c)
            res.pr[name] = pr_curve(torch.sigmoid(logits[:, c]), t[:, c])
            res.roc[name] = roc_curve(torch.sigmoid(logits[:, c]), t[:, c])
    elif task == "regression":
        p = logits.reshape(targets.shape).float() if logits.numel() == targets.numel() else logits
        d = (p - targets.float()).reshape(targets.shape[0], -1)
        res.losses = (d**2).mean(1)
        mse = float((d**2).mean())
        var = float(targets.float().var())
        res.metrics = {
            "mse": mse,
            "rmse": mse**0.5,
            "mae": float(d.abs().mean()),
            "r2": 1 - mse / var if var > 0 else float("nan"),
        }
    elif task == "segmentation":
        cm = confusion_matrix(logits, targets, num_classes)
        res.confusion = cm
        tp = cm.diag().double()
        iou = tp / (cm.sum(0) + cm.sum(1) - tp).double().clamp(min=1)
        res.metrics = {
            "pixel_acc": float(tp.sum() / cm.sum().clamp(min=1)),
            "miou": float(iou.mean()),
        }
        res.losses = (
            F.cross_entropy(logits, targets.long(), reduction="none", ignore_index=-100)
            .flatten(1)
            .mean(1)
        )
    _console.echo(str(res), verbose=verbose)
    return res
