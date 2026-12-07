"""Calibration: ECE/MCE, reliability diagram, temperature scaling."""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchmine import _console
from torchmine._optional import has
from torchmine.inspection._common import Section, collect
from torchmine.train.metrics import to_scores


def calibration_from_probs(probs: torch.Tensor, targets: torch.Tensor, n_bins: int = 15) -> dict:
    """ECE/MCE and per-bin stats from class probabilities (N,C) and labels (N,)."""
    conf, pred = probs.max(1)
    correct = (pred == targets.long()).double()
    conf = conf.double()
    edges = torch.linspace(0, 1, n_bins + 1, dtype=torch.float64)
    acc_b, conf_b, cnt_b = [], [], []
    ece, mce, n = 0.0, 0.0, max(1, conf.numel())
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf > lo) & (conf <= hi) if i else (conf >= lo) & (conf <= hi)
        c = int(m.sum())
        cnt_b.append(c)
        if c:
            a, cf = float(correct[m].mean()), float(conf[m].mean())
            acc_b.append(a)
            conf_b.append(cf)
            gap = abs(a - cf)
            ece += gap * c / n
            mce = max(mce, gap)
        else:
            acc_b.append(0.0)
            conf_b.append(float((lo + hi) / 2))
    return {
        "ece": ece,
        "mce": mce,
        "accuracy": float(correct.mean()) if conf.numel() else 0.0,
        "mean_confidence": float(conf.mean()) if conf.numel() else 0.0,
        "bins": {"edges": edges.tolist(), "accuracy": acc_b, "confidence": conf_b, "count": cnt_b},
    }


def calibration(
    model: nn.Module,
    dl: Any = None,
    n_bins: int = 15,
    device: str = "auto",
    batch_fn: Callable | None = None,
    max_batches: int | None = None,
    logits: torch.Tensor | None = None,
    targets: torch.Tensor | None = None,
    plots: bool = True,
    verbose: bool = True,
) -> Section:
    """ECE, MCE and a reliability diagram for a classifier."""
    if logits is None:
        out = collect(model, dl, device, batch_fn, max_batches)
        logits, targets = out["logits"], out["targets"]
    probs = to_scores(logits)
    res = calibration_from_probs(probs, targets, n_bins)
    gap = res["mean_confidence"] - res["accuracy"]
    notes = []
    if res["ece"] > 0.05:
        kind = "over-confident" if gap > 0 else "under-confident"
        notes.append(
            f"ECE {res['ece']:.3f}: model is {kind} → try temperature_scale(model, "
            "val_dl), label smoothing, or mixup"
        )
    else:
        notes.append(f"well calibrated (ECE {res['ece']:.3f} ≤ 0.05)")
    sec = Section("Calibration", res, notes)
    if plots and has("matplotlib"):
        from torchmine.viz.plots import plot_reliability

        sec.figures["reliability"] = plot_reliability(res["bins"], res["ece"])
    _console.echo(str(sec), verbose=verbose)
    return sec


def temperature_scale(
    model: nn.Module,
    val_dl: Any = None,
    device: str = "auto",
    batch_fn: Callable | None = None,
    max_iter: int = 100,
    logits: torch.Tensor | None = None,
    targets: torch.Tensor | None = None,
) -> float:
    """Fit T minimizing NLL of logits/T on validation data. Does not modify the model."""
    if logits is None:
        out = collect(model, val_dl, device, batch_fn)
        logits, targets = out["logits"], out["targets"]
    logits = logits.float()
    if logits.dim() == 1 or logits.shape[1] == 1:
        logits = torch.stack([torch.zeros_like(logits.reshape(-1)), logits.reshape(-1)], 1)
    targets = targets.long().reshape(-1)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), targets)
        loss.backward()
        return loss

    with torch.enable_grad():
        opt.step(closure)
    return float(log_t.exp())
