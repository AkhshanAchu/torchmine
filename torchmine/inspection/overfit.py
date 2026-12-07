"""overfit_report: train/val gap and best epoch."""

from __future__ import annotations

from typing import Any

from torchmine import _console
from torchmine.inspection._common import Section


def overfit_report(history: Any, patience: int = 3, verbose: bool = True) -> Section:
    """Gap curve, epoch of minimal val loss, epochs since, and a verdict."""
    if isinstance(history, (str,)) or hasattr(history, "__fspath__"):
        from pathlib import Path

        from torchmine.train.history import History

        p = Path(history)
        history = History.from_csv(p / "history.csv" if p.is_dir() else p)
    rows = list(history)
    tk = "train_loss" if any("train_loss" in r for r in rows) else "loss"
    epochs = [r.get("epoch", i + 1) for i, r in enumerate(rows)]
    train = [r.get(tk) for r in rows]
    val = [r.get("val_loss") for r in rows]
    vpts = [(e, v) for e, v in zip(epochs, val) if isinstance(v, (int, float))]
    data: dict[str, Any] = {"epochs": len(rows)}
    if not vpts:
        sec = Section("Overfitting", data, ["no val_loss in history → pass val_dl to fit()"])
        _console.echo(str(sec), verbose=verbose)
        return sec
    gap = [
        (e, v - t)
        for e, t, v in zip(epochs, train, val)
        if isinstance(t, (int, float)) and isinstance(v, (int, float))
    ]
    best_e, best_v = min(vpts, key=lambda p: p[1])
    since = sum(1 for e, _ in vpts if e > best_e)
    data.update(
        {
            "best_epoch": best_e,
            "best_val_loss": best_v,
            "epochs_since_best": since,
            "final_gap": gap[-1][1] if gap else None,
            "gap": gap,
        }
    )
    tpts = [t for t in train if isinstance(t, (int, float))]
    train_falling = len(tpts) >= 2 and tpts[-1] < tpts[max(0, len(tpts) - 1 - since)]
    if since == 0:
        verdict = "val loss still improving at the last epoch → train longer"
    elif since >= patience and train_falling:
        verdict = (
            f"overfitting since epoch {best_e}: val loss rose for {since} epochs while "
            "train loss kept falling → use best.pt, early stopping, more augmentation/"
            "regularization"
        )
    elif since >= patience:
        verdict = f"plateau since epoch {best_e} ({since} epochs) → lower lr or stop earlier"
    else:
        verdict = f"best at epoch {best_e}, {since} epochs ago; no clear overfitting yet"
    if gap and gap[-1][1] < 0:
        verdict += " (val < train: dropout/augmentation at train time is normal)"
    data["verdict"] = verdict
    sec = Section("Overfitting", data, [verdict])
    _console.echo(str(sec), verbose=verbose)
    return sec
