"""Matplotlib figures. Every function returns a Figure and accepts `save=path`."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from torchmine._optional import require

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ_BLUE = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
GOOD = "#0aac23"
CRITICAL = "#dc3c3d"
FONT = ["system-ui", "Segoe UI", "DejaVu Sans", "sans-serif"]


def _figure(w: float = 6.4, h: float = 4.0, nrows: int = 1, ncols: int = 1) -> tuple[Any, Any]:
    require("matplotlib", "plots")
    from matplotlib.figure import Figure

    fig = Figure(figsize=(w, h), dpi=100, facecolor="#ffffff", layout="constrained")
    axes = fig.subplots(nrows, ncols, squeeze=False)
    for ax in axes.flat:
        _style(ax)
    return fig, (axes[0, 0] if nrows == ncols == 1 else axes)


def _style(ax: Any) -> None:
    ax.set_facecolor("#ffffff")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.title.set_color(INK)
    ax.title.set_fontsize(10)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    ax.xaxis.label.set_fontsize(9)
    ax.yaxis.label.set_fontsize(9)


def _legend(ax: Any) -> None:
    handles, _ = ax.get_legend_handles_labels()
    if len(handles) >= 2:
        leg = ax.legend(frameon=False, fontsize=8, labelcolor=INK_2)
        leg.set_zorder(5)


def _save(fig: Any, save: str | os.PathLike | None) -> Any:
    if save is not None:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=110, facecolor=fig.get_facecolor())
    return fig


def _cmap(colors: list[str] = SEQ_BLUE) -> Any:
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("tm_seq", colors)


def plot_history(
    history: list[dict], keys: list[str] | None = None, save: str | os.PathLike | None = None
) -> Any:
    """Loss curves (left) and metric curves (right), train solid vs val dashed."""
    epochs = [r.get("epoch", i + 1) for i, r in enumerate(history)]
    all_keys: list[str] = []
    for r in history:
        for k in r:
            if (
                k not in all_keys
                and k not in ("epoch", "time", "lr")
                and isinstance(r[k], (int, float))
            ):
                all_keys.append(k)
    keys = keys or all_keys
    base = []
    for k in keys:
        b = k.split("_", 1)[1] if k.startswith(("train_", "val_", "test_")) else k
        if b not in base:
            base.append(b)
    losses = [b for b in base if "loss" in b]
    metrics = [b for b in base if "loss" not in b][:4]
    ncols = 2 if metrics else 1
    fig, axes = _figure(10 if metrics else 6.4, 3.6, 1, ncols)
    axes = list(axes.flat) if ncols > 1 else [axes]

    def draw(ax, names, title):
        for i, b in enumerate(names):
            c = SERIES[i % len(SERIES)]
            for prefix, ls in (("train_", "-"), ("val_", "--"), ("", "-")):
                k = prefix + b
                if k not in keys:
                    continue
                ys = [r.get(k) for r in history]
                pts = [
                    (e, y)
                    for e, y in zip(epochs, ys)
                    if isinstance(y, (int, float)) and math.isfinite(y)
                ]
                if pts:
                    ax.plot(*zip(*pts), ls, color=c, lw=2, marker="o", ms=3, label=k)
        ax.set_title(title)
        ax.set_xlabel("epoch")
        _legend(ax)

    draw(axes[0], losses or base[:1], "Loss")
    if metrics:
        draw(axes[1], metrics, "Metrics")
    return _save(fig, save)


def plot_lr_curve(lrs: list[list[float]], save: str | os.PathLike | None = None) -> Any:
    """LR per step, one line per param group."""
    fig, ax = _figure()
    arr = np.asarray(lrs, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    for g in range(arr.shape[1]):
        ax.plot(
            arr[:, g],
            color=SERIES[g % len(SERIES)],
            lw=2,
            label=f"group {g}" if arr.shape[1] > 1 else None,
        )
    ax.set_title("Learning-rate schedule")
    ax.set_xlabel("step")
    ax.set_ylabel("lr")
    _legend(ax)
    return _save(fig, save)


def plot_lr(
    scheduler_or_factory: Any, steps: int, save: str | os.PathLike | None = None, lr: float = 1e-3
) -> Any:
    from torchmine.train.schedulers import plot_lr as _plot_lr

    return _plot_lr(scheduler_or_factory, steps, save, lr)


def plot_lr_find(result: Any, save: str | os.PathLike | None = None) -> Any:
    """Smoothed loss vs LR (log x), suggestion marked."""
    fig, ax = _figure()
    ax.plot(result.lrs, result.losses, color=SERIES[0], lw=2)
    ax.set_xscale("log")
    if result.suggestion:
        ax.axvline(result.suggestion, color=INK_2, lw=1, ls="--")
        ax.annotate(
            f"suggested {result.suggestion:.1e}",
            (result.suggestion, ax.get_ylim()[1]),
            xytext=(4, -12),
            textcoords="offset points",
            fontsize=8,
            color=INK,
        )
    ax.set_title("LR finder")
    ax.set_xlabel("learning rate")
    ax.set_ylabel("smoothed loss")
    return _save(fig, save)


def plot_confusion(
    cm: Any,
    classes: list[str] | None = None,
    normalize: bool = True,
    save: str | os.PathLike | None = None,
) -> Any:
    """Confusion matrix heatmap (rows = true, normalized per row by default)."""
    cm = np.asarray(cm.cpu() if hasattr(cm, "cpu") else cm, dtype=float)
    n = cm.shape[0]
    show = cm / np.clip(cm.sum(1, keepdims=True), 1, None) if normalize else cm
    size = max(4.0, min(12.0, 0.45 * n + 2.5))
    fig, ax = _figure(size, size * 0.9)
    ax.grid(False)
    im = ax.imshow(show, cmap=_cmap(), vmin=0, vmax=1 if normalize else None)
    labels = classes if classes and len(classes) == n else [str(i) for i in range(n)]
    if n <= 30:
        ax.set_xticks(
            range(n), labels, rotation=45 if n > 6 else 0, ha="right" if n > 6 else "center"
        )
        ax.set_yticks(range(n), labels)
    if n <= 15:
        for i in range(n):
            for j in range(n):
                v = show[i, j]
                ax.text(
                    j,
                    i,
                    f"{v:.2f}" if normalize else f"{int(cm[i, j])}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="#ffffff" if v > 0.55 * (show.max() or 1) else INK,
                )
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix" + (" (row-normalized)" if normalize else ""))
    fig.colorbar(im, ax=ax, shrink=0.75).outline.set_visible(False)
    return _save(fig, save)


def plot_class_counts(counts: dict, save: str | os.PathLike | None = None) -> Any:
    """Horizontal bar chart of samples per class."""
    items = list(counts.items())[:60]
    fig, ax = _figure(6.4, max(2.5, 0.22 * len(items) + 1))
    names = [str(k) for k, _ in items][::-1]
    vals = [v for _, v in items][::-1]
    ax.barh(names, vals, color=SERIES[0], height=0.7, edgecolor="#ffffff", linewidth=2)
    ax.grid(axis="y", visible=False)
    for y, v in enumerate(vals):
        ax.text(v, y, f" {v}", va="center", fontsize=7, color=INK_2)
    ax.set_title("Samples per class")
    ax.set_xlabel("count")
    return _save(fig, save)


def _curve_fig(curves: dict, xlabel: str, ylabel: str, title: str, diag: bool, save: Any) -> Any:
    fig, ax = _figure(5, 4.4)
    for i, (name, (x, y, score)) in enumerate(list(curves.items())[:8]):
        ax.plot(x, y, color=SERIES[i], lw=2, label=f"{name} ({score:.3f})")
    if diag:
        ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK_2)
    return _save(fig, save)


def plot_pr(curves: dict, save: str | os.PathLike | None = None) -> Any:
    """Precision-recall curves: {name: (recall, precision, average_precision)}."""
    return _curve_fig(curves, "recall", "precision", "Precision–recall", False, save)


def plot_roc(curves: dict, save: str | os.PathLike | None = None) -> Any:
    """ROC curves: {name: (fpr, tpr, auc)}."""
    return _curve_fig(curves, "false positive rate", "true positive rate", "ROC", True, save)


def plot_reliability(
    bins: dict, ece: float | None = None, save: str | os.PathLike | None = None
) -> Any:
    """Reliability diagram: accuracy vs confidence per bin, with the ideal diagonal."""
    fig, ax = _figure(4.8, 4.4)
    conf = np.asarray(bins["confidence"], dtype=float)
    acc = np.asarray(bins["accuracy"], dtype=float)
    counts = np.asarray(bins["count"], dtype=float)
    edges = np.asarray(bins["edges"], dtype=float)
    width = np.diff(edges)
    keep = counts > 0
    ax.bar(
        edges[:-1][keep],
        acc[keep],
        width=width[keep],
        align="edge",
        color=SERIES[0],
        edgecolor="#ffffff",
        linewidth=2,
        label="accuracy",
    )
    ax.plot([0, 1], [0, 1], color=INK_2, lw=1, ls="--", label="perfect calibration")
    ax.plot(conf[keep], acc[keep], "o", color=SERIES[1], ms=4, label="bin mean confidence")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("confidence")
    ax.set_ylabel("accuracy")
    ax.set_title("Reliability" + (f" (ECE {ece:.3f})" if ece is not None else ""))
    _legend(ax)
    return _save(fig, save)


def plot_grad_flow(named_grads: dict, save: str | os.PathLike | None = None) -> Any:
    """Mean and max |grad| per layer: {name: (mean_abs, max_abs)}."""
    names = list(named_grads)
    mean = [v[0] for v in named_grads.values()]
    mx = [v[1] for v in named_grads.values()]
    fig, ax = _figure(max(6.4, 0.3 * len(names) + 2), 4)
    x = np.arange(len(names))
    ax.bar(x, mx, color=SERIES[0], width=0.8, label="max |grad|", edgecolor="#ffffff", linewidth=2)
    ax.bar(x, mean, color=SERIES[1], width=0.4, label="mean |grad|")
    ax.set_yscale("log")
    ax.set_xticks(x, names, rotation=90, fontsize=7)
    ax.set_title("Gradient flow")
    _legend(ax)
    return _save(fig, save)


def plot_weight_change(rows: list[dict], save: str | os.PathLike | None = None) -> Any:
    """Relative change ‖w − w0‖/‖w0‖ per parameter tensor (log scale), 1e-3 guide."""
    rows = [r for r in rows if r.get("rel_change") is not None]
    names = [r["name"] for r in rows]
    vals = [max(r["rel_change"], 1e-12) for r in rows]
    fig, ax = _figure(6.4, max(2.5, 0.22 * len(names) + 1))
    ax.barh(names[::-1], vals[::-1], color=SERIES[0], height=0.7, edgecolor="#ffffff", linewidth=2)
    ax.set_xscale("log")
    ax.axvline(1e-3, color=INK_2, lw=1, ls="--")
    ax.annotate(
        "barely learned below 1e-3",
        (1e-3, len(names) - 0.5),
        xytext=(4, 0),
        textcoords="offset points",
        fontsize=7,
        color=INK_2,
    )
    ax.grid(axis="y", visible=False)
    ax.set_title("Weight change from init")
    ax.set_xlabel("relative change")
    return _save(fig, save)


def plot_spectral(rows: list[dict], save: str | os.PathLike | None = None) -> Any:
    """Heavy-tail alpha per layer with the ~2–6 heuristic band shaded."""
    rows = [r for r in rows if r.get("alpha") is not None]
    names = [r["name"] for r in rows]
    vals = [r["alpha"] for r in rows]
    fig, ax = _figure(max(6.4, 0.3 * len(names) + 2), 3.6)
    ax.axhspan(2, 6, color=GRID, zorder=0)
    ax.plot(range(len(vals)), vals, "o-", color=SERIES[0], lw=2, ms=6)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    ax.set_ylabel("alpha (heuristic)")
    ax.set_title("Spectral alpha per layer (band 2–6 ≈ well-trained)")
    return _save(fig, save)


def _to_display(img: Any) -> np.ndarray:
    a = img.detach().float().cpu().numpy() if hasattr(img, "detach") else np.asarray(img, float)
    if a.ndim == 3 and a.shape[0] in (1, 3, 4):
        a = np.transpose(a, (1, 2, 0))
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[:, :, 0]
    lo, hi = float(a.min()), float(a.max())
    if hi > 1.0 or lo < 0.0:
        a = (a - lo) / (hi - lo + 1e-12)
    return np.clip(a, 0, 1)


def image_grid(
    images: Any,
    labels: Any = None,
    preds: Any = None,
    classes: list | None = None,
    ncols: int | None = None,
    save: str | os.PathLike | None = None,
) -> Any:
    """Grid of images titled with label (and prediction; wrong ones red with ✗)."""
    n = len(images)
    ncols = ncols or min(8, max(1, int(math.ceil(math.sqrt(n)))))
    nrows = int(math.ceil(n / ncols))
    fig, axes = _figure(1.6 * ncols, 1.8 * nrows, nrows, ncols)

    def name(i: Any) -> str:
        i = int(i)
        return str(classes[i]) if classes and 0 <= i < len(classes) else str(i)

    for k, ax in enumerate(np.asarray(axes).flat):
        ax.axis("off")
        if k >= n:
            continue
        a = _to_display(images[k])
        ax.imshow(a, cmap="gray" if a.ndim == 2 else None)
        if labels is not None and preds is not None:
            ok = int(labels[k]) == int(preds[k])
            title = f"{name(preds[k])}" if ok else f"✗ {name(preds[k])} (true {name(labels[k])})"
            ax.set_title(title, fontsize=7, color=INK if ok else CRITICAL)
        elif labels is not None:
            ax.set_title(name(labels[k]), fontsize=7, color=INK)
    return _save(fig, save)


def plot_compare(runs: dict, metric: str, save: str | os.PathLike | None = None) -> Any:
    """Overlay one metric across runs: {run_name: history_rows}."""
    fig, ax = _figure()
    for i, (name, hist) in enumerate(list(runs.items())[:8]):
        pts = [
            (r.get("epoch", j + 1), r[metric])
            for j, r in enumerate(hist)
            if isinstance(r.get(metric), (int, float))
        ]
        if pts:
            ax.plot(*zip(*pts), color=SERIES[i], lw=2, marker="o", ms=3, label=name)
    ax.set_title(metric)
    ax.set_xlabel("epoch")
    _legend(ax)
    return _save(fig, save)


def fig_to_base64(fig: Any) -> str:
    import base64
    import io

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, facecolor=fig.get_facecolor())
    return base64.b64encode(buf.getvalue()).decode()
