"""compare: table and overlaid curves across runs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from torchmine import _console
from torchmine._optional import has
from torchmine.train.history import History, infer_mode


def _runs(src: Any) -> list[Path]:
    if isinstance(src, (list, tuple)):
        return [Path(p) for p in src]
    root = Path(src)
    if (root / "history.csv").exists():
        return [root]
    return sorted(p for p in root.iterdir() if p.is_dir() and (p / "history.csv").exists())


def _hparams(run: Path) -> dict:
    try:
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    hp: dict[str, Any] = {"model": cfg.get("model")}
    tr = cfg.get("trainer") or {}
    for k in ("batch_size", "amp", "grad_accum", "grad_clip", "scheduler", "ema", "seed"):
        if k in tr:
            hp[k] = tr[k]
    opt = cfg.get("optimizer") or {}
    hp["optimizer"] = opt.get("class")
    groups = opt.get("param_groups") or [{}]
    for k in ("lr", "initial_lr", "weight_decay", "momentum"):
        if k in groups[0]:
            hp[k] = groups[0][k]
    return hp


def compare(
    runs_root_or_list: Any,
    metrics: list[str] | None = None,
    save: str | os.PathLike | None = None,
    verbose: bool = True,
) -> list[dict]:
    """Best metrics, epochs, time and differing hyperparameters per run; saves overlay plots."""
    runs = _runs(runs_root_or_list)
    if not runs:
        raise FileNotFoundError(f"no run folders with history.csv in {runs_root_or_list}")
    hists = {r.name: History.from_csv(r / "history.csv") for r in runs}
    keys: list[str] = []
    for h in hists.values():
        for k in h.keys:
            if k not in keys:
                keys.append(k)
    if metrics is None:
        metrics = [k for k in keys if k.startswith("val_")] or [
            k for k in keys if k.startswith("train_")
        ]
    hps = {r.name: _hparams(r) for r in runs}
    all_hp = sorted({k for hp in hps.values() for k in hp})
    differ = [k for k in all_hp if len({json.dumps(hps[r].get(k), default=str) for r in hps}) > 1]
    rows = []
    for r in runs:
        h = hists[r.name]
        row: dict[str, Any] = {
            "run": r.name,
            "epochs": len(h),
            "time_min": sum(x.get("time", 0) or 0 for x in h) / 60,
        }
        for m in metrics:
            b = h.best(m)
            row[f"best_{m}"] = b[m] if b else None
        for k in differ:
            row[k] = hps[r.name].get(k)
        rows.append(row)
    if metrics:
        m0 = metrics[0]
        mode = infer_mode(m0)
        rows.sort(
            key=lambda x: (
                x[f"best_{m0}"] is None,
                (x[f"best_{m0}"] or 0) * (1 if mode == "min" else -1),
            )
        )
    _console.echo(_console.table(rows, title=f"Compared {len(runs)} runs"), verbose=verbose)
    if has("matplotlib") and metrics:
        from torchmine.viz.plots import plot_compare

        out_dir = (
            Path(save)
            if save
            else (
                Path(runs_root_or_list)
                if not isinstance(runs_root_or_list, (list, tuple))
                else None
            )
        )
        for m in metrics[:4]:
            fig = plot_compare({n: list(h) for n, h in hists.items()}, m)
            if out_dir is not None:
                out_dir.mkdir(parents=True, exist_ok=True)
                fig.savefig(out_dir / f"compare_{m}.png", dpi=110)
    return rows
