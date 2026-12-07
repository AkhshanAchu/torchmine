"""Per-epoch history."""

from __future__ import annotations

import csv
import io
import math
import os
from pathlib import Path
from typing import Any

LOWER_IS_BETTER = ("loss", "mse", "mae", "rmse", "ece", "error", "perplexity")


def infer_mode(monitor: str) -> str:
    """Return "min" for loss-like names, else "max"."""
    return "min" if any(s in monitor.lower() for s in LOWER_IS_BETTER) else "max"


def is_better(value: float, best: float | None, mode: str, min_delta: float = 0.0) -> bool:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    if best is None:
        return True
    return value < best - min_delta if mode == "min" else value > best + min_delta


class History(list):
    """A list of per-epoch dicts."""

    def column(self, key: str) -> list:
        return [row.get(key) for row in self]

    @property
    def keys(self) -> list[str]:
        seen: dict[str, None] = {}
        for row in self:
            for k in row:
                seen.setdefault(k, None)
        return list(seen)

    def best(self, monitor: str = "val_loss", mode: str = "auto") -> dict | None:
        """Row with the best `monitor` value."""
        mode = infer_mode(monitor) if mode == "auto" else mode
        best_row, best_val = None, None
        for row in self:
            v = row.get(monitor)
            if v is not None and is_better(v, best_val, mode):
                best_row, best_val = row, v
        return best_row

    def to_csv(self, path: str | os.PathLike | None = None) -> str:
        """Return CSV text; also write it to `path` if given."""
        buf = io.StringIO()
        keys = self.keys
        w = csv.DictWriter(buf, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        for row in self:
            w.writerow({k: row.get(k, "") for k in keys})
        text = buf.getvalue()
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_csv(cls, path: str | os.PathLike) -> History:
        h = cls()
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                h.append({k: _parse(v) for k, v in row.items() if v != ""})
        return h

    def plot(self, save: str | os.PathLike | None = None) -> Any:
        """Loss/metric curves as a matplotlib Figure."""
        from torchmine.viz.plots import plot_history

        return plot_history(self, save=save)


def _parse(v: str) -> Any:
    try:
        f = float(v)
    except ValueError:
        return v
    return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() else f
