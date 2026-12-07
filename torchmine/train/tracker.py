"""Tracker: dashboard, history and logging for plain training loops."""

from __future__ import annotations

import os
import time
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import torch

from torchmine.train.history import History
from torchmine.train.loggers import build_loggers
from torchmine.viz.dashboard import make_dashboard


def _scalar(v: Any) -> Any:
    if isinstance(v, torch.Tensor):
        return v.detach().float().mean().item()
    return v


class Tracker:
    """Use inside your own loop: `for epoch in t.epochs(): for b in t.steps(dl): ... t.log(...)`."""

    def __init__(
        self,
        epochs: int,
        steps_per_epoch: int | None = None,
        run_dir: str | os.PathLike | None = None,
        logger: Any = ("csv",),
        dashboard: Any = "auto",
    ) -> None:
        self.n_epochs = epochs
        self.steps_per_epoch = steps_per_epoch
        self.run_dir = Path(run_dir) if run_dir is not None else None
        if self.run_dir is not None:
            self.run_dir.mkdir(parents=True, exist_ok=True)
        self.loggers = build_loggers(logger, self.run_dir)
        self.dashboard = make_dashboard(dashboard)
        self.history = History()
        self.epoch = 0
        self.global_step = 0
        self._sums: dict[str, float] = defaultdict(float)
        self._counts: dict[str, int] = defaultdict(int)
        self._last: dict[str, Any] = {}
        self._t0 = time.time()
        self._started = False
        self._ended = False

    def epochs(self) -> Iterator[int]:
        """Yield epoch indices; closes the dashboard at the end."""
        try:
            for e in range(self.epoch, self.n_epochs):
                self._start_epoch(e)
                yield e
                if not self._ended:
                    self.end_epoch()
        finally:
            self.close()

    def _start_epoch(self, e: int) -> None:
        if not self._started:
            self.dashboard.start(self.n_epochs, self.steps_per_epoch, e)
            self._started = True
        self.epoch = e
        self._ended = False
        self._sums.clear()
        self._counts.clear()
        self._t0 = time.time()
        self.dashboard.epoch_start(e)

    def steps(self, iterable: Iterable) -> Iterator:
        """Wrap an iterable (usually a DataLoader) with progress updates."""
        if self.steps_per_epoch is None and hasattr(iterable, "__len__"):
            self.steps_per_epoch = len(iterable)
            self.dashboard.steps_per_epoch = self.steps_per_epoch
        if not self._started:
            self._start_epoch(self.epoch)
        for item in iterable:
            yield item
            self.global_step += 1
            self.dashboard.step(1, **self._running())

    def _running(self) -> dict:
        out = {k: self._sums[k] / self._counts[k] for k in self._sums if self._counts[k]}
        if "lr" in self._last:
            out["lr"] = self._last["lr"]
        return out

    def log(self, **scalars: Any) -> None:
        """Log step scalars; tensors become floats; a running mean per epoch is kept."""
        vals = {k: _scalar(v) for k, v in scalars.items()}
        for k, v in vals.items():
            if isinstance(v, (int, float)):
                self._sums[k] += v
                self._counts[k] += 1
                self._last[k] = v
        self.loggers.log_scalars({f"step/{k}": v for k, v in vals.items()}, self.global_step)

    def end_epoch(self, **scalars: Any) -> dict:
        """Close the epoch: write a history row with epoch means plus `scalars`."""
        row: dict[str, Any] = {"epoch": self.epoch + 1}
        for k in self._sums:
            row[k] = self._last[k] if k == "lr" else self._sums[k] / max(1, self._counts[k])
        row.update({k: _scalar(v) for k, v in scalars.items()})
        row["time"] = time.time() - self._t0
        self.history.append(row)
        self.dashboard.epoch_end(row)
        self.loggers.log_scalars(
            {f"epoch/{k}": v for k, v in row.items() if k != "epoch"}, self.epoch + 1
        )
        if self.run_dir is not None:
            self.history.to_csv(self.run_dir / "history.csv")
        self._ended = True
        return row

    def close(self) -> None:
        self.dashboard.close()
        self.loggers.close()
