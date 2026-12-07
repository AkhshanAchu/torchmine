"""Logger interface: csv, tensorboard, wandb."""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any

import torch

from torchmine import _console
from torchmine._optional import has


class Logger:
    """No-op base logger."""

    def log_scalars(self, scalars: dict, step: int) -> None: ...
    def log_histogram(self, name: str, tensor: torch.Tensor, step: int) -> None: ...
    def log_image(self, name: str, img: Any, step: int) -> None: ...
    def log_figure(self, name: str, fig: Any, step: int) -> None: ...
    def log_hparams(self, hparams: dict, metrics: dict) -> None: ...
    def log_embedding(
        self,
        mat: torch.Tensor,
        metadata: Any = None,
        label_img: Any = None,
        tag: str = "default",
        step: int = 0,
    ) -> None: ...
    def close(self) -> None: ...


class CSVLogger(Logger):
    """Step scalars in long format (`step,key,value`) to `steps.csv`."""

    def __init__(self, run_dir: str | os.PathLike) -> None:
        self.path = Path(run_dir) / "steps.csv"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists()
        self._f = open(self.path, "a", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        if new:
            self._w.writerow(["step", "key", "value"])

    def log_scalars(self, scalars: dict, step: int) -> None:
        for k, v in scalars.items():
            if isinstance(v, torch.Tensor):
                v = v.item()
            if isinstance(v, (int, float)):
                self._w.writerow([step, k, v])
        self._f.flush()

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()


class WandbLogger(Logger):
    def __init__(self, run_dir: str | os.PathLike, config: dict | None = None) -> None:
        import wandb

        self.wandb = wandb
        self.run = wandb.init(dir=str(run_dir), config=config or {}, reinit=True)

    def log_scalars(self, scalars: dict, step: int) -> None:
        self.run.log(
            {k: (v.item() if isinstance(v, torch.Tensor) else v) for k, v in scalars.items()},
            step=step,
        )

    def log_figure(self, name: str, fig: Any, step: int) -> None:
        self.run.log({name: self.wandb.Image(fig)}, step=step)

    def log_hparams(self, hparams: dict, metrics: dict) -> None:
        self.run.summary.update(metrics)

    def close(self) -> None:
        self.run.finish()


class MultiLogger(Logger):
    def __init__(self, loggers: list[Logger]) -> None:
        self.loggers = loggers

    def _each(self, method: str, *args: Any, **kw: Any) -> None:
        for lg in self.loggers:
            try:
                getattr(lg, method)(*args, **kw)
            except Exception as e:
                _console.warn(f"{type(lg).__name__}.{method} failed: {e}")

    def log_scalars(self, scalars, step):
        self._each("log_scalars", scalars, step)

    def log_histogram(self, name, tensor, step):
        self._each("log_histogram", name, tensor, step)

    def log_image(self, name, img, step):
        self._each("log_image", name, img, step)

    def log_figure(self, name, fig, step):
        self._each("log_figure", name, fig, step)

    def log_hparams(self, hparams, metrics):
        self._each("log_hparams", hparams, metrics)

    def log_embedding(self, *args, **kw):
        self._each("log_embedding", *args, **kw)

    def close(self):
        self._each("close")

    def has(self, cls_name: str) -> bool:
        return any(type(lg).__name__ == cls_name for lg in self.loggers)


def build_loggers(
    spec: Any, run_dir: str | os.PathLike | None, config: dict | None = None, verbose: bool = True
) -> MultiLogger:
    """Build loggers from names ("csv", "tensorboard"/"tb", "wandb") or Logger instances."""
    if run_dir is None or spec in (None, False):
        return MultiLogger([])
    if isinstance(spec, (str, Logger)):
        spec = [spec]
    out: list[Logger] = []
    for item in spec:
        if isinstance(item, Logger):
            out.append(item)
            continue
        name = str(item).lower()
        if name == "csv":
            out.append(CSVLogger(run_dir))
        elif name in ("tensorboard", "tb"):
            if has("tensorboard"):
                from torchmine.viz.tensorboard import TensorBoardLogger

                out.append(TensorBoardLogger(Path(run_dir) / "tensorboard"))
            else:
                _console.warn(
                    "tensorboard not installed; skipping TB logging. pip install torchmine[tb]",
                    verbose=verbose,
                )
        elif name == "wandb":
            if has("wandb"):
                out.append(WandbLogger(run_dir, config))
            else:
                _console.warn("wandb not installed; skipping.", verbose=verbose)
        else:
            raise ValueError(f"unknown logger {item!r}; use 'csv', 'tensorboard' or 'wandb'")
    return MultiLogger(out)
