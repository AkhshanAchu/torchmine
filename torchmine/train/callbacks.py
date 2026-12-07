"""Callback protocol and built-in callbacks."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from torchmine import _console
from torchmine.train.history import infer_mode, is_better

HOOKS = (
    "on_fit_start",
    "on_fit_end",
    "on_epoch_start",
    "on_epoch_end",
    "on_batch_start",
    "on_batch_end",
    "on_before_zero_grad",
    "on_validation_end",
    "on_exception",
)


class Callback:
    """Optional convenience base. Any object with some of the hook methods works."""

    def on_fit_start(self, trainer, **kw): ...
    def on_fit_end(self, trainer, **kw): ...
    def on_epoch_start(self, trainer, **kw): ...
    def on_epoch_end(self, trainer, **kw): ...
    def on_batch_start(self, trainer, **kw): ...
    def on_batch_end(self, trainer, **kw): ...
    def on_before_zero_grad(self, trainer, **kw): ...
    def on_validation_end(self, trainer, **kw): ...
    def on_exception(self, trainer, **kw): ...


def run_callbacks(callbacks: list, hook: str, trainer: Any, **kw: Any) -> None:
    for cb in callbacks:
        fn = getattr(cb, hook, None)
        if fn is not None:
            fn(trainer, **kw)


class EarlyStopping(Callback):
    """Stop when `monitor` hasn't improved by `min_delta` for `patience` epochs."""

    def __init__(
        self,
        monitor: str = "val_loss",
        patience: int = 5,
        mode: str = "auto",
        min_delta: float = 0.0,
    ) -> None:
        self.monitor = monitor
        self.patience = patience
        self.mode = infer_mode(monitor) if mode == "auto" else mode
        self.min_delta = min_delta
        self.best: float | None = None
        self.wait = 0
        self.stopped_epoch: int | None = None

    def on_fit_start(self, trainer, **kw):
        self.best, self.wait, self.stopped_epoch = None, 0, None

    def on_epoch_end(self, trainer, logs: dict | None = None, **kw):
        logs = logs or {}
        v = logs.get(self.monitor)
        if v is None:
            return
        if is_better(v, self.best, self.mode, self.min_delta):
            self.best, self.wait = v, 0
            return
        self.wait += 1
        if self.wait >= self.patience:
            self.stopped_epoch = logs.get("epoch")
            trainer.should_stop = True
            _console.echo(
                f"Early stopping: {self.monitor} did not improve for {self.patience} epochs "
                f"(best {self.best:.4g})."
            )


class ModelCheckpoint(Callback):
    """Save model weights when `monitor` improves (or every epoch if `save_best_only=False`)."""

    def __init__(
        self,
        dirpath: str | None = None,
        monitor: str = "val_loss",
        mode: str = "auto",
        save_best_only: bool = True,
        filename: str = "{monitor}_best.pt",
    ) -> None:
        self.dirpath = dirpath
        self.monitor = monitor
        self.mode = infer_mode(monitor) if mode == "auto" else mode
        self.save_best_only = save_best_only
        self.filename = filename
        self.best: float | None = None
        self.last_path: Path | None = None

    def on_epoch_end(self, trainer, logs: dict | None = None, **kw):
        import torch

        logs = logs or {}
        v = logs.get(self.monitor)
        root = (
            Path(self.dirpath)
            if self.dirpath
            else (trainer.run_dir / "checkpoints" if trainer.run_dir else None)
        )
        if root is None:
            return
        if self.save_best_only and not is_better(v, self.best, self.mode):
            return
        if v is not None:
            self.best = v
        root.mkdir(parents=True, exist_ok=True)
        name = self.filename.format(monitor=self.monitor, epoch=logs.get("epoch", 0))
        self.last_path = root / name
        torch.save(trainer.raw_model.state_dict(), self.last_path)


class LRMonitor(Callback):
    """Record per-group learning rates each epoch in `trainer.history`."""

    def on_epoch_end(self, trainer, logs: dict | None = None, **kw):
        if logs is None:
            return
        for i, g in enumerate(trainer.optimizer.param_groups):
            logs[f"lr_group{i}"] = g["lr"]


class GradHistogram(Callback):
    """Log weight and gradient histograms to the trainer's loggers every `every` epochs."""

    def __init__(self, every: int = 1) -> None:
        self.every = every

    def on_before_zero_grad(self, trainer, is_last_step: bool = False, **kw):
        if not is_last_step or (trainer.epoch + 1) % self.every:
            return
        for name, p in trainer.raw_model.named_parameters():
            if p.grad is not None:
                trainer.loggers.log_histogram(f"grads/{name}", p.grad, trainer.global_step)

    def on_epoch_end(self, trainer, **kw):
        if trainer.epoch % self.every:
            return
        for name, p in trainer.raw_model.named_parameters():
            trainer.loggers.log_histogram(f"weights/{name}", p.detach(), trainer.global_step)


class SamplePredictions(Callback):
    """Log a grid of `n` validation images with predictions (wrong ones in red)."""

    def __init__(self, n: int = 16, classes: list | None = None) -> None:
        self.n = n
        self.classes = classes

    def on_epoch_end(self, trainer, **kw):
        dl = getattr(trainer, "_val_dl", None) or getattr(trainer, "_train_dl", None)
        if dl is None:
            return
        from torchmine._optional import has

        if not has("matplotlib"):
            return
        import torch

        from torchmine.utils.batch import forward, logits_of, to_device, unpack
        from torchmine.viz.plots import image_grid

        batch = next(iter(dl))
        x, y, _ = unpack(batch, trainer.batch_fn, trainer.device)
        if not isinstance(x, torch.Tensor) or x.dim() != 4:
            return
        x, y = x[: self.n], (y[: self.n] if y is not None else None)
        model = trainer.eval_model
        was = model.training
        model.eval()
        with torch.no_grad():
            out = logits_of(forward(model, to_device(x, trainer.device)))
        model.train(was)
        if not isinstance(out, torch.Tensor) or out.dim() != 2:
            return
        classes = self.classes or getattr(getattr(dl, "dataset", None), "classes", None)
        fig = image_grid(x.cpu(), y.cpu() if y is not None else None, out.argmax(1).cpu(), classes)
        trainer.loggers.log_figure("samples/predictions", fig, trainer.global_step)
        if trainer.run_dir:
            fig.savefig(Path(trainer.run_dir) / "plots" / "sample_predictions.png", dpi=80)


class Notify(Callback):
    """Send a notification at the end of fit (and on exception)."""

    def __init__(self, target: str = "desktop") -> None:
        self.target = target

    def on_fit_end(self, trainer, **kw):
        from torchmine.utils.notify import notify

        best = trainer.best_metric
        best_s = f"{best:.4g}" if isinstance(best, float) and not math.isnan(best) else best
        notify(
            f"Training finished: {trainer.epoch} epochs, best {trainer.monitor}={best_s}",
            self.target,
        )

    def on_exception(self, trainer, exception: BaseException | None = None, **kw):
        from torchmine.utils.notify import notify

        notify(f"Training crashed: {type(exception).__name__}: {exception}", self.target)
