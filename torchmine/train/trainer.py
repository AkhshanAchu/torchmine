"""Trainer: a loop around your own model, optimizer and loss."""

from __future__ import annotations

import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from torchmine import _console
from torchmine._optional import has
from torchmine.train.amp import autocast, make_scaler, resolve_amp
from torchmine.train.callbacks import EarlyStopping, GradHistogram, Notify, run_callbacks
from torchmine.train.checkpoint import load_checkpoint, save_checkpoint
from torchmine.train.ema import ModelEMA
from torchmine.train.history import History, infer_mode, is_better
from torchmine.train.loggers import MultiLogger, build_loggers
from torchmine.train.metrics import DEFAULT_METRICS, MetricCollection, infer_task
from torchmine.train.nan_guard import NanGuard
from torchmine.train.schedulers import is_per_batch
from torchmine.train.swa import SWA
from torchmine.utils.batch import (
    batch_size_of,
    compute_loss,
    forward,
    logits_of,
    to_device,
    unpack,
)
from torchmine.utils.device import resolve_device
from torchmine.utils.params import count_params
from torchmine.utils.run_dir import (
    build_config,
    env_info,
    find_run_dir,
    make_run_dir,
    write_json,
)
from torchmine.utils.seed import seed_everything
from torchmine.viz.dashboard import Dashboard, make_dashboard

_INIT_STATE_LIMIT = 500_000_000
_HIST_LIMIT = 100_000_000


class Trainer:
    """Trains your `nn.Module` with your optimizer and loss. See docs/training.md."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        loss_fn: Callable | None = None,
        *,
        device: str = "auto",
        amp: bool = False,
        amp_dtype: Any = "auto",
        grad_accum: int = 1,
        grad_clip: float | None = None,
        scheduler: Any = None,
        scheduler_step: str = "auto",
        ema: Any = False,
        swa: dict | None = None,
        compile: bool = False,
        channels_last: bool = False,
        metrics: list | None = None,
        task: str = "auto",
        run_dir: str | os.PathLike | None = "runs/",
        run_name: str | None = None,
        logger: Any = ("csv",),
        callbacks: Any = (),
        batch_fn: Callable | None = None,
        step_fn: Callable | None = None,
        nan_guard: str = "warn",
        notify: str | None = None,
        dashboard: Any = "auto",
        seed: int | None = None,
        monitor: str | None = None,
        mode: str = "auto",
        log_every: int | None = None,
        save_every: int | None = None,
        hist_every: int = 1,
        keep_init: bool = False,
        log_ema_and_raw: bool = False,
        raise_on_interrupt: bool = False,
        report: bool = True,
        verbose: bool = True,
    ) -> None:
        if seed is not None:
            seed_everything(seed)
        self.verbose = verbose
        self.device = resolve_device(device)
        model.to(self.device)
        if channels_last:
            model.to(memory_format=torch.channels_last)
        self.raw_model = model
        self.model = torch.compile(model) if compile else model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.amp_config = resolve_amp(amp, self.device, amp_dtype, verbose=verbose)
        self.scaler = make_scaler(self.amp_config)
        self.grad_accum = max(1, int(grad_accum))
        self.grad_clip = grad_clip
        self.scheduler = scheduler
        self.scheduler_step = self._resolve_scheduler_step(scheduler, scheduler_step)
        self.ema = ModelEMA(model, 0.999 if ema is True else float(ema)) if ema else None
        self.swa = SWA(model, optimizer, **swa) if swa else None
        self.swa_results: dict | None = None
        self.channels_last = channels_last
        self.metric_spec = list(metrics) if metrics is not None else None
        self.task = task
        self.metrics: MetricCollection | None = None
        self.run_root = run_dir
        self.run_name = run_name
        self.run_dir: Path | None = None
        self.logger_spec = logger
        self.loggers = MultiLogger([])
        self.callbacks = list(callbacks)
        if notify:
            self.callbacks.append(Notify(notify))
        self.batch_fn = batch_fn
        self.step_fn = step_fn
        self.nan_guard = NanGuard(nan_guard)
        self.dashboard_mode = dashboard
        self.dashboard: Dashboard = Dashboard()
        self.monitor = monitor
        self.mode = mode
        self.log_every = log_every
        self.save_every = save_every
        self.hist_every = hist_every
        self.log_ema_and_raw = log_ema_and_raw
        self.raise_on_interrupt = raise_on_interrupt
        self.write_report = report

        self.history = History()
        self.epoch = 0
        self.global_step = 0
        self.best_metric: float | None = None
        self.should_stop = False
        self.update_ratios: dict[str, list[float]] = defaultdict(list)
        self.grad_norms: list[tuple[int, float]] = []
        self.warnings: list[str] = []
        self._last_grad_norm: float | None = None
        self._named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self._active_callbacks: list = []
        self._train_dl = None
        self._val_dl = None
        n_params = count_params(model)
        self.init_state = (
            {k: v.detach().cpu().clone() for k, v in model.named_parameters()}
            if keep_init or n_params <= _INIT_STATE_LIMIT
            else None
        )
        self._config = {
            "device": str(self.device),
            "amp": self.amp_config.enabled,
            "amp_dtype": str(self.amp_config.dtype),
            "grad_accum": self.grad_accum,
            "grad_clip": grad_clip,
            "scheduler": type(scheduler).__name__ if scheduler else None,
            "scheduler_step": self.scheduler_step,
            "ema": ema,
            "swa": swa,
            "compile": compile,
            "channels_last": channels_last,
            "task": task,
            "nan_guard": nan_guard,
            "seed": seed,
            "metrics": [
                m if isinstance(m, str) else getattr(m, "__name__", repr(m))
                for m in (metrics or [])
            ],
        }

    @property
    def eval_model(self) -> nn.Module:
        """Model used for validation/prediction: EMA weights if enabled."""
        return self.ema.module if self.ema is not None else self.model

    @staticmethod
    def _resolve_scheduler_step(scheduler: Any, mode: str) -> str | None:
        if scheduler is None:
            return None
        if isinstance(scheduler, ReduceLROnPlateau):
            return "plateau"
        if mode != "auto":
            return mode
        return "batch" if is_per_batch(scheduler) else "epoch"

    def _warn(self, message: str, once: bool = True) -> None:
        if once and message in self.warnings:
            return
        self.warnings.append(message)
        self.dashboard.warn(message)

    def _ensure_run_dir(self, resume: bool = False) -> Path | None:
        if self.run_dir is not None or self.run_root is None:
            return self.run_dir
        if resume:
            found = find_run_dir(self.run_root, self.run_name)
            if found is not None:
                self.run_dir = found
                return found
        self.run_dir = make_run_dir(self.run_root, self.run_name, self.raw_model)
        (self.run_dir / "checkpoints").mkdir(exist_ok=True)
        (self.run_dir / "plots").mkdir(exist_ok=True)
        return self.run_dir

    def fit(
        self,
        train_dl: Any,
        val_dl: Any = None,
        epochs: int = 1,
        *,
        val_every: int = 1,
        val_every_steps: int | None = None,
        early_stopping: Any = None,
        resume: bool = False,
        max_steps: int | None = None,
    ) -> History:
        """Train for `epochs`. Returns `History`. Ctrl+C saves `last.pt` and returns."""
        self._train_dl, self._val_dl = train_dl, val_dl
        self.should_stop = False
        self._ensure_run_dir(resume)
        if resume:
            self._resume()
        self.monitor = self.monitor or ("val_loss" if val_dl is not None else "train_loss")
        mode = infer_mode(self.monitor) if self.mode == "auto" else self.mode
        callbacks = list(self.callbacks)
        if early_stopping:
            if isinstance(early_stopping, dict):
                early_stopping = EarlyStopping(**{"monitor": self.monitor, **early_stopping})
            callbacks.append(early_stopping)
        if self.run_dir is not None:
            cfg = build_config(
                self.raw_model,
                self.optimizer,
                self.loss_fn,
                {
                    **self._config,
                    "epochs": epochs,
                    "batch_size": getattr(train_dl, "batch_size", None),
                },
            )
            write_json(self.run_dir / "config.json", cfg)
            write_json(self.run_dir / "env.json", env_info())
            self.loggers = build_loggers(self.logger_spec, self.run_dir, cfg, self.verbose)
            if (
                self.loggers.has("TensorBoardLogger")
                and self.hist_every
                and count_params(self.raw_model) <= _HIST_LIMIT
            ):
                callbacks.append(GradHistogram(self.hist_every))
        self._active_callbacks = callbacks
        steps_per_epoch = len(train_dl) if hasattr(train_dl, "__len__") else None
        if self.log_every is None:
            opt_steps = math.ceil(steps_per_epoch / self.grad_accum) if steps_per_epoch else 0
            self.log_every = max(10, math.ceil(opt_steps / 20))
        self.dashboard = make_dashboard(self.dashboard_mode if self.verbose else "off")
        self.dashboard.start(epochs, steps_per_epoch, self.epoch)
        self.nan_guard.take_snapshot(self)
        run_callbacks(callbacks, "on_fit_start", self)
        interrupted = False
        try:
            for epoch in range(self.epoch, epochs):
                if self.should_stop:
                    break
                self._run_epoch(
                    train_dl,
                    val_dl,
                    epoch,
                    epochs,
                    val_every,
                    val_every_steps,
                    max_steps,
                    mode,
                    callbacks,
                )
                if max_steps and self.global_step >= max_steps:
                    break
        except KeyboardInterrupt:
            interrupted = True
            self.dashboard.close()
            path = self._save_last()
            name = self.run_dir.name if self.run_dir else None
            _console.echo(
                f"\nInterrupted at epoch {self.epoch + 1}, step {self.global_step}. "
                + (
                    f"Saved {path}. Resume with Trainer(..., run_name={name!r})"
                    ".fit(..., resume=True)"
                    if path
                    else ""
                ),
                verbose=self.verbose,
            )
            if self.raise_on_interrupt:
                self._finish(callbacks, interrupted=True)
                raise
        except Exception as e:
            self.dashboard.close()
            run_callbacks(callbacks, "on_exception", self, exception=e)
            self.loggers.close()
            raise
        finally:
            self.dashboard.close()
        self._finish(callbacks, interrupted=interrupted)
        return self.history

    def _run_epoch(
        self,
        train_dl,
        val_dl,
        epoch,
        epochs,
        val_every,
        val_every_steps,
        max_steps,
        mode,
        callbacks,
    ) -> None:
        self.dashboard.epoch_start(epoch)
        run_callbacks(callbacks, "on_epoch_start", self, epoch=epoch)
        t0 = time.time()
        train_logs = self._train_epoch(train_dl, val_dl, val_every_steps, max_steps, callbacks)
        row: dict[str, Any] = {"epoch": epoch + 1}
        row.update({f"train_{k}": v for k, v in train_logs.items()})
        last_epoch = (
            epoch + 1 == epochs or self.should_stop or (max_steps and self.global_step >= max_steps)
        )
        if val_dl is not None and ((epoch + 1) % val_every == 0 or last_epoch):
            val = self.evaluate(val_dl)
            row.update({f"val_{k}": v for k, v in val.items()})
            if self.ema is not None and self.log_ema_and_raw:
                raw = self.evaluate(val_dl, model=self.model)
                row.update({f"val_raw_{k}": v for k, v in raw.items()})
            run_callbacks(callbacks, "on_validation_end", self, logs=val)
        row["lr"] = self.optimizer.param_groups[0]["lr"]
        row["time"] = time.time() - t0
        self.epoch = epoch + 1
        swa_took = self.swa.on_epoch_end(self.raw_model, epoch) if self.swa else False
        if self.scheduler is not None and not swa_took:
            if self.scheduler_step == "epoch":
                self.scheduler.step()
            elif self.scheduler_step == "plateau":
                self.scheduler.step(row.get("val_loss", row.get("train_loss")))
        self.history.append(row)
        if is_better(row.get(self.monitor), self.best_metric, mode):
            self.best_metric = row[self.monitor]
            if self.run_dir is not None:
                self.save(self.run_dir / "checkpoints" / "best.pt")
        run_callbacks(callbacks, "on_epoch_end", self, epoch=epoch, logs=row)
        self._save_last()
        if self.save_every and self.run_dir is not None and self.epoch % self.save_every == 0:
            self.save(self.run_dir / "checkpoints" / f"epoch_{self.epoch}.pt")
        self.nan_guard.take_snapshot(self)
        self.loggers.log_scalars(
            {f"epoch/{k}": v for k, v in row.items() if k != "epoch"}, self.epoch
        )
        if self.run_dir is not None:
            self.history.to_csv(self.run_dir / "history.csv")
        self.dashboard.epoch_end(row)

    def _finish(self, callbacks: list, interrupted: bool) -> None:
        if self.swa is not None and self.swa.n_averaged and not interrupted:
            self.swa.finalize(self._train_dl, self.device, self.batch_fn)
            if self._val_dl is not None:
                self.swa_results = self.evaluate(self._val_dl, model=self.swa.module)
                _console.echo(
                    "SWA model: "
                    + ", ".join(f"val_{k}={v:.4g}" for k, v in self.swa_results.items()),
                    verbose=self.verbose,
                )
            if self.run_dir is not None:
                torch.save(self.swa.module.state_dict(), self.run_dir / "checkpoints" / "swa.pt")
        run_callbacks(callbacks, "on_fit_end", self, interrupted=interrupted)
        if self.run_dir is not None:
            write_json(self.run_dir / "update_ratios.json", dict(self.update_ratios))
            write_json(
                self.run_dir / "train_meta.json",
                {
                    "grad_norms": self.grad_norms,
                    "warnings": self.warnings,
                    "nan_events": self.nan_guard.events,
                    "rollbacks": self.nan_guard.rollbacks,
                    "best_metric": self.best_metric,
                    "monitor": self.monitor,
                    "global_step": self.global_step,
                    "swa": self.swa_results,
                },
            )
            hp = {k: v for k, v in self._config.items() if isinstance(v, (int, float, str, bool))}
            best = self.history.best(self.monitor) or {}
            self.loggers.log_hparams(
                hp, {k: v for k, v in best.items() if isinstance(v, (int, float)) and k != "epoch"}
            )
        self.loggers.close()
        if self.run_dir is not None and self.write_report:
            try:
                from torchmine.viz.report import report

                report(self.run_dir, verbose=False)
            except Exception as e:
                _console.debug(f"report failed: {e}")

    def _prep_batch(self, batch: Any) -> tuple:
        if self.batch_fn is not None:
            inputs, targets, extra = unpack(batch, self.batch_fn, self.device)
            batch = (inputs, targets, *extra)
        batch = to_device(batch, self.device)
        inputs, targets, extra = (
            unpack(batch) if self.batch_fn is None else (batch[0], batch[1], tuple(batch[2:]))
        )
        if self.channels_last and isinstance(inputs, torch.Tensor) and inputs.dim() == 4:
            inputs = inputs.contiguous(memory_format=torch.channels_last)
        return batch, inputs, targets, extra

    def _compute(self, model: nn.Module, batch: Any, inputs: Any, targets: Any) -> tuple:
        if self.step_fn is not None:
            out = self.step_fn(model, batch, self.loss_fn)
            if isinstance(out, dict):
                return out["loss"], out.get("outputs")
            if isinstance(out, (tuple, list)):
                return out[0], (out[1] if len(out) > 1 else None)
            return out, None
        outputs = forward(model, inputs)
        return compute_loss(self.loss_fn, outputs, targets), outputs

    def _setup_metrics(self, outputs: Any, targets: Any) -> None:
        logits = logits_of(outputs)
        if self.task == "auto":
            self.task = infer_task(logits, targets)
        spec = (
            self.metric_spec if self.metric_spec is not None else DEFAULT_METRICS.get(self.task, [])
        )
        self.metrics = MetricCollection(spec)

    def _train_epoch(self, dl, val_dl, val_every_steps, max_steps, callbacks) -> dict:
        model = self.model
        model.train()
        if self.metrics is not None:
            self.metrics.reset()
        loss_sum, n_seen, accum = 0.0, 0, 0
        n_batches = len(dl) if hasattr(dl, "__len__") else None
        self.optimizer.zero_grad(set_to_none=True)
        t_start = time.time()
        for i, raw in enumerate(dl):
            run_callbacks(callbacks, "on_batch_start", self, batch_idx=i)
            batch, inputs, targets, _ = self._prep_batch(raw)
            bs = batch_size_of(inputs) or batch_size_of(targets) or 1
            with autocast(self.amp_config):
                loss, outputs = self._compute(model, batch, inputs, targets)
            if self.metrics is None:
                self._setup_metrics(outputs, targets)
            loss_det = loss.detach()
            if self.nan_guard.enabled and not bool(torch.isfinite(loss_det).all()):
                self.nan_guard.handle(self, "loss")
                self.optimizer.zero_grad(set_to_none=True)
                accum = 0
                continue
            scaled = loss / self.grad_accum
            (self.scaler.scale(scaled) if self.scaler is not None else scaled).backward()
            accum += 1
            is_last = n_batches is not None and i == n_batches - 1
            stepped = False
            if accum == self.grad_accum or is_last:
                stepped = self._optimizer_step(is_last, callbacks)
                accum = 0
            if outputs is not None and self.metrics is not None and targets is not None:
                with torch.no_grad():
                    self.metrics.update(_as_float(logits_of(outputs)), targets)
            loss_sum += float(loss_det) * bs
            n_seen += bs
            elapsed = time.time() - t_start
            self.dashboard.step(
                1,
                loss=loss_sum / n_seen,
                lr=self.optimizer.param_groups[0]["lr"],
                grad_norm=self._last_grad_norm,
                samples_s=n_seen / elapsed if elapsed > 0 else None,
            )
            run_callbacks(
                callbacks,
                "on_batch_end",
                self,
                batch_idx=i,
                loss=loss_det,
                outputs=outputs,
                is_last_step=stepped and is_last,
            )
            if (
                val_every_steps
                and stepped
                and val_dl is not None
                and self.global_step % val_every_steps == 0
            ):
                val = self.evaluate(val_dl)
                self.loggers.log_scalars({f"val/{k}": v for k, v in val.items()}, self.global_step)
                model.train()
            if (max_steps and self.global_step >= max_steps) or self.should_stop:
                self.should_stop = self.should_stop or bool(max_steps)
                break
        if accum > 0:
            self._optimizer_step(True, callbacks)
        logs = {"loss": loss_sum / max(1, n_seen)}
        if self.metrics is not None:
            logs.update(self.metrics.compute())
        return logs

    def _optimizer_step(self, is_last: bool, callbacks: list) -> bool:
        opt = self.optimizer
        if self.scaler is not None:
            self.scaler.unscale_(opt)
        params = [p for g in opt.param_groups for p in g["params"] if p.grad is not None]
        max_norm = self.grad_clip if self.grad_clip else float("inf")
        gn = float(torch.nn.utils.clip_grad_norm_(params, max_norm)) if params else 0.0
        self._last_grad_norm = gn
        if not math.isfinite(gn) and self.scaler is None and self.nan_guard.enabled:
            self.nan_guard.handle(self, "grad norm")
            opt.zero_grad(set_to_none=True)
            return False
        log_now = self.global_step % self.log_every == 0
        before = (
            {n: p.detach().clone() for n, p in self._named_params if p.grad is not None}
            if log_now
            else None
        )
        if self.scaler is not None:
            self.scaler.step(opt)
            self.scaler.update()
        else:
            opt.step()
        run_callbacks(callbacks, "on_before_zero_grad", self, is_last_step=is_last)
        opt.zero_grad(set_to_none=True)
        swa_active = self.swa is not None and self.swa.active(self.epoch)
        if self.scheduler is not None and self.scheduler_step == "batch" and not swa_active:
            self.scheduler.step()
        if self.ema is not None:
            self.ema.update(self.raw_model)
        lr = opt.param_groups[0]["lr"]
        self.nan_guard.ok(lr)
        if log_now:
            self._log_step(before, gn, lr)
        self.global_step += 1
        return True

    @torch.no_grad()
    def _log_step(self, before: dict | None, grad_norm: float, lr: float) -> None:
        self.grad_norms.append((self.global_step, grad_norm))
        scalars: dict[str, float] = {"step/grad_norm": grad_norm, "step/lr": lr}
        if before:
            ratios = []
            for n, p in self._named_params:
                if n in before:
                    w0 = before[n]
                    r = float((p.detach() - w0).norm() / (w0.norm() + 1e-12))
                    self.update_ratios[n].append(r)
                    ratios.append(r)
            if ratios:
                ratios.sort()
                scalars["step/update_ratio_median"] = ratios[len(ratios) // 2]
        if self.device.type == "cuda":
            scalars["step/gpu_mem_gb"] = torch.cuda.max_memory_allocated(self.device) / 2**30
        self.loggers.log_scalars(scalars, self.global_step)

    @torch.no_grad()
    def evaluate(self, dl: Any, model: nn.Module | None = None) -> dict:
        """Mean loss and metrics on `dl` (uses EMA weights if enabled)."""
        model = model if model is not None else self.eval_model
        was = model.training
        model.eval()
        loss_sum, n_seen, have_loss = 0.0, 0, True
        metrics = None
        try:
            for raw in dl:
                batch, inputs, targets, _ = self._prep_batch(raw)
                bs = batch_size_of(inputs) or batch_size_of(targets) or 1
                with autocast(self.amp_config):
                    try:
                        loss, outputs = self._compute(model, batch, inputs, targets)
                    except ValueError:
                        if self.loss_fn is not None or self.step_fn is not None:
                            raise
                        have_loss, loss = False, None
                        outputs = forward(model, inputs)
                if self.metrics is None:
                    self._setup_metrics(outputs, targets)
                if metrics is None:
                    metrics = self.metrics
                    metrics.reset()
                if outputs is not None and targets is not None:
                    metrics.update(_as_float(logits_of(outputs)), targets)
                if loss is not None:
                    loss_sum += float(loss) * bs
                n_seen += bs
        finally:
            model.train(was)
        out = {"loss": loss_sum / max(1, n_seen)} if have_loss else {}
        if metrics is not None:
            out.update(metrics.compute())
        return out

    def test(self, dl: Any) -> dict:
        """Evaluate on a test set, write `test_results.json` and a confusion matrix plot."""
        res = {f"test_{k}": v for k, v in self.evaluate(dl).items()}
        _console.echo(
            "Test: " + ", ".join(f"{k}={v:.4g}" for k, v in res.items()), verbose=self.verbose
        )
        run_dir = self._ensure_run_dir()
        if run_dir is not None:
            write_json(run_dir / "test_results.json", res)
            if self.task in ("multiclass", "binary") and has("matplotlib"):
                try:
                    from torchmine.train.metrics import confusion_matrix
                    from torchmine.viz.plots import plot_confusion

                    preds, targets = self.predict(dl, return_targets=True)
                    cm = confusion_matrix(preds, targets)
                    classes = getattr(getattr(dl, "dataset", None), "classes", None)
                    plot_confusion(cm, classes, save=run_dir / "plots" / "confusion.png")
                except Exception as e:
                    _console.debug(f"confusion plot failed: {e}")
        return res

    @torch.no_grad()
    def predict(
        self, dl_or_tensor: Any, return_targets: bool = False, batch_size: int = 256
    ) -> Any:
        """Model outputs (logits) concatenated on CPU. Uses EMA weights if enabled."""
        model = self.eval_model
        was = model.training
        model.eval()
        outs, tgts = [], []
        if isinstance(dl_or_tensor, torch.Tensor):
            dl_or_tensor = [(chunk,) for chunk in dl_or_tensor.split(batch_size)]
        try:
            for raw in dl_or_tensor:
                batch, inputs, targets, _ = self._prep_batch(raw)
                with autocast(self.amp_config):
                    out = logits_of(forward(model, inputs))
                outs.append(out.float().cpu() if isinstance(out, torch.Tensor) else out)
                if targets is not None:
                    tgts.append(targets.cpu())
        finally:
            model.train(was)
        preds = torch.cat(outs) if outs and isinstance(outs[0], torch.Tensor) else outs
        if return_targets:
            return preds, (torch.cat(tgts) if tgts else None)
        return preds

    def lr_find(
        self,
        train_dl: Any,
        start_lr: float = 1e-7,
        end_lr: float = 10.0,
        steps: int = 100,
        smooth: float = 0.98,
    ) -> Any:
        """LR range test; restores model and optimizer afterwards. Returns LRFindResult."""
        from torchmine.train.lr_find import lr_find

        res = lr_find(
            self.raw_model,
            self.optimizer,
            self.loss_fn,
            train_dl,
            start_lr,
            end_lr,
            steps,
            smooth,
            device=self.device,
            batch_fn=self.batch_fn,
            amp=self.amp_config,
            verbose=self.verbose,
        )
        run_dir = self._ensure_run_dir()
        if run_dir is not None and has("matplotlib") and res.losses:
            res.plot(save=run_dir / "plots" / "lr_find.png")
        return res

    def fit_dataset(
        self,
        train_ds: Any,
        val_ds: Any = None,
        batch_size: Any = "auto",
        num_workers: Any = "auto",
        **fit_kwargs: Any,
    ) -> History:
        """Build DataLoaders (auto batch size / workers) and call `fit`."""
        if batch_size == "auto":
            from torchmine.check.batch_size import find_batch_size

            batch_size = find_batch_size(
                self.raw_model,
                train_ds,
                loss_fn=self.loss_fn,
                amp=self.amp_config.enabled,
                verbose=self.verbose,
            )
        if num_workers == "auto":
            num_workers = min(8, os.cpu_count() or 1)
        pin = self.device.type == "cuda"
        kw = {"num_workers": num_workers, "pin_memory": pin, "persistent_workers": num_workers > 0}
        train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **kw)
        val_dl = DataLoader(val_ds, batch_size=batch_size, **kw) if val_ds is not None else None
        return self.fit(train_dl, val_dl, **fit_kwargs)

    def _state_extra(self) -> dict:
        return {
            "epoch": self.epoch,
            "global_step": self.global_step,
            "best_metric": self.best_metric,
            "monitor": self.monitor,
            "history": list(self.history),
            "config": self._config,
            "swa": self.swa.state_dict() if self.swa else None,
            "task": self.task,
        }

    def save(self, path: str | os.PathLike) -> Path:
        """Save a full checkpoint (model, optimizer, scheduler, scaler, EMA, RNG, history)."""
        return save_checkpoint(
            path,
            self.raw_model,
            self.optimizer,
            self.scheduler,
            self.scaler,
            self.ema,
            **self._state_extra(),
        )

    def load(self, path: str | os.PathLike, restore_rng: bool = False) -> dict:
        """Load a checkpoint written by `save` into this trainer."""
        ckpt = load_checkpoint(
            path,
            self.raw_model,
            self.optimizer,
            self.scheduler,
            self.scaler,
            self.ema,
            restore_rng=restore_rng,
        )
        self.epoch = ckpt.get("epoch", 0)
        self.global_step = ckpt.get("global_step", 0)
        self.best_metric = ckpt.get("best_metric")
        self.monitor = self.monitor or ckpt.get("monitor")
        self.history = History(ckpt.get("history", []))
        if ckpt.get("task") and self.task == "auto":
            self.task = ckpt["task"]
        if self.swa is not None and ckpt.get("swa"):
            self.swa.load_state_dict(ckpt["swa"])
        return ckpt

    def _save_last(self) -> Path | None:
        if self.run_dir is None:
            return None
        return self.save(self.run_dir / "checkpoints" / "last.pt")

    def _resume(self) -> None:
        path = self.run_dir / "checkpoints" / "last.pt" if self.run_dir else None
        if path is None or not path.exists():
            _console.warn(
                "resume=True but no last.pt found; starting from scratch.", verbose=self.verbose
            )
            return
        self.load(path, restore_rng=True)
        _console.echo(
            f"Resumed from {path} (epoch {self.epoch}, step {self.global_step}).",
            verbose=self.verbose,
        )


def _as_float(t: Any) -> Any:
    if isinstance(t, torch.Tensor) and t.dtype in (torch.float16, torch.bfloat16):
        return t.float()
    return t
