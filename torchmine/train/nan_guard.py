"""Non-finite loss / gradient handling."""

from __future__ import annotations

import copy
from typing import Any

import torch

MODES = ("warn", "stop", "rollback", "off")


class NonFiniteLossError(RuntimeError):
    def __init__(self, step: int, lr: float | None, suggestion: str) -> None:
        self.step = step
        self.lr = lr
        self.suggestion = suggestion
        lr_s = f"{lr:.3g}" if lr is not None else "?"
        super().__init__(
            f"Non-finite loss/gradient at step {step} (last good lr {lr_s}). {suggestion}"
        )


SUGGESTION = (
    "Try a lower learning rate, grad_clip=1.0, amp_dtype='bf16' instead of fp16, "
    "and check inputs for NaN/Inf (e.g. log(0), division by zero)."
)


def _cpu_clone(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _cpu_clone(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cpu_clone(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_cpu_clone(v) for v in obj)
    return copy.deepcopy(obj)


class NanGuard:
    """Counts non-finite events and applies warn/stop/rollback policy."""

    def __init__(
        self, mode: str = "warn", max_rollbacks: int = 3, max_consecutive: int = 10
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"nan_guard must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.max_rollbacks = max_rollbacks
        self.max_consecutive = max_consecutive
        self.events = 0
        self.consecutive = 0
        self.rollbacks = 0
        self.snapshot: dict | None = None
        self.last_good_lr: float | None = None

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def ok(self, lr: float) -> None:
        self.consecutive = 0
        self.last_good_lr = lr

    def take_snapshot(self, trainer: Any) -> None:
        if self.mode != "rollback":
            return
        snap = {
            "model": _cpu_clone(trainer.raw_model.state_dict()),
            "optimizer": _cpu_clone(trainer.optimizer.state_dict()),
        }
        if trainer.scheduler is not None and hasattr(trainer.scheduler, "state_dict"):
            snap["scheduler"] = _cpu_clone(trainer.scheduler.state_dict())
        if trainer.scaler is not None:
            snap["scaler"] = trainer.scaler.state_dict()
        if trainer.ema is not None:
            snap["ema"] = _cpu_clone(trainer.ema.state_dict())
        self.snapshot = snap

    def handle(self, trainer: Any, what: str) -> str:
        """React to a non-finite `what` ("loss" or "grad norm"). Returns "skip" or raises."""
        self.events += 1
        self.consecutive += 1
        step = trainer.global_step
        if self.mode == "off":
            return "skip"
        if self.mode == "warn":
            trainer._warn(f"Non-finite {what} at step {step}; step skipped. {SUGGESTION}")
            if self.consecutive > self.max_consecutive:
                return self._stop(trainer)
            return "skip"
        if self.mode == "stop":
            return self._stop(trainer)
        if self.rollbacks >= self.max_rollbacks or self.snapshot is None:
            return self._stop(trainer)
        self._rollback(trainer)
        trainer._warn(
            f"Non-finite {what} at step {step}; rolled back to last epoch snapshot "
            f"and halved LR (rollback {self.rollbacks}/{self.max_rollbacks}).",
            once=False,
        )
        return "skip"

    def _stop(self, trainer: Any) -> str:
        trainer._save_last()
        raise NonFiniteLossError(trainer.global_step, self.last_good_lr, SUGGESTION)

    def _rollback(self, trainer: Any) -> None:
        snap = self.snapshot
        dev = trainer.device
        trainer.raw_model.load_state_dict(snap["model"])
        trainer.optimizer.load_state_dict(snap["optimizer"])
        for state in trainer.optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor) and k != "step":
                    state[k] = v.to(dev)
        if "scheduler" in snap:
            trainer.scheduler.load_state_dict(snap["scheduler"])
        if "scaler" in snap:
            trainer.scaler.load_state_dict(snap["scaler"])
        if "ema" in snap:
            trainer.ema.load_state_dict(snap["ema"])
        for g in trainer.optimizer.param_groups:
            for key in ("lr", "initial_lr", "max_lr", "min_lr"):
                if key in g and isinstance(g[key], (int, float)):
                    g[key] *= 0.5
        if trainer.scheduler is not None and hasattr(trainer.scheduler, "base_lrs"):
            trainer.scheduler.base_lrs = [lr * 0.5 for lr in trainer.scheduler.base_lrs]
        trainer.optimizer.zero_grad(set_to_none=True)
        self.rollbacks += 1
        self.consecutive = 0
        self.take_snapshot(trainer)
