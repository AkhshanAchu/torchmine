"""torchmine: a supporter for plain PyTorch training."""

from __future__ import annotations

import importlib
from typing import Any

from torchmine._console import set_verbosity as set_verbosity

__version__ = "0.3.0"

_LAZY = {
    "Trainer": "torchmine.train.trainer",
    "Tracker": "torchmine.train.tracker",
    "History": "torchmine.train.history",
    "Callback": "torchmine.train.callbacks",
    "EarlyStopping": "torchmine.train.callbacks",
    "ModelCheckpoint": "torchmine.train.callbacks",
    "LRMonitor": "torchmine.train.callbacks",
    "NonFiniteLossError": "torchmine.train.nan_guard",
    "plot_lr": "torchmine.train.schedulers",
    "summary": "torchmine.check.summary",
    "doctor": "torchmine.check.doctor",
    "smoke_test": "torchmine.check.smoke",
    "overfit_one_batch": "torchmine.check.smoke",
    "grad_check": "torchmine.check.grads",
    "check_init": "torchmine.check.init",
    "check_leakage": "torchmine.check.leakage",
    "loader_speed": "torchmine.check.loader",
    "find_batch_size": "torchmine.check.batch_size",
    "check_shapes": "torchmine.check.shapes",
    "profile": "torchmine.check.profile",
    "compare_models": "torchmine.check.equivalence",
    "CheckResult": "torchmine.check.result",
    "DoctorReport": "torchmine.check.result",
    "inspect": "torchmine.inspection.report",
    "weight_stats": "torchmine.inspection.weights",
    "update_ratio": "torchmine.inspection.weights",
    "dead_neurons": "torchmine.inspection.neurons",
    "spectral": "torchmine.inspection.spectral",
    "overfit_report": "torchmine.inspection.overfit",
    "calibration": "torchmine.inspection.calibration",
    "temperature_scale": "torchmine.inspection.calibration",
    "gradcam": "torchmine.inspection.gradcam",
    "gradcam_overlay": "torchmine.inspection.gradcam",
    "embeddings": "torchmine.inspection.embeddings",
    "evaluate": "torchmine.inspection.evaluate",
    "suggest_loss": "torchmine.data.imbalance",
    "report": "torchmine.viz.report",
    "compare": "torchmine.viz.compare",
    "seed_everything": "torchmine.utils.seed",
    "get_device": "torchmine.utils.device",
    "to_device": "torchmine.utils.batch",
    "count_params": "torchmine.utils.params",
    "freeze": "torchmine.utils.params",
    "unfreeze": "torchmine.utils.params",
    "gpu_status": "torchmine.utils.gpu",
    "notify": "torchmine.utils.notify",
}

_MODULES = {
    "schedulers": "torchmine.train.schedulers",
    "data": "torchmine.data",
    "nn": "torchmine.nn",
    "viz": "torchmine.viz",
    "metrics": "torchmine.train.metrics",
    "train": "torchmine.train",
    "utils": "torchmine.utils",
}

__all__ = sorted([*_LAZY, *_MODULES, "set_verbosity", "__version__"])


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        value = getattr(importlib.import_module(_LAZY[name]), name)
    elif name in _MODULES:
        value = importlib.import_module(_MODULES[name])
    else:
        raise AttributeError(f"module 'torchmine' has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return __all__
