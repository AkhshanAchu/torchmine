"""Run folder creation and config/env capture."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import torch

from torchmine.utils.params import count_params


def make_run_dir(
    root: str | os.PathLike = "runs/",
    run_name: str | None = None,
    model: Any = None,
    exist_ok: bool = True,
) -> Path:
    """Create `root/{YYYY-MM-DD_HHMM}_{name}` (or `root/run_name` if it already exists)."""
    root = Path(root)
    if run_name and (root / run_name).exists():
        return root / run_name
    name = run_name or (type(model).__name__ if model is not None else "run")
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    path = root / f"{stamp}_{name}"
    i = 1
    while path.exists() and not exist_ok:
        path = root / f"{stamp}_{name}_{i}"
        i += 1
    path.mkdir(parents=True, exist_ok=True)
    return path


def find_run_dir(root: str | os.PathLike, run_name: str | None) -> Path | None:
    """Locate the latest run folder for resume."""
    root = Path(root)
    if not root.exists():
        return None
    if run_name and (root / run_name).exists():
        return root / run_name
    cands = [p for p in root.iterdir() if p.is_dir() and (p / "checkpoints" / "last.pt").exists()]
    if run_name:
        cands = [p for p in cands if p.name.endswith(f"_{run_name}")]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        return obj.tolist() if obj.numel() <= 64 else f"Tensor{tuple(obj.shape)}"
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except (ValueError, TypeError):
            pass
    return repr(obj)


def optimizer_config(optimizer: Any) -> dict:
    if optimizer is None:
        return {}
    groups = [{k: v for k, v in g.items() if k != "params"} for g in optimizer.param_groups]
    return {"class": type(optimizer).__name__, "param_groups": to_jsonable(groups)}


def build_config(
    model: Any = None, optimizer: Any = None, loss_fn: Any = None, extra: dict | None = None
) -> dict:
    cfg: dict[str, Any] = {}
    if model is not None:
        cfg["model"] = type(model).__name__
        cfg["params"] = count_params(model)
        cfg["trainable_params"] = count_params(model, trainable_only=True)
    if optimizer is not None:
        cfg["optimizer"] = optimizer_config(optimizer)
    if loss_fn is not None:
        cfg["loss"] = repr(loss_fn)
    if extra:
        cfg["trainer"] = to_jsonable(extra)
    return cfg


def _git_info() -> dict:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5
        )
        if commit.returncode != 0:
            return {}
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, timeout=5
        )
        return {"commit": commit.stdout.strip(), "dirty": bool(dirty.stdout.strip())}
    except (OSError, subprocess.SubprocessError):
        return {}


def env_info() -> dict:
    """Python/torch/CUDA/GPU/OS versions, git commit and torch-related packages."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "os": platform.platform(),
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if torch.cuda.is_available()
        else [],
    }
    git = _git_info()
    if git:
        info["git"] = git
    pkgs = {}
    for dist in (
        "torchvision",
        "torchaudio",
        "numpy",
        "tqdm",
        "rich",
        "tensorboard",
        "matplotlib",
        "pillow",
        "transformers",
        "timm",
        "torchmine",
    ):
        try:
            pkgs[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            pass
    info["packages"] = pkgs
    return info


def write_json(path: str | os.PathLike, data: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(data), f, indent=2)


def read_json(path: str | os.PathLike) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
