"""Autocast dtype selection and GradScaler."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any

import torch

from torchmine import _console


@dataclass
class AmpConfig:
    enabled: bool
    dtype: torch.dtype | None
    use_scaler: bool
    device_type: str


def _autocast_available(device_type: str) -> bool:
    fn = getattr(torch.amp.autocast_mode, "is_autocast_available", None)
    if fn is not None:
        try:
            return bool(fn(device_type))
        except Exception:
            return False
    return device_type in ("cuda", "cpu")


def resolve_amp(
    enabled: bool, device: torch.device | str, amp_dtype: Any = "auto", verbose: bool = True
) -> AmpConfig:
    """Pick autocast dtype per device: CUDA bf16 if supported else fp16+scaler; CPU bf16."""
    device_type = torch.device(device).type
    if not enabled:
        return AmpConfig(False, None, False, device_type)
    dtype = _to_dtype(amp_dtype)
    if device_type == "cuda":
        if dtype is None:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return AmpConfig(True, dtype, dtype == torch.float16, device_type)
    if device_type == "mps":
        if not _autocast_available("mps"):
            _console.warn("AMP on MPS needs a newer torch; running in float32.", verbose=verbose)
            return AmpConfig(False, None, False, device_type)
        return AmpConfig(True, dtype or torch.float16, False, device_type)
    if device_type == "cpu":
        return AmpConfig(True, dtype or torch.bfloat16, False, device_type)
    _console.warn(f"AMP not supported on {device_type}; disabled.", verbose=verbose)
    return AmpConfig(False, None, False, device_type)


def _to_dtype(d: Any) -> torch.dtype | None:
    if d in (None, "auto"):
        return None
    if isinstance(d, torch.dtype):
        return d
    return {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "half": torch.float16,
    }[str(d).lower()]


def autocast(cfg: AmpConfig):
    if not cfg.enabled:
        return contextlib.nullcontext()
    return torch.amp.autocast(device_type=cfg.device_type, dtype=cfg.dtype)


def make_scaler(cfg: AmpConfig):
    if not cfg.use_scaler:
        return None
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler(cfg.device_type)
    return torch.cuda.amp.GradScaler()
