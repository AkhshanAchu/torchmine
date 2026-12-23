"""Argument and input validation shared by layers; raises ValueError with a fix hint."""

from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor


def positive(name: str, value: float, *, allow_zero: bool = False) -> None:
    ok = value >= 0 if allow_zero else value > 0
    if not ok:
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} must be {bound}, got {value!r}")


def positive_int(name: str, value: int, *, allow_zero: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    positive(name, value, allow_zero=allow_zero)


def odd(name: str, value: int) -> None:
    positive_int(name, value)
    if value % 2 == 0:
        raise ValueError(f"{name} must be odd so the kernel has a center, got {value}")


def divisible(name: str, value: int, by_name: str, by: int) -> None:
    if value % by != 0:
        raise ValueError(f"{name}={value} must be divisible by {by_name}={by}")


def in_range(name: str, value: float, lo: float, hi: float, *, hi_open: bool = True) -> None:
    ok = lo <= value < hi if hi_open else lo <= value <= hi
    if not ok:
        close = ")" if hi_open else "]"
        raise ValueError(f"{name} must be in [{lo}, {hi}{close}, got {value!r}")


def choice(name: str, value: str, options: Sequence[str]) -> None:
    if value not in options:
        raise ValueError(f"{name} must be one of {list(options)}, got {value!r}")


def expect_input(
    layer: object, x: Tensor, ndim: int | Sequence[int], channels: int | None = None, dim: int = 1
) -> None:
    dims = (ndim,) if isinstance(ndim, int) else tuple(ndim)
    name = type(layer).__name__
    if not isinstance(x, Tensor):
        raise TypeError(f"{name} expects a Tensor, got {type(x).__name__}")
    if x.dim() not in dims:
        want = " or ".join(f"{d}-D" for d in dims)
        raise ValueError(f"{name} expects a {want} input, got shape {tuple(x.shape)}")
    if channels is not None and x.shape[dim] != channels:
        raise ValueError(
            f"{name} was built for {channels} channels at dim {dim}, got shape {tuple(x.shape)}"
        )
