"""Reproducibility helpers."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch


@dataclass
class SeedHelpers:
    seed: int
    worker_init_fn: Callable[[int], None]
    generator: torch.Generator


def seed_worker(worker_id: int) -> None:
    """DataLoader `worker_init_fn` that seeds numpy and random per worker."""
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def seed_everything(seed: int, deterministic: bool = False) -> SeedHelpers:
    """Seed python, numpy and torch (all devices).

    Returns:
        SeedHelpers with `worker_init_fn` and a seeded `generator` for DataLoader.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    g = torch.Generator()
    g.manual_seed(seed)
    return SeedHelpers(seed=seed, worker_init_fn=seed_worker, generator=g)


def get_rng_states() -> dict:
    states = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state_all()
    return states


def set_rng_states(states: dict) -> None:
    if "python" in states:
        random.setstate(states["python"])
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    if "torch" in states:
        torch.set_rng_state(states["torch"].cpu())
    if "cuda" in states and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all([s.cpu() for s in states["cuda"]])
        except RuntimeError:
            pass
