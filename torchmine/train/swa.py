"""Stochastic Weight Averaging over torch.optim.swa_utils."""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn as nn
from torch.optim.swa_utils import SWALR, AveragedModel

from torchmine.utils.batch import forward, to_device, unpack


class SWA:
    """Averages weights from `start_epoch`, switching to an SWA LR schedule."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        start_epoch: int,
        lr: float | None = None,
        anneal_epochs: int = 1,
    ) -> None:
        self.start_epoch = start_epoch
        self.averaged = AveragedModel(model)
        lr = lr if lr is not None else optimizer.param_groups[0]["lr"]
        self.scheduler = SWALR(optimizer, swa_lr=lr, anneal_epochs=anneal_epochs)
        self.n_averaged = 0
        self.finalized = False

    @property
    def module(self) -> nn.Module:
        return self.averaged.module

    def active(self, epoch: int) -> bool:
        return epoch >= self.start_epoch

    def on_epoch_end(self, model: nn.Module, epoch: int) -> bool:
        """Update averages; returns True if SWA took over LR scheduling this epoch."""
        if not self.active(epoch):
            return False
        self.averaged.update_parameters(model)
        self.n_averaged += 1
        self.scheduler.step()
        return True

    def finalize(self, loader: Any, device: Any, batch_fn: Callable | None = None) -> None:
        update_bn(loader, self.averaged.module, device, batch_fn)
        self.finalized = True

    def state_dict(self) -> dict:
        return {
            "averaged": self.averaged.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "n_averaged": self.n_averaged,
        }

    def load_state_dict(self, state: dict) -> None:
        self.averaged.load_state_dict(state["averaged"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.n_averaged = state.get("n_averaged", 0)


@torch.no_grad()
def update_bn(
    loader: Any, model: nn.Module, device: Any = None, batch_fn: Callable | None = None
) -> None:
    """Recompute BatchNorm running stats; handles tuple and dict batches."""
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return
    momenta = {}
    for m in bns:
        m.reset_running_stats()
        momenta[m] = m.momentum
        m.momentum = None
    was = model.training
    model.train()
    for batch in loader:
        inputs, _, _ = unpack(batch, batch_fn, device)
        forward(model, to_device(inputs, device) if device is not None else inputs)
    for m in bns:
        m.momentum = momenta[m]
    model.train(was)
