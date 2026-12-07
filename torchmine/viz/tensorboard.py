"""TensorBoard logger."""

from __future__ import annotations

import os
from typing import Any

import torch

from torchmine._optional import require
from torchmine.train.loggers import Logger


class TensorBoardLogger(Logger):
    def __init__(self, log_dir: str | os.PathLike) -> None:
        require("tensorboard", "tb")
        from torch.utils.tensorboard import SummaryWriter

        self.writer = SummaryWriter(log_dir=str(log_dir))

    def log_scalars(self, scalars: dict, step: int) -> None:
        for k, v in scalars.items():
            if isinstance(v, torch.Tensor):
                v = v.item()
            if isinstance(v, (int, float)):
                self.writer.add_scalar(k, v, step)

    def log_histogram(self, name: str, tensor: torch.Tensor, step: int) -> None:
        t = tensor.detach().float().cpu()
        if t.numel() and torch.isfinite(t).all():
            self.writer.add_histogram(name, t, step)

    def log_image(self, name: str, img: Any, step: int) -> None:
        if isinstance(img, torch.Tensor) and img.dim() == 4:
            self.writer.add_images(name, img, step)
        else:
            self.writer.add_image(name, img, step)

    def log_figure(self, name: str, fig: Any, step: int) -> None:
        self.writer.add_figure(name, fig, step, close=False)

    def log_hparams(self, hparams: dict, metrics: dict) -> None:
        hp = {
            k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in hparams.items()
        }
        met = {f"hparam/{k}": float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
        if met:
            self.writer.add_hparams(hp, met, run_name=".")

    def log_pr_curve(self, name: str, labels: torch.Tensor, probs: torch.Tensor, step: int) -> None:
        self.writer.add_pr_curve(name, labels, probs, step)

    def log_embedding(
        self,
        mat: torch.Tensor,
        metadata: Any = None,
        label_img: Any = None,
        tag: str = "default",
        step: int = 0,
    ) -> None:
        self.writer.add_embedding(
            mat, metadata=metadata, label_img=label_img, tag=tag, global_step=step
        )

    def close(self) -> None:
        self.writer.flush()
        self.writer.close()
