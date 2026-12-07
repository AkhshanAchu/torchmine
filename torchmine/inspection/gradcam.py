"""Grad-CAM heatmaps and overlays."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchmine.check._state import preserved
from torchmine.inspection._common import resolve
from torchmine.utils.batch import logits_of

OVERLAY_RGB = (0xF4 / 255, 0x72 / 255, 0x30 / 255)


def _last_conv(model: nn.Module) -> nn.Module:
    last = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            last = m
    if last is None:
        raise ValueError("no nn.Conv2d found; pass target_layer explicitly")
    return last


def gradcam(
    model: nn.Module,
    images: torch.Tensor,
    target_layer: nn.Module | None = None,
    class_idx: int | torch.Tensor | None = None,
    device: str = "auto",
) -> torch.Tensor:
    """Grad-CAM (Selvaraju et al. 2017). Returns (N, H, W) heatmaps in [0, 1] at image size.

    Args:
        target_layer: module whose activations are used; default the last Conv2d.
        class_idx: class per image (int or (N,) tensor); default the predicted class.
    """
    dev = resolve(model, device)
    layer = target_layer or _last_conv(model)
    store: dict[str, torch.Tensor] = {}

    def fwd(mod, inp, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    h = layer.register_forward_hook(fwd)
    x = images.to(dev).float()
    if x.dim() == 3:
        x = x[None]
    try:
        with preserved(model), torch.enable_grad():
            model.eval()
            x = x.detach().requires_grad_(True)
            logits = logits_of(model(x))
            if class_idx is None:
                idx = logits.argmax(1)
            elif isinstance(class_idx, int):
                idx = torch.full((x.shape[0],), class_idx, device=logits.device)
            else:
                idx = class_idx.to(logits.device).long()
            score = logits.gather(1, idx.view(-1, 1)).sum()
            model.zero_grad(set_to_none=True)
            score.backward()
            act, grad = store["act"].detach(), store["grad"].detach()
    finally:
        h.remove()
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * act).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    flat = cam.flatten(1)
    lo = flat.min(1).values.view(-1, 1, 1)
    hi = flat.max(1).values.view(-1, 1, 1)
    return ((cam - lo) / (hi - lo).clamp(min=1e-12)).cpu()


def gradcam_overlay(
    images: torch.Tensor, heatmaps: torch.Tensor, alpha: float = 0.5
) -> torch.Tensor:
    """Blend heatmaps onto images as a single-hue (orange) overlay. Returns (N,3,H,W) in [0,1]."""
    x = images.detach().float().cpu()
    if x.dim() == 3:
        x = x[None]
    if x.shape[1] == 1:
        x = x.repeat(1, 3, 1, 1)
    x = x[:, :3]
    lo = x.flatten(1).min(1).values.view(-1, 1, 1, 1)
    hi = x.flatten(1).max(1).values.view(-1, 1, 1, 1)
    x = (x - lo) / (hi - lo).clamp(min=1e-12)
    hm = heatmaps.float().cpu().unsqueeze(1) * alpha
    color = torch.tensor(OVERLAY_RGB).view(1, 3, 1, 1)
    return (x * (1 - hm) + color * hm).clamp(0, 1)
