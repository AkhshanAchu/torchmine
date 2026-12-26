"""Pure-function losses and activations. Formulas: docs/losses.md, docs/activations.md."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

_EPS = 1e-7


def _reduce(loss: Tensor, reduction: str, valid: Tensor | None = None) -> Tensor:
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    if reduction == "mean":
        if valid is not None:
            return loss.sum() / valid.sum().clamp(min=1)
        return loss.mean()
    raise ValueError(f"reduction must be 'mean', 'sum' or 'none', got {reduction!r}")


def _gather_target(logp: Tensor, targets: Tensor, ignore_index: int) -> tuple[Tensor, Tensor]:
    valid = targets != ignore_index
    safe = torch.where(valid, targets, torch.zeros_like(targets)).long()
    lp = logp.gather(1, safe.unsqueeze(1)).squeeze(1)
    return lp, valid


def focal_loss(
    logits: Tensor,
    targets: Tensor,
    gamma: float = 2.0,
    alpha: float | Tensor | None = None,
    reduction: str = "mean",
    ignore_index: int = -100,
    task: str = "multiclass",
) -> Tensor:
    """Focal loss (Lin et al. 2017). multiclass: (N,C,*) logits + (N,*) long targets;
    binary/multilabel: logits and float targets of the same shape."""
    x = logits.float()
    if task == "multiclass":
        logp = F.log_softmax(x, dim=1)
        lp, valid = _gather_target(logp, targets, ignore_index)
        pt = lp.exp()
        loss = -((1 - pt).clamp(min=0) ** gamma) * lp
        if alpha is not None:
            a = torch.as_tensor(alpha, dtype=x.dtype, device=x.device)
            if a.dim() == 0:
                raise ValueError("multiclass focal alpha must be a per-class tensor")
            safe = torch.where(valid, targets, torch.zeros_like(targets)).long()
            loss = loss * a[safe]
        loss = loss * valid
        return _reduce(loss, reduction, valid)
    t = targets.float().reshape(x.shape)
    ce = F.binary_cross_entropy_with_logits(x, t, reduction="none")
    p = torch.sigmoid(x)
    p_t = p * t + (1 - p) * (1 - t)
    loss = ce * (1 - p_t).clamp(min=0) ** gamma
    if alpha is not None:
        a = torch.as_tensor(alpha, dtype=x.dtype, device=x.device)
        loss = loss * (a * t + (1 - a) * (1 - t))
    return _reduce(loss, reduction)


def effective_number_weights(samples_per_class: Tensor | list, beta: float = 0.999) -> Tensor:
    """Cui et al. 2019 weights (1-β)/(1-β^n), normalized to sum to the number of classes."""
    n = torch.as_tensor(samples_per_class, dtype=torch.float64).clamp(min=1)
    w = (1 - beta) / (1 - beta**n)
    return (w / w.sum() * len(n)).float()


def class_balanced_loss(
    logits: Tensor,
    targets: Tensor,
    samples_per_class: Tensor | list,
    beta: float = 0.999,
    base: str = "focal",
    gamma: float = 2.0,
    reduction: str = "mean",
    ignore_index: int = -100,
) -> Tensor:
    """Class-balanced loss (Cui et al. 2019) over focal, CE or BCE."""
    w = effective_number_weights(samples_per_class, beta).to(logits.device)
    if base == "focal":
        return focal_loss(logits, targets, gamma, w, reduction, ignore_index)
    if base == "ce":
        x = logits.float()
        loss = F.cross_entropy(x, targets, weight=w, reduction="none", ignore_index=ignore_index)
        valid = targets != ignore_index
        return _reduce(loss, reduction, valid)
    if base == "bce":
        x = logits.float()
        t = targets.float()
        if t.dim() == 1:
            t = F.one_hot(t.long(), x.shape[1]).float()
        loss = F.binary_cross_entropy_with_logits(x, t, reduction="none") * w
        return _reduce(loss, reduction)
    raise ValueError("base must be 'focal', 'ce' or 'bce'")


def ldam_margins(samples_per_class: Tensor | list, max_m: float = 0.5) -> Tensor:
    n = torch.as_tensor(samples_per_class, dtype=torch.float64).clamp(min=1)
    m = 1.0 / n.pow(0.25)
    return (m * (max_m / m.max())).float()


def ldam_loss(
    logits: Tensor,
    targets: Tensor,
    margins: Tensor,
    s: float = 30.0,
    weight: Tensor | None = None,
    reduction: str = "mean",
    ignore_index: int = -100,
) -> Tensor:
    """LDAM (Cao et al. 2019): subtract a class-dependent margin from the target logit."""
    x = logits.float()
    valid = targets != ignore_index
    safe = torch.where(valid, targets, torch.zeros_like(targets)).long()
    m = margins.to(x.device)[safe]
    onehot = F.one_hot(safe, x.shape[1]).to(x.dtype)
    x = x - onehot * m.unsqueeze(1)
    loss = F.cross_entropy(s * x, safe, weight=weight, reduction="none") * valid
    return _reduce(loss, reduction, valid)


def poly1_loss(
    logits: Tensor,
    targets: Tensor,
    epsilon: float = 1.0,
    label_smoothing: float = 0.0,
    reduction: str = "mean",
    ignore_index: int = -100,
) -> Tensor:
    """Poly-1 (Leng et al. 2022): CE + ε·(1 − p_t). (N,C,*) logits, (N,*) long targets."""
    x = logits.float()
    valid = targets != ignore_index
    safe = torch.where(valid, targets, torch.zeros_like(targets)).long()
    ce = F.cross_entropy(x, safe, reduction="none", label_smoothing=label_smoothing)
    probs = F.softmax(x, dim=1)
    onehot = F.one_hot(safe, x.shape[1]).movedim(-1, 1).to(x.dtype)
    if label_smoothing:
        onehot = onehot * (1 - label_smoothing) + label_smoothing / x.shape[1]
    pt = (onehot * probs).sum(1)
    loss = (ce + epsilon * (1 - pt)) * valid
    return _reduce(loss, reduction, valid)


def asymmetric_loss(
    logits: Tensor,
    targets: Tensor,
    gamma_neg: float = 4.0,
    gamma_pos: float = 0.0,
    clip: float = 0.05,
    reduction: str = "mean",
) -> Tensor:
    """ASL (Ridnik et al. 2021) for multi-label logits (N,C) and {0,1} targets (N,C)."""
    x = logits.float()
    t = targets.float()
    p = torch.sigmoid(x)
    p_neg = 1 - p
    if clip and clip > 0:
        p_neg = (p_neg + clip).clamp(max=1)
    loss = t * torch.log(p.clamp(min=_EPS)) + (1 - t) * torch.log(p_neg.clamp(min=_EPS))
    if gamma_neg > 0 or gamma_pos > 0:
        pt = p * t + p_neg * (1 - t)
        g = gamma_pos * t + gamma_neg * (1 - t)
        loss = loss * torch.pow((1 - pt).clamp(min=0), g)
    return _reduce(-loss, reduction)


def _seg_probs_onehot(
    logits: Tensor, targets: Tensor, from_logits: bool, ignore_index: int | None
) -> tuple[Tensor, Tensor, Tensor]:
    x = logits.float()
    if x.shape[1] == 1:
        p = torch.sigmoid(x) if from_logits else x
        t = targets.float().reshape(p.shape)
        valid = torch.ones_like(t)
        if ignore_index is not None:
            valid = (targets.reshape(p.shape) != ignore_index).float()
            t = t * valid
        return p * valid, t, valid
    p = F.softmax(x, dim=1) if from_logits else x
    tgt = targets.long()
    valid = torch.ones_like(tgt, dtype=p.dtype)
    if ignore_index is not None:
        valid = (tgt != ignore_index).to(p.dtype)
        tgt = torch.where(tgt == ignore_index, torch.zeros_like(tgt), tgt)
    onehot = F.one_hot(tgt, x.shape[1]).movedim(-1, 1).to(p.dtype)
    v = valid.unsqueeze(1)
    return p * v, onehot * v, v


def _sum_dims(t: Tensor) -> tuple[int, ...]:
    return (0, *range(2, t.dim()))


def tversky_index(
    logits: Tensor,
    targets: Tensor,
    alpha: float = 0.5,
    beta: float = 0.5,
    smooth: float = 1.0,
    from_logits: bool = True,
    ignore_index: int | None = None,
) -> Tensor:
    """Per-class Tversky index TP/(TP + α·FP + β·FN), batch-level, smoothed."""
    p, t, _ = _seg_probs_onehot(logits, targets, from_logits, ignore_index)
    dims = _sum_dims(p)
    tp = (p * t).sum(dims)
    fp = (p * (1 - t)).sum(dims)
    fn = ((1 - p) * t).sum(dims)
    return (tp + smooth) / (tp + alpha * fp + beta * fn + smooth).clamp(min=_EPS)


def dice_loss(
    logits: Tensor,
    targets: Tensor,
    smooth: float = 1.0,
    from_logits: bool = True,
    ignore_index: int | None = None,
    reduction: str = "mean",
) -> Tensor:
    """1 − Dice per class; (N,C,H,W) logits + (N,H,W) long, or (N,1,H,W) + float targets.
    reduction applies over classes."""
    p, t, _ = _seg_probs_onehot(logits, targets, from_logits, ignore_index)
    dims = _sum_dims(p)
    inter = (p * t).sum(dims)
    card = p.sum(dims) + t.sum(dims)
    dice = (2 * inter + smooth) / (card + smooth).clamp(min=_EPS)
    return _reduce(1 - dice, reduction)


def tversky_loss(
    logits: Tensor,
    targets: Tensor,
    alpha: float = 0.5,
    beta: float = 0.5,
    smooth: float = 1.0,
    from_logits: bool = True,
    ignore_index: int | None = None,
    reduction: str = "mean",
) -> Tensor:
    """1 − Tversky index per class (Salehi et al. 2017)."""
    ti = tversky_index(logits, targets, alpha, beta, smooth, from_logits, ignore_index)
    return _reduce(1 - ti, reduction)


def focal_tversky_loss(
    logits: Tensor,
    targets: Tensor,
    alpha: float = 0.7,
    beta: float = 0.3,
    gamma: float = 0.75,
    smooth: float = 1.0,
    from_logits: bool = True,
    ignore_index: int | None = None,
    reduction: str = "mean",
) -> Tensor:
    """(1 − Tversky)^γ per class (Abraham & Khan 2019)."""
    ti = tversky_index(logits, targets, alpha, beta, smooth, from_logits, ignore_index)
    return _reduce((1 - ti).clamp(min=0) ** gamma, reduction)


def _lovasz_grad(gt_sorted: Tensor) -> Tensor:
    gts = gt_sorted.sum()
    inter = gts - gt_sorted.cumsum(0)
    union = gts + (1 - gt_sorted).cumsum(0)
    jac = 1.0 - inter / union
    if gt_sorted.numel() > 1:
        jac[1:] = jac[1:] - jac[:-1]
    return jac


def lovasz_softmax_loss(
    logits: Tensor,
    targets: Tensor,
    classes: str = "present",
    ignore_index: int | None = None,
    from_logits: bool = True,
    reduction: str = "mean",
) -> Tensor:
    """Lovász-Softmax (Berman et al. 2018): convex surrogate of per-class IoU."""
    x = logits.float()
    p = F.softmax(x, dim=1) if from_logits else x
    C = p.shape[1]
    p = p.movedim(1, -1).reshape(-1, C)
    t = targets.reshape(-1).long()
    if ignore_index is not None:
        keep = t != ignore_index
        p, t = p[keep], t[keep]
    losses = []
    for c in range(C):
        fg = (t == c).float()
        if classes == "present" and fg.sum() == 0:
            continue
        err = (fg - p[:, c]).abs()
        err_sorted, perm = torch.sort(err, descending=True)
        losses.append(torch.dot(err_sorted, _lovasz_grad(fg[perm])))
    if not losses:
        return p.sum() * 0.0
    return _reduce(torch.stack(losses), reduction)


def dice_ce_loss(
    logits: Tensor,
    targets: Tensor,
    dice_weight: float = 0.5,
    smooth: float = 1.0,
    ignore_index: int | None = None,
) -> Tensor:
    """dice_weight·Dice + (1 − dice_weight)·CE (BCE for one channel)."""
    d = dice_loss(logits, targets, smooth, True, ignore_index)
    x = logits.float()
    if x.shape[1] == 1:
        t = targets.float().reshape(x.shape)
        if ignore_index is not None:
            valid = (targets.reshape(x.shape) != ignore_index).float()
            ce = (
                F.binary_cross_entropy_with_logits(x, t * valid, reduction="none") * valid
            ).sum() / valid.sum().clamp(min=1)
        else:
            ce = F.binary_cross_entropy_with_logits(x, t)
    else:
        ce = F.cross_entropy(
            x, targets.long(), ignore_index=-100 if ignore_index is None else ignore_index
        )
    return dice_weight * d + (1 - dice_weight) * ce


def symmetric_ce_loss(
    logits: Tensor,
    targets: Tensor,
    alpha: float = 0.1,
    beta: float = 1.0,
    reduction: str = "mean",
    ignore_index: int = -100,
) -> Tensor:
    """SCE (Wang et al. 2019): α·CE + β·reverse-CE, robust to label noise."""
    x = logits.float()
    valid = targets != ignore_index
    safe = torch.where(valid, targets, torch.zeros_like(targets)).long()
    ce = F.cross_entropy(x, safe, reduction="none")
    p = F.softmax(x, dim=1).clamp(min=_EPS, max=1.0)
    onehot = F.one_hot(safe, x.shape[1]).movedim(-1, 1).to(x.dtype).clamp(min=1e-4, max=1.0)
    rce = -(p * torch.log(onehot)).sum(1)
    loss = (alpha * ce + beta * rce) * valid
    return _reduce(loss, reduction, valid)


def generalized_ce_loss(
    logits: Tensor,
    targets: Tensor,
    q: float = 0.7,
    reduction: str = "mean",
    ignore_index: int = -100,
) -> Tensor:
    """GCE (Zhang & Sabuncu 2018): (1 − p_t^q)/q; q→0 is CE, q=1 is MAE."""
    x = logits.float()
    lp, valid = _gather_target(F.log_softmax(x, dim=1), targets, ignore_index)
    pt = lp.exp().clamp(min=_EPS)
    loss = ((1 - pt.pow(q)) / q) * valid
    return _reduce(loss, reduction, valid)


def supcon_loss(
    features: Tensor,
    labels: Tensor | None = None,
    temperature: float = 0.07,
    reduction: str = "mean",
) -> Tensor:
    """SupCon (Khosla et al. 2020). features (N, views, D); labels (N,) or None (SimCLR)."""
    f = F.normalize(features.float(), dim=-1)
    N, V, _ = f.shape
    z = f.transpose(0, 1).reshape(N * V, -1)
    if labels is None:
        ids = torch.arange(N, device=f.device)
    else:
        ids = labels.reshape(-1).to(f.device)
    ids = ids.repeat(V)
    sim = z @ z.T / temperature
    self_mask = torch.eye(N * V, dtype=torch.bool, device=f.device)
    sim = sim.masked_fill(self_mask, float("-inf"))
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (ids[:, None] == ids[None, :]) & ~self_mask
    pos_cnt = pos.sum(1)
    mean_pos = torch.where(pos, log_prob, torch.zeros_like(log_prob)).sum(1) / pos_cnt.clamp(min=1)
    loss = -mean_pos
    has = pos_cnt > 0
    if reduction == "none":
        return loss.view(V, N).mean(0)
    return _reduce(loss[has], reduction)


def info_nce_loss(
    a: Tensor, b: Tensor, temperature: float = 0.07, symmetric: bool = True, reduction: str = "mean"
) -> Tensor:
    """InfoNCE over aligned pairs (a[i], b[i]); other rows are negatives. a, b: (N, D)."""
    a = F.normalize(a.float(), dim=-1)
    b = F.normalize(b.float(), dim=-1)
    logits = a @ b.T / temperature
    labels = torch.arange(a.shape[0], device=a.device)
    loss = F.cross_entropy(logits, labels, reduction="none")
    if symmetric:
        loss = 0.5 * (loss + F.cross_entropy(logits.T, labels, reduction="none"))
    return _reduce(loss, reduction)


def sigmoid_contrastive_loss(
    a: Tensor, b: Tensor, t: Tensor, bias: Tensor, reduction: str = "mean"
) -> Tensor:
    """SigLIP (Zhai et al. 2023): pairwise sigmoid loss; `t` is the log-temperature."""
    a = F.normalize(a.float(), dim=-1)
    b = F.normalize(b.float(), dim=-1)
    logits = a @ b.T * t.exp() + bias
    n = a.shape[0]
    z = 2 * torch.eye(n, device=a.device) - 1
    loss = -F.logsigmoid(z * logits).sum(1)
    return _reduce(loss, reduction)


def arcface_logits(
    emb: Tensor, weight: Tensor, labels: Tensor | None, s: float = 64.0, m: float = 0.5
) -> Tensor:
    """ArcFace (Deng et al. 2019): s·cos(θ + m) on the target class."""
    cos = F.linear(F.normalize(emb.float(), dim=-1), F.normalize(weight.float(), dim=-1))
    if labels is None:
        return s * cos
    cos = cos.clamp(-1 + _EPS, 1 - _EPS)
    sin = torch.sqrt(1 - cos**2)
    phi = cos * math.cos(m) - sin * math.sin(m)
    # past θ = π − m, cos(θ+m) is non-monotonic; use the CosFace-style fallback
    phi = torch.where(cos > math.cos(math.pi - m), phi, cos - math.sin(math.pi - m) * m)
    onehot = F.one_hot(labels.long(), cos.shape[1]).to(cos.dtype)
    return s * (onehot * phi + (1 - onehot) * cos)


def cosface_logits(
    emb: Tensor, weight: Tensor, labels: Tensor | None, s: float = 64.0, m: float = 0.35
) -> Tensor:
    """CosFace (Wang et al. 2018): s·(cos θ − m) on the target class."""
    cos = F.linear(F.normalize(emb.float(), dim=-1), F.normalize(weight.float(), dim=-1))
    if labels is None:
        return s * cos
    onehot = F.one_hot(labels.long(), cos.shape[1]).to(cos.dtype)
    return s * (cos - m * onehot)


def swiglu(a: Tensor, b: Tensor) -> Tensor:
    return F.silu(a) * b


def geglu(a: Tensor, b: Tensor) -> Tensor:
    return F.gelu(a) * b


def reglu(a: Tensor, b: Tensor) -> Tensor:
    return F.relu(a) * b


def squared_relu(x: Tensor) -> Tensor:
    return F.relu(x).square()


def star_relu(x: Tensor, scale: Tensor | float = 0.8944, bias: Tensor | float = -0.4472) -> Tensor:
    """StarReLU (Yu et al. 2022): s·relu(x)² + b."""
    return scale * F.relu(x).square() + bias


def snake(x: Tensor, alpha: Tensor | float = 1.0) -> Tensor:
    """Snake (Liu et al. 2020): x + sin²(αx)/α."""
    if isinstance(alpha, Tensor) and alpha.dim() == 1 and x.dim() > 2:
        alpha = alpha.view(1, -1, *([1] * (x.dim() - 2)))
    return x + torch.sin(alpha * x).square() / (alpha + 1e-9)


def rational(x: Tensor, numerator: Tensor, denominator: Tensor) -> Tensor:
    """Safe Padé activation (Molina et al. 2020): Σaₖxᵏ / (1 + Σₖ≥₁|bₖ||x|ᵏ)."""
    dtype = x.dtype
    x = x.float() if dtype in (torch.float16, torch.bfloat16) else x
    num = torch.zeros_like(x)
    for a in reversed(numerator.to(x.dtype).unbind(-1)):
        num = num * x + a
    ax = x.abs()
    den = torch.zeros_like(x)
    for b in reversed(denominator.to(x.dtype).abs().unbind(-1)):
        den = (den + b) * ax
    return (num / (1 + den)).to(dtype)


def spline_activation(
    x: Tensor, coeffs: Tensor, grid: Tensor, order: int, base: Tensor | None = None
) -> Tensor:
    """base + Σ cⱼBⱼ(x) for x (..., R) with B-spline knots (R, G+2k+1) and coeffs (R, G+k)."""
    from torchmine.nn.layers._bspline import bspline_basis

    out = (bspline_basis(x, grid.to(x.dtype), order) * coeffs.to(x.dtype)).sum(-1)
    return out if base is None else out + base
