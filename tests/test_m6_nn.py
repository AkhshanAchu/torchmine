from __future__ import annotations

import pytest
import torch
import torch.nn.functional as TF

from torchmine import nn as tnn
from torchmine.nn import functional as F

torch.manual_seed(0)
LOGITS = torch.randn(8, 4, requires_grad=True)
TARGETS = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
SEG_LOGITS = torch.randn(2, 3, 5, 5, requires_grad=True)
SEG_T = torch.randint(0, 3, (2, 5, 5))
ML_T = torch.randint(0, 2, (8, 4)).float()


def _cases():
    return [
        (tnn.FocalLoss(), (LOGITS, TARGETS)),
        (tnn.FocalLoss(task="multilabel", alpha=0.25), (LOGITS, ML_T)),
        (tnn.ClassBalancedLoss([50, 20, 10, 5]), (LOGITS, TARGETS)),
        (tnn.ClassBalancedLoss([50, 20, 10, 5], base="ce"), (LOGITS, TARGETS)),
        (tnn.ClassBalancedLoss([50, 20, 10, 5], base="bce"), (LOGITS, TARGETS)),
        (tnn.LDAMLoss([50, 20, 10, 5]), (LOGITS, TARGETS)),
        (tnn.PolyLoss(), (LOGITS, TARGETS)),
        (tnn.AsymmetricLoss(), (LOGITS, ML_T)),
        (tnn.DiceLoss(), (SEG_LOGITS, SEG_T)),
        (tnn.TverskyLoss(0.3, 0.7), (SEG_LOGITS, SEG_T)),
        (tnn.FocalTverskyLoss(), (SEG_LOGITS, SEG_T)),
        (tnn.LovaszSoftmaxLoss(), (SEG_LOGITS, SEG_T)),
        (tnn.DiceCELoss(), (SEG_LOGITS, SEG_T)),
        (tnn.SymmetricCELoss(), (LOGITS, TARGETS)),
        (tnn.GeneralizedCELoss(), (LOGITS, TARGETS)),
    ]


@pytest.mark.parametrize("loss,args", _cases(), ids=lambda v: type(v).__name__)
def test_loss_finite_grads(loss, args):
    out = loss(*args)
    assert out.dim() == 0 and torch.isfinite(out)
    grad = torch.autograd.grad(out, args[0])[0]
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_focal_gamma0_equals_ce():
    assert torch.allclose(
        F.focal_loss(LOGITS, TARGETS, gamma=0), TF.cross_entropy(LOGITS, TARGETS), atol=1e-6
    )
    t = TARGETS.clone()
    t[0] = -100
    assert torch.allclose(F.focal_loss(LOGITS, t, gamma=0), TF.cross_entropy(LOGITS, t), atol=1e-6)
    ml = F.focal_loss(LOGITS, ML_T, gamma=0, task="multilabel")
    assert torch.allclose(ml, TF.binary_cross_entropy_with_logits(LOGITS, ML_T), atol=1e-6)


def test_focal_reference_formula():
    x = torch.tensor([[2.0, 0.5, -1.0]])
    y = torch.tensor([0])
    p = torch.softmax(x, 1)[0, 0]
    ref = -((1 - p) ** 2) * torch.log(p)
    assert torch.allclose(F.focal_loss(x, y, gamma=2), ref, atol=1e-6)


def test_poly_eps0_equals_ce_and_formula():
    assert torch.allclose(
        F.poly1_loss(LOGITS, TARGETS, epsilon=0), TF.cross_entropy(LOGITS, TARGETS), atol=1e-6
    )
    pt = torch.softmax(LOGITS, 1).gather(1, TARGETS[:, None]).squeeze(1)
    ref = TF.cross_entropy(LOGITS, TARGETS) + (1 - pt).mean()
    assert torch.allclose(F.poly1_loss(LOGITS, TARGETS, epsilon=1.0), ref, atol=1e-6)


def test_tversky_half_equals_dice():
    d = F.dice_loss(SEG_LOGITS, SEG_T, smooth=0.0)
    t = F.tversky_loss(SEG_LOGITS, SEG_T, 0.5, 0.5, smooth=0.0)
    assert torch.allclose(d, t, atol=1e-6)


def test_dice_perfect_and_binary():
    onehot = TF.one_hot(SEG_T, 3).permute(0, 3, 1, 2).float() * 50
    assert F.dice_loss(onehot, SEG_T, smooth=0).item() == pytest.approx(0, abs=1e-5)
    b_logits = torch.randn(2, 1, 4, 4)
    b_t = (torch.rand(2, 4, 4) > 0.5).float()
    assert torch.isfinite(tnn.DiceLoss()(b_logits, b_t))
    assert torch.isfinite(tnn.DiceCELoss()(b_logits, b_t))


def test_lovasz_perfect_is_zero():
    onehot = TF.one_hot(SEG_T, 3).permute(0, 3, 1, 2).float() * 1e4
    assert F.lovasz_softmax_loss(onehot, SEG_T).item() == pytest.approx(0, abs=1e-4)


def test_reductions():
    for red, shape in (("none", (8,)), ("sum", ()), ("mean", ())):
        assert tnn.FocalLoss(reduction=red)(LOGITS, TARGETS).shape == shape
        assert tnn.PolyLoss(reduction=red)(LOGITS, TARGETS).shape == shape
        assert tnn.GeneralizedCELoss(reduction=red)(LOGITS, TARGETS).shape == shape
    s = tnn.FocalLoss(reduction="sum")(LOGITS, TARGETS)
    m = tnn.FocalLoss(reduction="mean")(LOGITS, TARGETS)
    assert torch.allclose(s / 8, m)


def test_gce_limits():
    q_small = F.generalized_ce_loss(LOGITS, TARGETS, q=1e-4)
    assert torch.allclose(q_small, TF.cross_entropy(LOGITS, TARGETS), atol=1e-3)


def test_contrastive():
    f = torch.randn(6, 2, 16, requires_grad=True)
    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    for loss in (tnn.SupConLoss()(f, labels), tnn.SupConLoss()(f)):
        assert torch.isfinite(loss) and loss > 0
    a, b = torch.randn(5, 8), torch.randn(5, 8)
    assert tnn.InfoNCELoss()(a, a) < tnn.InfoNCELoss()(a, b)
    sig = tnn.SigmoidContrastiveLoss()
    out = sig(a, b)
    out.backward()
    assert sig.t.grad is not None and sig.b.grad is not None


def test_margin_heads():
    emb = torch.randn(4, 16)
    y = torch.tensor([0, 1, 2, 3])
    for head in (tnn.ArcFace(16, 5), tnn.CosFace(16, 5)):
        logits = head(emb, y)
        plain = head(emb)
        assert logits.shape == (4, 5)
        assert (logits.gather(1, y[:, None]) <= plain.gather(1, y[:, None]) + 1e-4).all()
        loss = TF.cross_entropy(logits, y)
        loss.backward()
        assert head.weight.grad is not None


def test_activations():
    x = torch.randn(2, 5, 8)
    for m in (tnn.SwiGLU(8, 16), tnn.GeGLU(8, 16, 4), tnn.ReGLU(8, 16)):
        out = m(x)
        assert out.shape[:-1] == x.shape[:-1]
    assert tnn.GeGLU(8, 16, 4)(x).shape[-1] == 4
    assert torch.equal(tnn.SquaredReLU()(torch.tensor([-1.0, 2.0])), torch.tensor([0.0, 4.0]))
    sr = tnn.StarReLU()
    assert len(list(sr.parameters())) == 2
    assert len(list(tnn.StarReLU(learnable=False).parameters())) == 0
    sn = tnn.Snake(5)
    y = sn(x)
    assert y.shape == x.shape
    ref = x + torch.sin(x) ** 2
    assert torch.allclose(y, ref, atol=1e-5)


def test_compile_smoke():
    if not hasattr(torch, "compile"):
        pytest.skip("no torch.compile")
    try:
        fn = torch.compile(tnn.FocalLoss(), backend="eager")
        out = fn(LOGITS.detach(), TARGETS)
    except Exception as e:
        pytest.skip(f"torch.compile unavailable: {e}")
    assert torch.isfinite(out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_amp_fp16_cuda():
    x = LOGITS.detach().cuda()
    y = TARGETS.cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        for loss in (tnn.FocalLoss(), tnn.PolyLoss(), tnn.LDAMLoss([5, 4, 3, 2]).cuda()):
            assert torch.isfinite(loss(x.half(), y))


def test_amp_bf16_cpu():
    with torch.autocast("cpu", dtype=torch.bfloat16):
        x = torch.nn.Linear(4, 4)(LOGITS.detach())
        out = tnn.FocalLoss()(x, TARGETS)
    assert out.dtype == torch.float32 and torch.isfinite(out)
