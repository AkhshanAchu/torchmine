from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as TF

import torchmine as tm
from torchmine import nn as tnn
from torchmine.nn import functional as F
from torchmine.nn.layers._bspline import bspline_basis, uniform_grid


def img(c=8, h=8, w=8, n=2):
    return (torch.randn(n, c, h, w),)


def tok(length=6, d=16, n=2):
    return (torch.randn(n, length, d),)


def graph(n=7, f=5):
    x = torch.randn(n, f)
    src = torch.tensor([0, 1, 2, 3, 4, 5, 6, 0, 2, 4])
    dst = torch.tensor([1, 2, 3, 4, 5, 6, 0, 3, 5, 1])
    return x, torch.stack([src, dst])


CASES = {
    "KANLinear": (lambda: tnn.KANLinear(5, 3), lambda: (torch.randn(4, 5),), (4, 3)),
    "KANLinear_3d": (lambda: tnn.KANLinear(5, 3, 4, 2), lambda: (torch.randn(2, 4, 5),), (2, 4, 3)),
    "KAN": (lambda: tnn.KAN([5, 8, 2]), lambda: (torch.randn(4, 5),), (4, 2)),
    "ChebyKANLinear": (lambda: tnn.ChebyKANLinear(5, 3, 4), lambda: (torch.randn(4, 5),), (4, 3)),
    "LegendreKANLinear": (
        lambda: tnn.LegendreKANLinear(5, 3),
        lambda: (torch.randn(4, 5),),
        (4, 3),
    ),
    "WavKANLinear": (lambda: tnn.WavKANLinear(5, 3), lambda: (torch.randn(4, 5),), (4, 3)),
    "WavKAN_morlet": (
        lambda: tnn.WavKANLinear(5, 3, "morlet"),
        lambda: (torch.randn(4, 5),),
        (4, 3),
    ),
    "WavKAN_dog": (lambda: tnn.WavKANLinear(5, 3, "dog"), lambda: (torch.randn(4, 5),), (4, 3)),
    "SplineActivation": (lambda: tnn.SplineActivation(), lambda: img(), (2, 8, 8, 8)),
    "SplineActivation_ch": (lambda: tnn.SplineActivation(8, degree=1), lambda: img(), (2, 8, 8, 8)),
    "RationalActivation": (lambda: tnn.RationalActivation(), lambda: img(), (2, 8, 8, 8)),
    "RationalActivation_ch": (
        lambda: tnn.RationalActivation("gelu", channels=8),
        lambda: img(),
        (2, 8, 8, 8),
    ),
    "DepthwiseSeparableConv2d": (
        lambda: tnn.DepthwiseSeparableConv2d(8, 12, stride=2),
        lambda: img(),
        (2, 12, 4, 4),
    ),
    "WSConv2d": (lambda: tnn.WSConv2d(8, 4, 3, padding=1), lambda: img(), (2, 4, 8, 8)),
    "MixConv2d": (lambda: tnn.MixConv2d(8, (3, 5, 7)), lambda: img(), (2, 8, 8, 8)),
    "LargeKernelConv2d": (lambda: tnn.LargeKernelConv2d(8, 7, 2), lambda: img(), (2, 8, 8, 8)),
    "GhostConv2d": (lambda: tnn.GhostConv2d(8, 11), lambda: img(), (2, 11, 8, 8)),
    "PartialConv2d": (lambda: tnn.PartialConv2d(8), lambda: img(), (2, 8, 8, 8)),
    "OctaveConv2d_first": (
        lambda: tnn.OctaveConv2d(8, 8, alpha_in=0.0),
        lambda: img(),
        [(2, 4, 8, 8), (2, 4, 4, 4)],
    ),
    "OctaveConv2d_mid": (
        lambda: tnn.OctaveConv2d(8, 6),
        lambda: ((torch.randn(2, 4, 8, 8), torch.randn(2, 4, 4, 4)),),
        [(2, 3, 8, 8), (2, 3, 4, 4)],
    ),
    "OctaveConv2d_last": (
        lambda: tnn.OctaveConv2d(8, 6, alpha_out=0.0),
        lambda: ((torch.randn(2, 4, 8, 8), torch.randn(2, 4, 4, 4)),),
        (2, 6, 8, 8),
    ),
    "CDConv2d": (lambda: tnn.CDConv2d(8, 4, stride=2), lambda: img(), (2, 4, 4, 4)),
    "PDC_cd": (lambda: tnn.PixelDifferenceConv2d(8, 4, "cd"), lambda: img(), (2, 4, 8, 8)),
    "PDC_ad": (lambda: tnn.PixelDifferenceConv2d(8, 4, "ad"), lambda: img(), (2, 4, 8, 8)),
    "PDC_rd": (
        lambda: tnn.PixelDifferenceConv2d(8, 4, "rd", groups=2),
        lambda: img(),
        (2, 4, 8, 8),
    ),
    "RepVGGBlock": (lambda: tnn.RepVGGBlock(8, 8), lambda: img(), (2, 8, 8, 8)),
    "RepVGGBlock_down": (lambda: tnn.RepVGGBlock(8, 16, stride=2), lambda: img(), (2, 16, 4, 4)),
    "CondConv2d": (lambda: tnn.CondConv2d(8, 6, groups=2), lambda: img(), (2, 6, 8, 8)),
    "DynamicConv2d": (lambda: tnn.DynamicConv2d(8, 6, stride=2), lambda: img(), (2, 6, 4, 4)),
    "ODConv2d": (lambda: tnn.ODConv2d(8, 6), lambda: img(), (2, 6, 8, 8)),
    "Involution2d": (lambda: tnn.Involution2d(8, 3, group_channels=4), lambda: img(), (2, 8, 8, 8)),
    "Involution2d_s2": (lambda: tnn.Involution2d(8, 3, stride=2), lambda: img(), (2, 8, 4, 4)),
    "DeformConv2d": (lambda: tnn.DeformConv2d(8, 6), lambda: img(), (2, 6, 8, 8)),
    "DeformConv2d_v1_s2": (
        lambda: tnn.DeformConv2d(8, 6, stride=2, groups=2, offset_groups=2, modulated=False),
        lambda: img(),
        (2, 6, 4, 4),
    ),
    "DynamicSnakeConv2d_x": (
        lambda: tnn.DynamicSnakeConv2d(8, 6, 5, "x"),
        lambda: img(8, 7, 9),
        (2, 6, 7, 9),
    ),
    "DynamicSnakeConv2d_y": (
        lambda: tnn.DynamicSnakeConv2d(8, 6, 3, "y", extend_scope=2.0, bias=False),
        lambda: img(),
        (2, 6, 8, 8),
    ),
    "DynamicSnakeBlock": (lambda: tnn.DynamicSnakeBlock(8, 12, 5), lambda: img(), (2, 12, 8, 8)),
    "SEBlock": (lambda: tnn.SEBlock(8), lambda: img(), (2, 8, 8, 8)),
    "ECA": (lambda: tnn.ECA(8), lambda: img(), (2, 8, 8, 8)),
    "GlobalContextBlock": (lambda: tnn.GlobalContextBlock(8, 4), lambda: img(), (2, 8, 8, 8)),
    "SimAM": (lambda: tnn.SimAM(), lambda: img(), (2, 8, 8, 8)),
    "CoordAttention": (lambda: tnn.CoordAttention(8), lambda: img(8, 6, 10), (2, 8, 6, 10)),
    "TripletAttention": (lambda: tnn.TripletAttention(), lambda: img(), (2, 8, 8, 8)),
    "PSA_parallel": (lambda: tnn.PolarizedSelfAttention(8), lambda: img(), (2, 8, 8, 8)),
    "PSA_sequential": (
        lambda: tnn.PolarizedSelfAttention(8, "sequential"),
        lambda: img(),
        (2, 8, 8, 8),
    ),
    "CrissCrossAttention": (lambda: tnn.CrissCrossAttention(8), lambda: img(8, 5, 7), (2, 8, 5, 7)),
    "AxialAttention2d": (lambda: tnn.AxialAttention2d(8, 2), lambda: img(8, 5, 7), (2, 8, 5, 7)),
    "NeighborhoodAttention2d": (
        lambda: tnn.NeighborhoodAttention2d(8, 2, 3),
        lambda: img(8, 5, 7),
        (2, 8, 5, 7),
    ),
    "ExternalAttention": (lambda: tnn.ExternalAttention(16, 8), lambda: tok(), (2, 6, 16)),
    "FocalModulation": (lambda: tnn.FocalModulation(8), lambda: img(), (2, 8, 8, 8)),
    "CrossCovarianceAttention": (
        lambda: tnn.CrossCovarianceAttention(16, 4),
        lambda: tok(),
        (2, 6, 16),
    ),
    "MLA": (lambda: tnn.MultiHeadLatentAttention(16, 4), lambda: tok(), (2, 6, 16)),
    "MLA_qlatent_causal": (
        lambda: tnn.MultiHeadLatentAttention(16, 4, 4, q_latent_dim=8, causal=True),
        lambda: tok(),
        (2, 6, 16),
    ),
    "SpectralConv1d": (
        lambda: tnn.SpectralConv1d(4, 6, 5),
        lambda: (torch.randn(2, 4, 16),),
        (2, 6, 16),
    ),
    "SpectralConv2d": (
        lambda: tnn.SpectralConv2d(8, 4, 3, 3),
        lambda: img(8, 9, 10),
        (2, 4, 9, 10),
    ),
    "FNOBlock2d": (lambda: tnn.FNOBlock2d(8, 3, 3), lambda: img(), (2, 8, 8, 8)),
    "AFNO2d": (lambda: tnn.AFNO2d(8, 2), lambda: img(), (2, 8, 8, 8)),
    "AFNO2d_hard": (
        lambda: tnn.AFNO2d(8, 4, hard_thresholding_fraction=0.5, hidden_factor=2),
        lambda: img(8, 6, 6),
        (2, 8, 6, 6),
    ),
    "GlobalFilter2d": (lambda: tnn.GlobalFilter2d(8, 8, 8), lambda: img(), (2, 8, 8, 8)),
    "FourierUnit": (lambda: tnn.FourierUnit(8, 4), lambda: img(), (2, 4, 8, 8)),
    "FFC2d_first": (
        lambda: tnn.FFC2d(8, 8, ratio_in=0.0),
        lambda: img(),
        [(2, 4, 8, 8), (2, 4, 8, 8)],
    ),
    "FFC2d_mid_s2": (
        lambda: tnn.FFC2d(8, 8, stride=2),
        lambda: ((torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8)),),
        [(2, 4, 4, 4), (2, 4, 4, 4)],
    ),
    "FFC2d_last": (
        lambda: tnn.FFC2d(8, 6, ratio_out=0.0),
        lambda: ((torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8)),),
        (2, 6, 8, 8),
    ),
    "GCNConv": (lambda: tnn.GCNConv(5, 4), graph, (7, 4)),
    "GATConv": (lambda: tnn.GATConv(5, 4, heads=2), graph, (7, 8)),
    "GATConv_mean": (lambda: tnn.GATConv(5, 4, heads=3, concat=False), graph, (7, 4)),
    "EdgeConv": (lambda: tnn.EdgeConv(3, 8, k=4), lambda: (torch.randn(2, 3, 10),), (2, 8, 10)),
    "ConvLSTMCell": (lambda: tnn.ConvLSTMCell(4, 6), lambda: img(4, 5, 5), [(2, 6, 5, 5)] * 2),
    "ConvGRUCell": (lambda: tnn.ConvGRUCell(4, 6), lambda: img(4, 5, 5), (2, 6, 5, 5)),
    "ConvLSTM": (
        lambda: tnn.ConvLSTM(4, 6, num_layers=2),
        lambda: (torch.randn(2, 3, 4, 5, 5),),
        [(2, 3, 6, 5, 5), (2, 2, 6, 5, 5), (2, 2, 6, 5, 5)],
    ),
    "ConvGRU": (
        lambda: tnn.ConvGRU(4, 6, batch_first=False),
        lambda: (torch.randn(3, 2, 4, 5, 5),),
        [(3, 2, 6, 5, 5), (1, 2, 6, 5, 5)],
    ),
    "RecurrentConv2d": (lambda: tnn.RecurrentConv2d(8), lambda: img(), (2, 8, 8, 8)),
    "RecurrentResidualBlock": (
        lambda: tnn.RecurrentResidualBlock(8, 4),
        lambda: img(),
        (2, 4, 8, 8),
    ),
    "MixtureOfExperts": (
        lambda: tnn.MixtureOfExperts(16, 4, 2, hidden=8),
        lambda: (torch.randn(4, 16, 16),),
        (4, 16, 16),
    ),
    "MixerBlock": (lambda: tnn.MixerBlock(6, 16), lambda: tok(), (2, 6, 16)),
    "SpatialGatingUnit": (
        lambda: tnn.SpatialGatingUnit(16, 6, causal=True),
        lambda: tok(),
        (2, 6, 8),
    ),
    "GMLPBlock": (lambda: tnn.GMLPBlock(16, 6, 32), lambda: tok(), (2, 6, 16)),
}
IDS = list(CASES)


def _tensors(out) -> list[torch.Tensor]:
    if isinstance(out, torch.Tensor):
        return [out]
    flat = []
    for o in out:
        flat.extend(_tensors(o))
    return flat


def _clone_args(args):
    return tuple(
        a.clone() if isinstance(a, torch.Tensor) else tuple(t.clone() for t in a) for a in args
    )


def _cast_args(args, dtype):
    def cast(t):
        return t.to(dtype) if t.is_floating_point() else t

    return tuple(
        cast(a) if isinstance(a, torch.Tensor) else tuple(cast(t) for t in a) for a in args
    )


def _build(name):
    factory, make_args, shape = CASES[name]
    torch.manual_seed(0)
    return factory(), make_args(), shape


@pytest.mark.parametrize("name", IDS)
def test_layer_shape_finite_and_grads(name):
    layer, args, shape = _build(name)
    original = _clone_args(args)
    out = _tensors(layer(*args))
    shapes = shape if isinstance(shape, list) else [shape]
    assert [tuple(o.shape) for o in out] == [tuple(s) for s in shapes]
    assert all(torch.isfinite(o).all() for o in out)
    for a, b in zip(_tensors(args), _tensors(original)):
        assert torch.equal(a, b), "layer modified its input in place"
    loss = sum(o.float().square().mean() for o in out)
    if isinstance(layer, tnn.MixtureOfExperts):
        loss = loss + layer.aux_loss
    if not list(layer.parameters()):
        assert not loss.requires_grad
        return
    loss.backward()
    for pname, p in layer.named_parameters():
        assert p.grad is not None, f"{name}: no grad for {pname}"
        assert torch.isfinite(p.grad).all(), f"{name}: non-finite grad for {pname}"
    assert sum(p.grad.abs().sum() for p in layer.parameters()) > 0


@pytest.mark.parametrize("name", IDS)
def test_layer_input_grad(name):
    layer, args, _ = _build(name)
    args = tuple(
        a.requires_grad_() if isinstance(a, torch.Tensor) and a.is_floating_point() else a
        for a in args
    )
    out = _tensors(layer(*args))
    sum(o.sum() for o in out).backward()
    first = _tensors(args)[0]
    if first.requires_grad:
        assert first.grad is not None and torch.isfinite(first.grad).all()


@pytest.mark.parametrize("name", IDS)
def test_layer_state_dict_deepcopy_and_determinism(name):
    layer, args, _ = _build(name)
    layer.eval()
    with torch.no_grad():
        ref = _tensors(layer(*_clone_args(args)))
        again = _tensors(layer(*_clone_args(args)))
        torch.manual_seed(123)
        fresh = CASES[name][0]().eval()
        fresh.load_state_dict(layer.state_dict())
        loaded = _tensors(fresh(*_clone_args(args)))
        copied = _tensors(copy.deepcopy(layer)(*_clone_args(args)))
    for r, a, b, c in zip(ref, again, loaded, copied):
        assert torch.equal(r, a)
        assert torch.allclose(r, b, atol=1e-6)
        assert torch.allclose(r, c, atol=1e-6)


@pytest.mark.parametrize("name", IDS)
def test_layer_float64_and_batch_one(name):
    layer, args, _ = _build(name)
    layer = layer.double().eval()
    with torch.no_grad():
        out = _tensors(layer(*_cast_args(args, torch.float64)))
    assert all(o.dtype == torch.float64 and torch.isfinite(o).all() for o in out)
    if name.startswith(("GCN", "GAT")):
        return
    one = tuple(
        a[:1] if isinstance(a, torch.Tensor) else tuple(t[:1] for t in a)
        for a in _cast_args(args, torch.float64)
    )
    with torch.no_grad():
        single = _tensors(layer(*one))
    if isinstance(layer, (tnn.ConvLSTM, tnn.ConvGRU)):
        out, single = out[:1], single[:1]
    for full, s in zip(out, single):
        assert torch.allclose(full[:1], s, atol=1e-6), "batch elements interact in eval mode"


@pytest.mark.parametrize("name", IDS)
def test_layer_bf16_autocast_cpu(name):
    layer, args, _ = _build(name)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = _tensors(layer(*args))
    assert all(torch.isfinite(o.float()).all() for o in out)


@pytest.mark.parametrize("name", IDS)
def test_layer_memory_layout_independent(name):
    layer, args, _ = _build(name)
    if not (len(args) == 1 and isinstance(args[0], torch.Tensor)):
        return
    layer.eval()
    x = args[0]
    variants = [x.transpose(-1, -2).contiguous().transpose(-1, -2)]
    if x.dim() == 4:
        variants.append(x.contiguous(memory_format=torch.channels_last))
    with torch.no_grad():
        ref = _tensors(layer(x))
        for v in variants:
            for a, b in zip(ref, _tensors(layer(v))):
                assert torch.allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("name", IDS)
def test_layer_inference_mode_and_frozen(name):
    layer, args, _ = _build(name)
    layer.eval()
    with torch.inference_mode():
        assert all(torch.isfinite(o).all() for o in _tensors(layer(*args)))
    tm.freeze(layer)
    assert all(not o.requires_grad for o in _tensors(layer(*_clone_args(args))))


def test_moe_unused_experts_get_zero_grad_not_none():
    moe = tnn.MixtureOfExperts(8, num_experts=16, top_k=1, hidden=8)
    moe(torch.randn(2, 8)).sum().backward()
    assert all(p.grad is not None for p in moe.parameters())
    model = nn.Sequential(
        nn.Linear(4, 8), tnn.MixtureOfExperts(8, 16, 1, hidden=8), nn.Linear(8, 3)
    )
    batch = (torch.randn(2, 4), torch.tensor([0, 2]))
    assert tm.grad_check(model, batch, nn.CrossEntropyLoss(), device="cpu", verbose=False).ok


def test_wrong_inputs_raise_clear_errors():
    with pytest.raises(ValueError, match="channels"):
        tnn.SEBlock(8)(torch.randn(2, 4, 5, 5))
    with pytest.raises(ValueError, match="4-D"):
        tnn.DeformConv2d(3, 4)(torch.randn(3, 5, 5))
    with pytest.raises(ValueError, match="dim -1"):
        tnn.KANLinear(4, 2)(torch.randn(3, 5))
    with pytest.raises(ValueError, match="tuple"):
        tnn.OctaveConv2d(8, 8)(torch.randn(2, 8, 8, 8))
    with pytest.raises(ValueError, match="kernel_size"):
        tnn.NeighborhoodAttention2d(8, 2, 7)(torch.randn(1, 8, 5, 5))
    with pytest.raises(ValueError, match="built for"):
        tnn.GlobalFilter2d(4, 8, 8)(torch.randn(1, 4, 6, 6))
    with pytest.raises(ValueError, match="tokens"):
        tnn.MixerBlock(6, 16)(torch.randn(2, 5, 16))
    with pytest.raises(ValueError, match="outside"):
        tnn.GCNConv(3, 2)(torch.randn(3, 3), torch.tensor([[0, 1], [1, 5]]))
    with pytest.raises(ValueError, match="edge_index"):
        tnn.GATConv(3, 2)(torch.randn(3, 3), torch.tensor([0, 1, 2]))
    with pytest.raises(TypeError):
        tnn.SimAM()([1, 2, 3])


@pytest.mark.parametrize(
    "build",
    [
        lambda: tnn.KANLinear(0, 3),
        lambda: tnn.KANLinear(3, 3, grid_range=(1, -1)),
        lambda: tnn.KAN([3]),
        lambda: tnn.ChebyKANLinear(3, 3, degree=0),
        lambda: tnn.WavKANLinear(3, 3, "haar"),
        lambda: tnn.SplineActivation(init="nope"),
        lambda: tnn.SplineActivation(x_range=(2, 2)),
        lambda: tnn.RationalActivation("gelu", degrees=(3, 2)),
        lambda: tnn.RationalActivation("softplus"),
        lambda: tnn.DepthwiseSeparableConv2d(4, 4, kernel_size=4),
        lambda: tnn.MixConv2d(2, (3, 5, 7)),
        lambda: tnn.LargeKernelConv2d(4, 5, 3),
        lambda: tnn.GhostConv2d(4, 4, ratio=1),
        lambda: tnn.PartialConv2d(4, n_div=8),
        lambda: tnn.OctaveConv2d(4, 4, alpha_in=1.0),
        lambda: tnn.OctaveConv2d(4, 4, stride=3),
        lambda: tnn.CDConv2d(4, 4, theta=1.5),
        lambda: tnn.PixelDifferenceConv2d(4, 4, "xx"),
        lambda: tnn.RepVGGBlock(4, 6, groups=4),
        lambda: tnn.CondConv2d(5, 4, groups=2),
        lambda: tnn.DynamicConv2d(4, 4, temperature=0),
        lambda: tnn.Involution2d(12, group_channels=5),
        lambda: tnn.DeformConv2d(6, 4, offset_groups=4),
        lambda: tnn.DynamicSnakeConv2d(4, 4, kernel_size=4),
        lambda: tnn.DynamicSnakeConv2d(4, 4, kernel_size=1),
        lambda: tnn.DynamicSnakeConv2d(4, 4, morph="z"),
        lambda: tnn.DynamicSnakeConv2d(4, 4, extend_scope=0),
        lambda: tnn.ECA(8, kernel_size=2),
        lambda: tnn.PolarizedSelfAttention(4, "both"),
        lambda: tnn.AxialAttention2d(10, 4),
        lambda: tnn.NeighborhoodAttention2d(8, 2, 4),
        lambda: tnn.FocalModulation(8, focal_factor=3),
        lambda: tnn.MultiHeadLatentAttention(10, 3),
        lambda: tnn.AFNO2d(10, 4),
        lambda: tnn.FFC2d(4, 4, ratio_out=1.0),
        lambda: tnn.GATConv(4, 4, heads=0),
        lambda: tnn.EdgeConv(3, 4, k=0),
        lambda: tnn.ConvLSTM(3, 4, num_layers=0),
        lambda: tnn.MixtureOfExperts(8, 2, 3),
        lambda: tnn.SpatialGatingUnit(7, 4),
        lambda: tnn.GMLPBlock(8, 4, hidden=9),
    ],
)
def test_bad_constructor_args_raise(build):
    with pytest.raises(ValueError):
        build()


# ---- exact equivalences against references -------------------------------------------


def test_bspline_partition_of_unity_and_kan_grid():
    grid = uniform_grid(6, 3, -1.0, 1.0, rows=2)
    x = torch.rand(50, 2) * 1.98 - 0.99
    b = bspline_basis(x, grid, 3)
    assert b.shape == (50, 2, 9)
    assert torch.allclose(b.sum(-1), torch.ones(50, 2), atol=1e-5)
    assert (b >= 0).all()


def test_kan_spline_zero_is_base_path():
    layer = tnn.KANLinear(4, 3)
    nn.init.zeros_(layer.spline_weight)
    x = torch.randn(5, 4)
    assert torch.allclose(layer(x), TF.linear(TF.silu(x), layer.base_weight), atol=1e-6)
    assert layer.regularization_loss() >= 0


def test_kan_learns_nonlinear_function():
    torch.manual_seed(0)
    x = torch.rand(256, 2) * 2 - 1
    y = torch.sin(math.pi * x[:, :1]) + x[:, 1:] ** 2
    model = tnn.KAN([2, 5, 1], grid_size=5)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = None
    for _ in range(300):
        loss = TF.mse_loss(model(x), y)
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05 * first
    assert torch.isfinite(model.regularization_loss())


def test_polynomial_kan_bases():
    x = torch.linspace(-0.9, 0.9, 11)
    cheb = tnn.ChebyKANLinear(1, 1, degree=5).basis(x)
    leg = tnn.LegendreKANLinear(1, 1, degree=4).basis(x)
    theta = torch.arccos(x)
    for k, t in enumerate(cheb):
        assert torch.allclose(t, torch.cos(k * theta), atol=1e-5)
    p4 = (35 * x**4 - 30 * x**2 + 3) / 8
    assert torch.allclose(leg[4], p4, atol=1e-5)
    assert len(tnn.ChebyKANLinear(2, 2, degree=1).basis(x)) == 2


@pytest.mark.parametrize("init", ["silu", "gelu", "relu", "tanh", "identity", "zero"])
def test_spline_activation_starts_equal_to_base(init):
    ref = {
        "silu": TF.silu,
        "gelu": TF.gelu,
        "relu": TF.relu,
        "tanh": torch.tanh,
        "identity": lambda t: t,
        "zero": torch.zeros_like,
    }[init]
    x = torch.randn(4, 3, 5) * 4
    for act in (tnn.SplineActivation(init=init), tnn.SplineActivation(3, init=init)):
        assert torch.allclose(act(x), ref(x))


def test_spline_activation_is_trainable_and_per_channel():
    torch.manual_seed(0)
    x = torch.linspace(-2.5, 2.5, 200).view(-1, 1).repeat(1, 2)
    target = torch.stack([torch.sin(3 * x[:, 0]), x[:, 1].abs()], dim=1)
    act = tnn.SplineActivation(2, grid_size=12, init="zero")
    opt = torch.optim.Adam(act.parameters(), lr=0.1)
    for _ in range(300):
        loss = TF.mse_loss(act(x), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 5e-3
    far = act(torch.tensor([[10.0, -10.0]]))
    assert torch.allclose(far, torch.zeros(1, 2)), "spline must vanish outside x_range + support"


@pytest.mark.parametrize("init", ["relu", "leaky_relu", "gelu", "silu", "tanh", "sigmoid"])
def test_rational_init_approximates_target(init):
    ref = {
        "relu": TF.relu,
        "leaky_relu": lambda t: TF.leaky_relu(t, 0.01),
        "gelu": TF.gelu,
        "silu": TF.silu,
        "tanh": torch.tanh,
        "sigmoid": torch.sigmoid,
    }[init]
    x = torch.linspace(-3, 3, 601)
    err = (tnn.RationalActivation(init)(x) - ref(x)).abs().max()
    assert err < (0.04 if "relu" in init else 5e-3)


def test_rational_identity_and_denominator_safe():
    x = torch.randn(100) * 10
    assert torch.allclose(tnn.RationalActivation("identity", degrees=(3, 2))(x), x)
    num = torch.randn(6)
    den = torch.randn(4)
    y = F.rational(x, num, den)
    ref = sum(c * x**i for i, c in enumerate(num)) / (
        1 + sum(d.abs() * x.abs() ** (i + 1) for i, d in enumerate(den))
    )
    assert torch.allclose(y, ref, rtol=1e-4, atol=1e-4)


def test_cdconv_matches_explicit_difference():
    torch.manual_seed(0)
    x = torch.randn(2, 3, 6, 6)
    layer = tnn.CDConv2d(3, 4, theta=1.0)
    patches = TF.unfold(x, 3, padding=1).view(2, 3, 9, 36)
    diff = patches - patches[:, :, 4:5]
    pad_mask = TF.unfold(torch.ones(1, 1, 6, 6), 3, padding=1).view(1, 1, 9, 36)
    diff = diff * pad_mask
    ref = torch.einsum("ock,nckl->nol", layer.weight.view(4, 3, 9), diff).view(2, 4, 6, 6)
    interior = (slice(None), slice(None), slice(1, -1), slice(1, -1))
    assert torch.allclose(layer(x)[interior], ref[interior], atol=1e-5)
    plain = tnn.CDConv2d(3, 4, theta=0.0)
    assert torch.allclose(plain(x), TF.conv2d(x, plain.weight, padding=1), atol=1e-6)
    pdc = tnn.PixelDifferenceConv2d(3, 4, "cd")
    pdc.weight = layer.weight
    assert torch.allclose(pdc(x), layer(x), atol=1e-6)


@pytest.mark.parametrize("mode", ["cv", "cd", "ad", "rd"])
def test_pixel_difference_to_conv2d(mode):
    layer = tnn.PixelDifferenceConv2d(4, 6, mode, stride=2, bias=True)
    x = torch.randn(2, 4, 9, 9)
    conv = layer.to_conv2d()
    assert isinstance(conv, nn.Conv2d)
    assert torch.allclose(conv(x), layer(x), atol=1e-5)
    assert conv.kernel_size == ((5, 5) if mode == "rd" else (3, 3))


def test_angular_difference_on_constant_image_is_zero():
    layer = tnn.PixelDifferenceConv2d(2, 3, "ad")
    out = layer(torch.ones(1, 2, 7, 7))
    assert torch.allclose(out[..., 1:-1, 1:-1], torch.zeros(1, 3, 5, 5), atol=1e-5)


@pytest.mark.parametrize("cfg", [dict(), dict(stride=2), dict(groups=2), dict(act=False)])
def test_repvgg_reparameterize_is_exact(cfg):
    torch.manual_seed(0)
    out_c = 8 if cfg.get("stride", 1) == 1 else 12
    block = tnn.RepVGGBlock(8, out_c, **cfg)
    for m in block.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.running_mean.uniform_(-1, 1)
            m.running_var.uniform_(0.5, 2)
            m.weight.data.uniform_(0.5, 1.5)
            m.bias.data.uniform_(-0.5, 0.5)
    block.eval()
    x = torch.randn(2, 8, 10, 10)
    before = block(x)
    assert block.reparameterize() is block and block.deployed
    assert torch.allclose(block(x), before, atol=1e-5)
    assert sum(1 for m in block.modules() if isinstance(m, nn.Conv2d)) == 1
    block.reparameterize()


def test_wsconv_weight_is_standardized():
    layer = tnn.WSConv2d(4, 6, 3, padding=1)
    w = layer.standardized_weight()
    assert torch.allclose(w.mean(dim=(1, 2, 3)), torch.zeros(6), atol=1e-5)
    assert torch.allclose(w.var(dim=(1, 2, 3), unbiased=False), torch.ones(6), atol=5e-3)


def test_depthwise_separable_is_cheaper_than_conv():
    ds = tnn.DepthwiseSeparableConv2d(32, 64)
    full = nn.Conv2d(32, 64, 3, padding=1)
    assert tm.count_params(ds) < tm.count_params(full) / 5


def test_partial_conv_passes_untouched_channels():
    layer = tnn.PartialConv2d(8, n_div=4)
    x = torch.randn(2, 8, 5, 5)
    assert torch.equal(layer(x)[:, 2:], x[:, 2:])


def test_octave_alpha_zero_is_plain_conv():
    layer = tnn.OctaveConv2d(4, 6, alpha_in=0.0, alpha_out=0.0, bias=True)
    x = torch.randn(2, 4, 8, 8)
    ref = TF.conv2d(x, layer.h2h.weight, layer.h2h.bias, padding=1)
    assert torch.allclose(layer(x), ref, atol=1e-6)


def test_single_expert_dynamic_convs_equal_scaled_conv():
    x = torch.randn(2, 4, 6, 6)
    dyn = tnn.DynamicConv2d(4, 5, num_experts=1)
    ref = TF.conv2d(x, dyn.weight[0], dyn.bias[0], padding=1)
    assert torch.allclose(dyn(x), ref, atol=1e-5)
    cond = tnn.CondConv2d(4, 5, num_experts=1, bias=False)
    r = cond.routing(x)
    ref = torch.stack(
        [TF.conv2d(x[i : i + 1], cond.weight[0] * r[i, 0], padding=1)[0] for i in range(2)]
    )
    assert torch.allclose(cond(x), ref, atol=1e-5)
    rows = dyn.routing(x).sum(1)
    assert torch.allclose(rows, torch.ones(2))


def test_odconv_attention_shapes():
    layer = tnn.ODConv2d(8, 6, kernel_size=3, num_experts=3, groups=2)
    a = layer.attentions(torch.randn(2, 8, 5, 5))
    assert a["in"].shape == (2, 4) and a["out"].shape == (2, 6)
    assert a["spatial"].shape == (2, 3, 3) and a["expert"].shape == (2, 3)
    assert layer(torch.randn(2, 8, 5, 5)).shape == (2, 6, 5, 5)


def test_deform_conv_zero_offset_equals_conv():
    torch.manual_seed(0)
    layer = tnn.DeformConv2d(4, 6, stride=2, dilation=2, groups=2, modulated=False)
    x = torch.randn(2, 4, 9, 9)
    ref = TF.conv2d(x, layer.weight, layer.bias, 2, 2, 2, 2)
    assert torch.allclose(layer(x), ref, atol=1e-5)


def test_deform_conv_matches_torchvision():
    ops = pytest.importorskip("torchvision.ops")
    torch.manual_seed(0)
    x = torch.randn(2, 4, 7, 7)
    w = torch.randn(6, 2, 3, 3)
    b = torch.randn(6)
    offset = torch.randn(2, 2 * 2 * 9, 7, 7) * 1.5
    mask = torch.rand(2, 2 * 9, 7, 7)
    ref = ops.deform_conv2d(x, offset, w, b, padding=1, mask=mask)
    ours = tnn.deform_conv2d(x, offset, w, b, padding=1, mask=mask)
    assert torch.allclose(ours, ref, atol=1e-4)
    ref = ops.deform_conv2d(x, offset[:, :18, ::2, ::2], w, None, stride=2, padding=1)
    ours = tnn.deform_conv2d(x, offset[:, :18, ::2, ::2], w, None, stride=2, padding=1)
    assert torch.allclose(ours, ref, atol=1e-4)


def test_involution_is_shift_equivariant_inside():
    torch.manual_seed(0)
    layer = tnn.Involution2d(8, 3, group_channels=4).eval()
    x = torch.randn(1, 8, 10, 10)
    shifted = torch.roll(x, 1, dims=3)
    a = layer(x)[..., 2:-2, 2:-3]
    b = layer(shifted)[..., 2:-2, 3:-2]
    assert torch.allclose(a, b, atol=1e-5)


def test_neighborhood_attention_full_window_is_global_attention():
    torch.manual_seed(0)
    layer = tnn.NeighborhoodAttention2d(8, 2, kernel_size=5)
    nn.init.zeros_(layer.rpb)
    x = torch.randn(2, 8, 5, 5)
    t = x.flatten(2).transpose(1, 2)
    q, k, v = layer.qkv(t).chunk(3, dim=-1)

    def heads(z):
        return z.view(2, 25, 2, 4).transpose(1, 2)

    out = TF.scaled_dot_product_attention(heads(q), heads(k), heads(v))
    ref = layer.proj(out.transpose(1, 2).reshape(2, 25, 8)).transpose(1, 2).view(2, 8, 5, 5)
    assert torch.allclose(layer(x), ref, atol=1e-5)


def test_criss_cross_starts_as_identity_and_sees_row_and_column():
    layer = tnn.CrissCrossAttention(8)
    x = torch.randn(1, 8, 5, 6)
    assert torch.equal(layer(x), x)
    nn.init.ones_(layer.gamma)
    y0 = layer(x)
    x2 = x.clone()
    x2[0, :, 4, 5] += 5.0
    y1 = layer(x2)
    changed = (y1 - y0).abs().sum(1)[0] > 1e-6
    assert changed[4, 0] and changed[0, 5]
    assert not changed[0, 0]


def test_se_eca_simam_are_gates():
    x = torch.rand(2, 16, 4, 4) + 0.1
    for layer in (tnn.SEBlock(16), tnn.ECA(16), tnn.SimAM()):
        ratio = layer(x) / x
        assert (ratio > 0).all() and (ratio < 1).all()
    assert tnn.ECA(256).kernel_size == 5
    assert tnn.SEBlock(16)(torch.randn(2, 16, 10)).shape == (2, 16, 10)


def test_mla_causality_and_cache():
    torch.manual_seed(0)
    layer = tnn.MultiHeadLatentAttention(16, 4, 4, causal=True).eval()
    x = torch.randn(1, 6, 16)
    full = layer(x)
    x2 = x.clone()
    x2[:, -1] += 3.0
    assert torch.allclose(layer(x2)[:, :-1], full[:, :-1], atol=1e-5)
    cache = layer.latent(x[:, :4])
    step = layer(x[:, 4:], latent_cache=cache)
    assert torch.allclose(step, full[:, 4:], atol=1e-5)


def test_xca_is_permutation_equivariant_over_tokens():
    layer = tnn.CrossCovarianceAttention(16, 4)
    x = torch.randn(2, 7, 16)
    perm = torch.randperm(7)
    assert torch.allclose(layer(x)[:, perm], layer(x[:, perm]), atol=1e-5)


def test_spectral_conv_resolution_independent_and_low_pass():
    layer = tnn.SpectralConv2d(2, 2, 3, 3)
    for size in (8, 16, 15):
        assert layer(torch.randn(1, 2, size, size)).shape == (1, 2, size, size)
    one = tnn.SpectralConv1d(1, 1, modes=2)
    t = torch.arange(32.0)
    high = torch.cos(math.pi * t / 2).view(1, 1, 32)
    assert one(high).abs().max() < 1e-5


def test_global_filter_identity_weight():
    layer = tnn.GlobalFilter2d(3, 6, 6)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[..., 0] = 1.0
    x = torch.randn(2, 3, 6, 6)
    assert torch.allclose(layer(x), x, atol=1e-5)


def test_afno_zero_weights_is_identity():
    layer = tnn.AFNO2d(8, 2)
    for p in layer.parameters():
        nn.init.zeros_(p)
    x = torch.randn(2, 8, 6, 6)
    assert torch.allclose(layer(x), x, atol=1e-6)


def _permute_graph(x, ei):
    perm = torch.randperm(x.shape[0])
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(len(perm))
    return x[perm], inv[ei], perm


@pytest.mark.parametrize("make", [lambda: tnn.GCNConv(5, 4), lambda: tnn.GATConv(5, 3, heads=2)])
def test_graph_layers_permutation_equivariant(make):
    torch.manual_seed(0)
    layer = make()
    x, ei = graph()
    xp, eip, perm = _permute_graph(x, ei)
    assert torch.allclose(layer(x, ei)[perm], layer(xp, eip), atol=1e-5)


def test_gcn_matches_dense_formula():
    x, ei = graph()
    layer = tnn.GCNConv(5, 4)
    a = torch.zeros(7, 7)
    a[ei[1], ei[0]] = 1.0
    a = a + torch.eye(7)
    d = a.sum(1).pow(-0.5)
    ref = d[:, None] * a * d[None] @ layer.linear(x) + layer.bias
    assert torch.allclose(layer(x, ei), ref, atol=1e-5)


def test_gat_attention_sums_to_one_per_node():
    x, ei = graph()
    _, alpha = tnn.GATConv(5, 3, heads=2)(x, ei, return_attention=True)
    ei_loops = tnn.layers.graph.add_self_loops(ei, 7)
    sums = torch.zeros(7, 2).index_add_(0, ei_loops[1], alpha)
    assert torch.allclose(sums, torch.ones(7, 2), atol=1e-5)


def test_edgeconv_permutation_equivariant_over_points():
    layer = tnn.EdgeConv(3, 8, k=4).eval()
    x = torch.randn(2, 3, 12)
    perm = torch.randperm(12)
    assert torch.allclose(layer(x)[..., perm], layer(x[..., perm]), atol=1e-5)


def test_convlstm_matches_manual_unroll_and_state_carry():
    torch.manual_seed(0)
    rnn = tnn.ConvLSTM(3, 4)
    seq = torch.randn(2, 5, 3, 6, 6)
    out, (h, c) = rnn(seq)
    st = None
    for t in range(5):
        st = rnn.cells[0](seq[:, t], st)
    assert torch.allclose(out[:, -1], st[0], atol=1e-6) and torch.allclose(h[0], st[0])
    first, state = rnn(seq[:, :2])
    rest, _ = rnn(seq[:, 2:], state)
    assert torch.allclose(rest, out[:, 2:], atol=1e-5)
    gru = tnn.ConvGRU(3, 4, num_layers=2)
    o, hn = gru(seq)
    assert torch.allclose(o[:, -1], hn[-1])


def test_moe_routing_and_aux_loss():
    torch.manual_seed(0)
    moe = tnn.MixtureOfExperts(8, num_experts=4, top_k=2, hidden=16, noise_std=0.1)
    x = torch.randn(3, 10, 8)
    y = moe(x)
    assert y.shape == x.shape and moe.aux_loss.dim() == 0 and moe.aux_loss >= 0.99
    assert torch.allclose(moe.last_load.sum(), torch.tensor(1.0))
    _, w, idx = moe.route(x.reshape(-1, 8))
    assert torch.allclose(w.sum(-1), torch.ones(30)) and idx.shape == (30, 2)
    one = tnn.MixtureOfExperts(8, num_experts=1, top_k=1, hidden=16).eval()
    assert torch.allclose(one(x), one.experts[0](x), atol=1e-6)


def test_sgu_causal_does_not_leak_future():
    sgu = tnn.SpatialGatingUnit(8, 5, causal=True)
    nn.init.normal_(sgu.weight)
    x = torch.randn(1, 5, 8)
    x2 = x.clone()
    x2[:, -1] += 1.0
    assert torch.allclose(sgu(x)[:, :-1], sgu(x2)[:, :-1], atol=1e-6)


# ---- integration with the rest of torchmine ------------------------------------------


class ZooNet(nn.Module):
    def __init__(self, n_out: int = 3) -> None:
        super().__init__()
        self.stem = tnn.RepVGGBlock(3, 8)
        self.body = nn.Sequential(
            tnn.CDConv2d(8, 8),
            tnn.SEBlock(8),
            tnn.DepthwiseSeparableConv2d(8, 16, stride=2),
            tnn.SplineActivation(16),
            tnn.CoordAttention(16),
            tnn.FNOBlock2d(16, 2, 2),
            tnn.ECA(16),
        )
        self.head = nn.Sequential(
            tnn.KANLinear(16, 8), tnn.RationalActivation(), nn.Linear(8, n_out)
        )

    def forward(self, x):
        x = self.body(self.stem(x))
        return self.head(torch.tanh(x.mean(dim=(2, 3))))


class TokenNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inp = nn.Linear(4, 16)
        self.mix = nn.Sequential(
            tnn.MixerBlock(6, 16),
            tnn.GMLPBlock(16, 6, 32),
            tnn.MultiHeadLatentAttention(16, 4),
            tnn.CrossCovarianceAttention(16, 4),
        )
        self.moe = tnn.MixtureOfExperts(16, 4, 2, hidden=16)
        self.out = tnn.ChebyKANLinear(16, 3)

    def forward(self, x):
        return self.out(self.moe(self.mix(self.inp(x))).mean(1))


def _image_data(n=48):
    g = torch.Generator().manual_seed(0)
    y = torch.arange(n) % 3
    x = torch.randn(n, 3, 8, 8, generator=g) * 0.3
    for c in range(3):
        x[y == c, c] += 1.0
    return x, y


def test_zoo_model_trains_with_trainer_and_resumes(tmp_path):
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(0)
    x, y = _image_data()
    dl = DataLoader(TensorDataset(x, y), batch_size=16)
    model = ZooNet()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    tr = tm.Trainer(
        model, opt, nn.CrossEntropyLoss(), device="cpu", run_dir=tmp_path, dashboard="off"
    )
    hist = tr.fit(dl, dl, epochs=12)
    assert tr.model is model
    assert hist[-1]["train_loss"] < hist[0]["train_loss"] * 0.8
    state = torch.load(tr.run_dir / "checkpoints/last.pt", weights_only=False)
    fresh = ZooNet()
    sd = state["model"] if "model" in state else state
    fresh.load_state_dict(sd)
    model.eval()
    fresh.eval()
    assert torch.allclose(model(x[:4]), fresh(x[:4]), atol=1e-5)


def test_zoo_model_passes_checks_and_summary():
    torch.manual_seed(0)
    x, y = _image_data(16)
    model = ZooNet()
    before = copy.deepcopy(model.state_dict())
    assert tm.smoke_test(model, (x, y), nn.CrossEntropyLoss(), device="cpu", verbose=False).ok
    assert tm.grad_check(model, (x, y), nn.CrossEntropyLoss(), device="cpu", verbose=False).ok
    res = tm.overfit_one_batch(
        model, (x, y), nn.CrossEntropyLoss(), steps=60, lr=1e-2, device="cpu", verbose=False
    )
    assert res.ok
    s = tm.summary(model, (3, 8, 8), device="cpu", verbose=False)
    assert s.layers and "KANLinear" in str(s)
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k]), f"check mutated {k}"


def test_token_model_trains_with_aux_loss():
    torch.manual_seed(0)
    x = torch.randn(32, 6, 4)
    y = (x.sum(dim=(1, 2)) > 0).long() + (x[:, 0, 0] > 1).long()
    model = TokenNet()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(60):
        loss = TF.cross_entropy(model(x), y) + 0.01 * model.moe.aux_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]


def test_deploy_conversion_inside_model():
    torch.manual_seed(0)
    model = ZooNet().eval()
    x = torch.randn(2, 3, 8, 8)
    before = model(x)
    model.stem.reparameterize()
    model.body[0] = model.body[0].to_conv2d()
    assert torch.allclose(model(x), before, atol=1e-5)


def test_compile_smoke_on_layers():
    if not hasattr(torch, "compile"):
        pytest.skip("no torch.compile")
    x = torch.randn(2, 8, 8, 8)
    for layer in (tnn.SEBlock(8), tnn.SplineActivation(8), tnn.KANLinear(8, 4)):
        inp = x if not isinstance(layer, tnn.KANLinear) else x.mean(dim=(2, 3))
        try:
            fn = torch.compile(layer, backend="eager")
            out = fn(inp)
        except Exception as e:
            pytest.skip(f"torch.compile unavailable: {e}")
        assert torch.allclose(out, layer(inp), atol=1e-6)


def test_every_exported_layer_is_covered():
    covered = {type(CASES[n][0]()).__name__ for n in CASES}
    exported = {n for n in tnn.layers.__all__ if isinstance(getattr(tnn, n), type)} | {
        "SplineActivation",
        "RationalActivation",
    }
    assert exported - covered == set()


@pytest.mark.parametrize("hw", [(3, 3), (7, 5), (1, 9), (8, 8)])
def test_involution_stride2_odd_sizes(hw):
    layer = tnn.Involution2d(8, 3, stride=2).eval()
    out = layer(torch.randn(2, 8, *hw))
    assert out.shape == (2, 8, math.ceil(hw[0] / 2), math.ceil(hw[1] / 2))


def test_octave_tiny_input_raises_clear_error():
    with pytest.raises(ValueError, match="H, W >= 2"):
        tnn.OctaveConv2d(8, 8, alpha_in=0.0)(torch.randn(2, 8, 1, 9))
    odd = tnn.OctaveConv2d(8, 8, alpha_in=0.0)(torch.randn(2, 8, 7, 7))
    assert odd[0].shape == (2, 4, 7, 7) and odd[1].shape == (2, 4, 3, 3)


# ---- dynamic snake convolution ----------------------------------------------------------


def test_snake_offsets_accumulate_from_center():
    raw = torch.tensor([1.0, 2.0, 99.0, 3.0, 4.0]).view(1, 5, 1, 1)
    out = tnn.layers.snake_conv.snake_offsets(raw).flatten()
    assert out.tolist() == [3.0, 2.0, 0.0, 3.0, 7.0]


@pytest.mark.parametrize("morph", ["x", "y"])
def test_snake_zero_offsets_is_straight_conv(morph):
    torch.manual_seed(0)
    layer = tnn.DynamicSnakeConv2d(3, 4, 5, morph)
    x = torch.randn(2, 3, 7, 9)
    if morph == "x":
        ref = TF.conv2d(x, layer.weight.unsqueeze(2), layer.bias, padding=(0, 2))
    else:
        ref = TF.conv2d(x, layer.weight.unsqueeze(3), layer.bias, padding=(2, 0))
    assert torch.allclose(layer(x), ref, atol=1e-5)
    assert torch.allclose(layer.offsets(x), torch.zeros(2, 5, 7, 9))


def test_snake_bent_kernel_matches_manual_sampling():
    torch.manual_seed(0)
    k, c = 5, 2
    layer = tnn.DynamicSnakeConv2d(2, 3, k, "x", extend_scope=1 / math.tanh(1.0), bias=False)
    with torch.no_grad():
        layer.offset_bn.bias.fill_(1.0)
    layer.eval()
    x = torch.randn(1, 2, 6, 8)
    xp = TF.pad(x, (c, c, 0, c))
    ref = torch.zeros(1, 3, 6, 8)
    for t in range(k):
        d = t - c
        tap = xp[:, :, abs(d) : abs(d) + 6, c + d : c + d + 8]
        ref += torch.einsum("oc,nchw->nohw", layer.weight[:, :, t], tap)
    assert torch.allclose(layer(x), ref, atol=1e-4)


def test_snake_offsets_learn_and_block_is_usable():
    torch.manual_seed(0)
    layer = tnn.DynamicSnakeConv2d(3, 4, 5, "y")
    x = torch.randn(2, 3, 8, 8)
    layer(x).square().mean().backward()
    assert layer.offset_conv.weight.grad.abs().sum() > 0
    block = tnn.DynamicSnakeBlock(3, 8)
    batch = (torch.randn(4, 3, 8, 8), torch.randint(0, 2, (4,)))
    model = nn.Sequential(block, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 2))
    assert tm.smoke_test(model, batch, nn.CrossEntropyLoss(), device="cpu", verbose=False).ok
    assert tm.grad_check(model, batch, nn.CrossEntropyLoss(), device="cpu", verbose=False).ok


# ---- devices and half precision ---------------------------------------------------------


def test_rational_is_finite_in_fp16_for_large_inputs():
    act = tnn.RationalActivation("gelu").half()
    x = torch.tensor([-60.0, -20.0, 0.5, 20.0, 60.0], dtype=torch.float16)
    y = act(x)
    assert y.dtype == torch.float16 and torch.isfinite(y).all()
    ref = tnn.RationalActivation("gelu")(x.float())
    assert torch.allclose(y.float(), ref, rtol=1e-2, atol=1e-2)


def _accelerator():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return None


@pytest.mark.skipif(_accelerator() is None, reason="no CUDA/MPS device")
@pytest.mark.parametrize("name", IDS)
def test_layer_on_accelerator_matches_cpu(name):
    dev = _accelerator()
    layer, args, _ = _build(name)
    layer.eval()

    def move(a):
        if isinstance(a, torch.Tensor):
            return a.to(dev)
        return tuple(t.to(dev) for t in a)

    with torch.no_grad():
        ref = _tensors(layer(*args))
        out = _tensors(layer.to(dev)(*(move(a) for a in args)))
    for r, o in zip(ref, out):
        assert o.device.type == dev
        assert torch.allclose(r, o.cpu(), atol=1e-3, rtol=1e-3)
    layer.train()
    loss = sum(o.float().square().mean() for o in _tensors(layer(*(move(a) for a in args))))
    if loss.requires_grad:
        loss.backward()
        assert all(p.grad is None or p.grad.device.type == dev for p in layer.parameters())
