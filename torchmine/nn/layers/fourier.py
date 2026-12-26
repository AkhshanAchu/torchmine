"""Frequency-domain layers. FFTs run in float32 so they work under autocast."""

from __future__ import annotations

from typing import Callable, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from torchmine.nn.layers import _check

FFCInput = Union[Tensor, tuple[Tensor, Tensor]]


class _ContiguousGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor) -> Tensor:
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad: Tensor) -> Tensor:
        return grad.contiguous()


def _irfft(x: Tensor, **kwargs) -> Tensor:
    # torch<=2.8 CPU MKL rejects zero-stride grads (e.g. from .sum()) in FFT backward
    return _ContiguousGrad.apply(torch.fft.irfft(x, **kwargs))


def _irfft2(x: Tensor, **kwargs) -> Tensor:
    return _ContiguousGrad.apply(torch.fft.irfft2(x, **kwargs))


def _cplx(shape: tuple[int, ...], scale: float) -> nn.Parameter:
    return nn.Parameter(scale * torch.randn(*shape, 2))


class SpectralConv1d(nn.Module):
    """FNO Fourier layer: mix channels on the lowest `modes` frequencies (Li et al. 2021)."""

    def __init__(self, in_channels: int, out_channels: int, modes: int) -> None:
        super().__init__()
        _check.positive_int("in_channels", in_channels)
        _check.positive_int("out_channels", out_channels)
        _check.positive_int("modes", modes)
        self.in_channels, self.out_channels, self.modes = in_channels, out_channels, modes
        self.weight = _cplx((in_channels, out_channels, modes), (2 * in_channels) ** -0.5)

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 3, self.in_channels)
        dtype, length = x.dtype, x.shape[-1]
        xf = torch.fft.rfft(x.float(), norm="ortho")
        m = min(self.modes, xf.shape[-1])
        w = torch.view_as_complex(self.weight.float())[..., :m]
        out = xf.new_zeros(x.shape[0], self.out_channels, xf.shape[-1])
        out[..., :m] = torch.einsum("bim,iom->bom", xf[..., :m], w)
        return _irfft(out, n=length, norm="ortho").to(dtype)


class SpectralConv2d(nn.Module):
    """2-D FNO Fourier layer on the lowest (modes1, modes2) frequencies; any input size."""

    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int) -> None:
        super().__init__()
        _check.positive_int("in_channels", in_channels)
        _check.positive_int("out_channels", out_channels)
        _check.positive_int("modes1", modes1)
        _check.positive_int("modes2", modes2)
        self.in_channels, self.out_channels = in_channels, out_channels
        self.modes1, self.modes2 = modes1, modes2
        scale = (2 * in_channels) ** -0.5
        self.weight_pos = _cplx((in_channels, out_channels, modes1, modes2), scale)
        self.weight_neg = _cplx((in_channels, out_channels, modes1, modes2), scale)

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.in_channels)
        dtype, (h, w) = x.dtype, x.shape[-2:]
        xf = torch.fft.rfft2(x.float(), norm="ortho")
        m1, m2 = min(self.modes1, max(h // 2, 1)), min(self.modes2, xf.shape[-1])
        wp = torch.view_as_complex(self.weight_pos.float())[..., :m1, :m2]
        wn = torch.view_as_complex(self.weight_neg.float())[..., :m1, :m2]
        out = xf.new_zeros(x.shape[0], self.out_channels, h, xf.shape[-1])
        out[..., :m1, :m2] = torch.einsum("bixy,ioxy->boxy", xf[..., :m1, :m2], wp)
        if h - m1 >= m1:
            out[..., h - m1 :, :m2] = torch.einsum("bixy,ioxy->boxy", xf[..., h - m1 :, :m2], wn)
        return _irfft2(out, s=(h, w), norm="ortho").to(dtype)


class FNOBlock2d(nn.Module):
    """act(SpectralConv2d(x) + Conv1×1(x)): one Fourier Neural Operator layer."""

    def __init__(
        self,
        channels: int,
        modes1: int,
        modes2: int,
        activation: Callable[[], nn.Module] = nn.GELU,
    ) -> None:
        super().__init__()
        self.spectral = SpectralConv2d(channels, channels, modes1, modes2)
        self.pointwise = nn.Conv2d(channels, channels, 1)
        self.act = activation()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.spectral(x) + self.pointwise(x))


class AFNO2d(nn.Module):
    """Adaptive FNO mixer: block-diagonal complex MLP + soft-shrink in Fourier space (Guibas 2022).

    Input (N, C, H, W); returns mixed features plus the input (residual inside, as in the paper).
    """

    def __init__(
        self,
        channels: int,
        num_blocks: int = 8,
        sparsity_threshold: float = 0.01,
        hard_thresholding_fraction: float = 1.0,
        hidden_factor: int = 1,
    ) -> None:
        super().__init__()
        _check.positive_int("channels", channels)
        _check.positive_int("num_blocks", num_blocks)
        _check.divisible("channels", channels, "num_blocks", num_blocks)
        _check.positive("sparsity_threshold", sparsity_threshold, allow_zero=True)
        _check.in_range(
            "hard_thresholding_fraction", hard_thresholding_fraction, 0, 1, hi_open=False
        )
        _check.positive_int("hidden_factor", hidden_factor)
        self.channels, self.num_blocks = channels, num_blocks
        self.lam, self.fraction = sparsity_threshold, hard_thresholding_fraction
        bs = channels // num_blocks
        hid = bs * hidden_factor
        self.w1 = nn.Parameter(0.02 * torch.randn(2, num_blocks, bs, hid))
        self.b1 = nn.Parameter(0.02 * torch.randn(2, num_blocks, hid))
        self.w2 = nn.Parameter(0.02 * torch.randn(2, num_blocks, hid, bs))
        self.b2 = nn.Parameter(0.02 * torch.randn(2, num_blocks, bs))

    @staticmethod
    def _cmul(x: Tensor, w: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
        re = torch.einsum("...bi,bio->...bo", x[0], w[0]) - torch.einsum(
            "...bi,bio->...bo", x[1], w[1]
        )
        im = torch.einsum("...bi,bio->...bo", x[1], w[0]) + torch.einsum(
            "...bi,bio->...bo", x[0], w[1]
        )
        return re + b[0], im + b[1]

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.channels)
        dtype, (n, c, h, w) = x.dtype, x.shape
        t = x.float().permute(0, 2, 3, 1)
        xf = torch.fft.rfft2(t, dim=(1, 2), norm="ortho")
        wf = xf.shape[2]
        xf = xf.reshape(n, h, wf, self.num_blocks, c // self.num_blocks)
        keep = max(int(wf * self.fraction), 1)
        part = torch.stack([xf.real, xf.imag])[:, :, :, :keep]
        r, i = self._cmul(part, self.w1.float(), self.b1.float())
        r, i = self._cmul(torch.stack([F.relu(r), F.relu(i)]), self.w2.float(), self.b2.float())
        mixed = torch.view_as_complex(
            F.softshrink(torch.stack([r, i], dim=-1), self.lam).contiguous()
        )
        out = torch.zeros_like(xf)
        out[:, :, :keep] = mixed
        out = out.reshape(n, h, wf, c)
        y = _irfft2(out, s=(h, w), dim=(1, 2), norm="ortho")
        return (y.permute(0, 3, 1, 2) + x.float()).to(dtype)


class GlobalFilter2d(nn.Module):
    """Learnable elementwise filter on the 2-D spectrum (GFNet, Rao et al. 2021). Fixed (H, W)."""

    def __init__(self, channels: int, height: int, width: int) -> None:
        super().__init__()
        _check.positive_int("channels", channels)
        _check.positive_int("height", height)
        _check.positive_int("width", width)
        self.channels, self.size = channels, (height, width)
        self.weight = _cplx((channels, height, width // 2 + 1), 0.02)

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.channels)
        if tuple(x.shape[-2:]) != self.size:
            raise ValueError(
                f"GlobalFilter2d was built for {self.size} inputs, got {tuple(x.shape[-2:])}"
            )
        dtype = x.dtype
        xf = torch.fft.rfft2(x.float(), norm="ortho") * torch.view_as_complex(self.weight.float())
        return _irfft2(xf, s=self.size, norm="ortho").to(dtype)


class FourierUnit(nn.Module):
    """Global receptive field: 1×1 conv + BN + ReLU on the stacked real/imag spectrum (FFC)."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        _check.positive_int("in_channels", in_channels)
        _check.positive_int("out_channels", out_channels)
        self.in_channels, self.out_channels = in_channels, out_channels
        self.conv = nn.Conv2d(2 * in_channels, 2 * out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(2 * out_channels)

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.in_channels)
        dtype, (h, w) = x.dtype, x.shape[-2:]
        xf = torch.fft.rfft2(x.float(), norm="ortho")
        z = torch.cat([xf.real, xf.imag], dim=1)
        z = F.relu(self.bn(self.conv(z.to(self.conv.weight.dtype)))).float()
        re, im = z.chunk(2, dim=1)
        return _irfft2(torch.complex(re, im), s=(h, w), norm="ortho").to(dtype)


class _SpectralTransform(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        mid = max(out_channels // 2, 1)
        self.down = nn.AvgPool2d(2, 2) if stride == 2 else nn.Identity()
        self.reduce = nn.Sequential(
            nn.Conv2d(in_channels, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU()
        )
        self.fu = FourierUnit(mid, mid)
        self.expand = nn.Conv2d(mid, out_channels, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        x = self.reduce(self.down(x))
        return self.expand(x + self.fu(x))


class FFC2d(nn.Module):
    """Fast Fourier Convolution: local conv path + global spectral path, cross-connected (Chi 2020).

    Takes a tensor when ratio_in == 0, else (local, global); returns a tensor when ratio_out == 0.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        ratio_in: float = 0.5,
        ratio_out: float = 0.5,
        stride: int = 1,
        bias: bool = False,
    ) -> None:
        super().__init__()
        _check.positive_int("in_channels", in_channels)
        _check.positive_int("out_channels", out_channels)
        _check.odd("kernel_size", kernel_size)
        _check.in_range("ratio_in", ratio_in, 0.0, 1.0)
        _check.in_range("ratio_out", ratio_out, 0.0, 1.0)
        if stride not in (1, 2):
            raise ValueError(f"stride must be 1 or 2, got {stride}")
        g_in, g_out = int(in_channels * ratio_in), int(out_channels * ratio_out)
        l_in, l_out = in_channels - g_in, out_channels - g_out
        self.in_split, self.out_split = (l_in, g_in), (l_out, g_out)
        p = kernel_size // 2

        def conv(i: int, o: int) -> nn.Module | None:
            return nn.Conv2d(i, o, kernel_size, stride, p, bias=bias) if i and o else None

        self.l2l, self.l2g, self.g2l = conv(l_in, l_out), conv(l_in, g_out), conv(g_in, l_out)
        self.g2g = _SpectralTransform(g_in, g_out, stride) if g_in and g_out else None

    def forward(self, x: FFCInput) -> FFCInput:
        l_in, g_in = self.in_split
        if g_in:
            if not (isinstance(x, (tuple, list)) and len(x) == 2):
                raise ValueError("FFC2d with ratio_in > 0 expects a (local, global) tuple")
            xl, xg = x
            _check.expect_input(self, xg, 4, g_in)
        else:
            xl, xg = (x[0] if isinstance(x, (tuple, list)) else x), None
        _check.expect_input(self, xl, 4, l_in)
        yl = self.l2l(xl) if self.l2l is not None else None
        yg = self.l2g(xl) if self.l2g is not None else None
        if xg is not None:
            if self.g2l is not None:
                yl = self.g2l(xg) if yl is None else yl + self.g2l(xg)
            if self.g2g is not None:
                yg = self.g2g(xg) if yg is None else yg + self.g2g(xg)
        if self.out_split[1] == 0:
            return yl
        return yl, yg
