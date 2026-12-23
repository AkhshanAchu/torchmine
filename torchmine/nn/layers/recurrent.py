"""Convolutional recurrent layers for (N, T, C, H, W) sequences, and recurrent conv blocks."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from torchmine.nn.layers import _check

LSTMState = tuple[Tensor, Tensor]


class ConvLSTMCell(nn.Module):
    """One ConvLSTM step: LSTM gates computed by a conv over [x, h] (Shi et al. 2015)."""

    def __init__(
        self, in_channels: int, hidden_channels: int, kernel_size: int = 3, bias: bool = True
    ) -> None:
        super().__init__()
        _check.positive_int("in_channels", in_channels)
        _check.positive_int("hidden_channels", hidden_channels)
        _check.odd("kernel_size", kernel_size)
        self.in_channels, self.hidden_channels = in_channels, hidden_channels
        self.conv = nn.Conv2d(
            in_channels + hidden_channels, 4 * hidden_channels, kernel_size,
            padding=kernel_size // 2, bias=bias,
        )  # fmt: skip

    def init_state(self, x: Tensor) -> LSTMState:
        """Zero (h, c) matching x (N, C, H, W)."""
        z = x.new_zeros(x.shape[0], self.hidden_channels, *x.shape[2:])
        return z, z.clone()

    def forward(self, x: Tensor, state: Optional[LSTMState] = None) -> LSTMState:
        _check.expect_input(self, x, 4, self.in_channels)
        h, c = state if state is not None else self.init_state(x)
        i, f, o, g = self.conv(torch.cat([x, h], dim=1)).chunk(4, dim=1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        return torch.sigmoid(o) * torch.tanh(c), c


class ConvGRUCell(nn.Module):
    """One ConvGRU step: GRU gates computed by convs over [x, h] (Ballas et al. 2016)."""

    def __init__(
        self, in_channels: int, hidden_channels: int, kernel_size: int = 3, bias: bool = True
    ) -> None:
        super().__init__()
        _check.positive_int("in_channels", in_channels)
        _check.positive_int("hidden_channels", hidden_channels)
        _check.odd("kernel_size", kernel_size)
        self.in_channels, self.hidden_channels = in_channels, hidden_channels
        p = kernel_size // 2
        cat = in_channels + hidden_channels
        self.gates = nn.Conv2d(cat, 2 * hidden_channels, kernel_size, padding=p, bias=bias)
        self.cand = nn.Conv2d(cat, hidden_channels, kernel_size, padding=p, bias=bias)

    def init_state(self, x: Tensor) -> Tensor:
        """Zero h matching x (N, C, H, W)."""
        return x.new_zeros(x.shape[0], self.hidden_channels, *x.shape[2:])

    def forward(self, x: Tensor, h: Optional[Tensor] = None) -> Tensor:
        _check.expect_input(self, x, 4, self.in_channels)
        h = h if h is not None else self.init_state(x)
        r, z = torch.sigmoid(self.gates(torch.cat([x, h], dim=1))).chunk(2, dim=1)
        n = torch.tanh(self.cand(torch.cat([x, r * h], dim=1)))
        return (1 - z) * h + z * n


class _ConvRNN(nn.Module):
    cell_type: type

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        kernel_size: int = 3,
        num_layers: int = 1,
        batch_first: bool = True,
    ) -> None:
        super().__init__()
        _check.positive_int("num_layers", num_layers)
        self.in_channels, self.hidden_channels = in_channels, hidden_channels
        self.num_layers, self.batch_first = num_layers, batch_first
        self.cells = nn.ModuleList(
            self.cell_type(in_channels if i == 0 else hidden_channels, hidden_channels, kernel_size)
            for i in range(num_layers)
        )

    def _seq(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 5, self.in_channels, dim=2)
        return x if self.batch_first else x.transpose(0, 1)

    def _out(self, y: Tensor) -> Tensor:
        return y if self.batch_first else y.transpose(0, 1)


class ConvLSTM(_ConvRNN):
    """Stacked ConvLSTM. Input (N, T, C, H, W); returns (outputs, (h_n, c_n)) like nn.LSTM."""

    cell_type = ConvLSTMCell

    def forward(self, x: Tensor, state: Optional[LSTMState] = None) -> tuple[Tensor, LSTMState]:
        x = self._seq(x)
        hs, cs = [], []
        for i, cell in enumerate(self.cells):
            st = (state[0][i], state[1][i]) if state is not None else None
            ys = []
            for t in range(x.shape[1]):
                st = cell(x[:, t], st)
                ys.append(st[0])
            hs.append(st[0])
            cs.append(st[1])
            x = torch.stack(ys, dim=1)
        return self._out(x), (torch.stack(hs), torch.stack(cs))


class ConvGRU(_ConvRNN):
    """Stacked ConvGRU. Input (N, T, C, H, W); returns (outputs, h_n) like nn.GRU."""

    cell_type = ConvGRUCell

    def forward(self, x: Tensor, h0: Optional[Tensor] = None) -> tuple[Tensor, Tensor]:
        x = self._seq(x)
        hs = []
        for i, cell in enumerate(self.cells):
            h = h0[i] if h0 is not None else None
            ys = []
            for t in range(x.shape[1]):
                h = cell(x[:, t], h)
                ys.append(h)
            hs.append(h)
            x = torch.stack(ys, dim=1)
        return self._out(x), torch.stack(hs)


class RecurrentConv2d(nn.Module):
    """Recurrent conv layer: y ← conv(x + y) for `steps` shared-weight steps (Liang & Hu 2015)."""

    def __init__(self, channels: int, kernel_size: int = 3, steps: int = 2) -> None:
        super().__init__()
        _check.positive_int("channels", channels)
        _check.odd("kernel_size", kernel_size)
        _check.positive_int("steps", steps)
        self.channels, self.steps = channels, steps
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size, padding=kernel_size // 2, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.channels)
        y = self.conv(x)
        for _ in range(self.steps):
            y = self.conv(x + y)
        return y


class RecurrentResidualBlock(nn.Module):
    """1×1 projection, two RecurrentConv2d layers and a residual add (R2U-Net, Alom 2018)."""

    def __init__(self, in_channels: int, out_channels: int, steps: int = 2) -> None:
        super().__init__()
        _check.positive_int("in_channels", in_channels)
        self.in_channels = in_channels
        self.proj = nn.Conv2d(in_channels, out_channels, 1)
        self.body = nn.Sequential(
            RecurrentConv2d(out_channels, steps=steps), RecurrentConv2d(out_channels, steps=steps)
        )

    def forward(self, x: Tensor) -> Tensor:
        _check.expect_input(self, x, 4, self.in_channels)
        x = self.proj(x)
        return x + self.body(x)
