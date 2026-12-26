"""KAN function fitting and a small CNN built from torchmine layers, trained with the Trainer."""

from __future__ import annotations

import copy
import math
import tempfile

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import torchmine as tm


def fit_kan() -> None:
    x = torch.rand(512, 2) * 2 - 1
    y = torch.sin(math.pi * x[:, :1]) * x[:, 1:] ** 2
    model = tm.nn.KAN([2, 5, 1], grid_size=8)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(400):
        loss = nn.functional.mse_loss(model(x), y) + 1e-5 * model.regularization_loss()
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"KAN fit mse: {loss.item():.5f}")


class LayerZoo(nn.Module):
    def __init__(self, n_classes: int = 4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            tm.nn.RepVGGBlock(3, 16),
            tm.nn.CoordAttention(16),
            tm.nn.DepthwiseSeparableConv2d(16, 32, stride=2),
            tm.nn.SplineActivation(32),
            tm.nn.FNOBlock2d(32, 4, 4),
            tm.nn.ECA(32),
        )
        self.head = nn.Sequential(tm.nn.KANLinear(32, 16), nn.Linear(16, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.tanh(self.features(x).mean(dim=(2, 3))))


def train_cnn() -> None:
    g = torch.Generator().manual_seed(0)
    y = torch.arange(256) % 4
    x = torch.randn(256, 3, 16, 16, generator=g) * 0.5
    x[torch.arange(256), y % 3] += (y[:, None, None] / 2).float()
    dl = DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True)
    model = LayerZoo()
    tm.doctor(model, dl, nn.CrossEntropyLoss(), quick=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    with tempfile.TemporaryDirectory() as runs:
        tr = tm.Trainer(model, opt, nn.CrossEntropyLoss(), device="cpu", run_dir=runs)
        tr.fit(dl, dl, epochs=5)
    model.eval()
    before = copy.deepcopy(model)
    model.features[0].reparameterize()
    assert tm.compare_models(before, model, torch.randn(4, 3, 16, 16)).ok
    tm.summary(model, (3, 16, 16))


if __name__ == "__main__":
    tm.seed_everything(0)
    fit_kan()
    train_cnn()
