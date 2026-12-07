from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import torchmine as tm

tm.set_verbosity("quiet")


class MLP(nn.Module):
    def __init__(self, d_in: int = 8, hidden: int = 16, n_out: int = 3) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_in, hidden)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(hidden, n_out)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class TinyCNN(nn.Module):
    def __init__(self, n_out: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 4, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(4, 8, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(8, n_out)

    def forward(self, x):
        return self.head(self.features(x).flatten(1))


def make_cls_data(n: int = 64, d: int = 8, k: int = 3, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g)
    w = torch.randn(d, k, generator=g)
    y = (x @ w).argmax(1)
    return x, y


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    yield


@pytest.fixture
def mlp():
    return MLP()


@pytest.fixture
def cls_loader():
    x, y = make_cls_data()
    return DataLoader(TensorDataset(x, y), batch_size=16, shuffle=False)


@pytest.fixture
def cls_batch():
    x, y = make_cls_data(16)
    return x, y
