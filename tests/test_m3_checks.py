from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import torchmine as tm

from .conftest import MLP, TinyCNN, make_cls_data


def _snapshot(model):
    return {k: v.clone() for k, v in model.state_dict().items()}, model.training


def _assert_unchanged(model, snap):
    state, training = snap
    for k, v in model.state_dict().items():
        assert torch.equal(v, state[k]), k
    assert model.training == training
    assert all(p.grad is None for p in model.parameters())


class Detached(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(16, 3)

    def forward(self, x):
        return self.fc2(self.fc1(x).detach())


class NaNLayer(nn.Module):
    def forward(self, x):
        return torch.log(x - 1e6)


class NaNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 3)
        self.bad = NaNLayer()

    def forward(self, x):
        return self.bad(self.fc(x))


def test_healthy_model_passes(cls_batch):
    model = MLP()
    snap = _snapshot(model)
    assert tm.smoke_test(model, cls_batch, nn.CrossEntropyLoss()).status == "ok"
    assert tm.grad_check(model, cls_batch, nn.CrossEntropyLoss()).status == "ok"
    assert tm.check_init(model, cls_batch).status in ("ok", "warn")
    r = tm.overfit_one_batch(model, cls_batch, nn.CrossEntropyLoss(), steps=150, lr=1e-2)
    assert r.status == "ok" and len(r.data["curve"]) == 150
    _assert_unchanged(model, snap)


def test_detached_layer(cls_batch):
    model = Detached()
    snap = _snapshot(model)
    r = tm.grad_check(model, cls_batch, nn.CrossEntropyLoss())
    assert r.status == "fail"
    assert "fc1.weight" in r.message and "detach" in r.fix
    _assert_unchanged(model, snap)


def test_wrong_target_dtype(cls_batch):
    x, y = cls_batch
    model = MLP()
    snap = _snapshot(model)
    r = tm.smoke_test(model, (x, y.float()), nn.CrossEntropyLoss())
    assert r.status == "fail"
    assert ".long()" in r.fix
    r = tm.smoke_test(model, (x, torch.randint(0, 2, (16, 3))), nn.BCEWithLogitsLoss())
    assert r.status == "fail" and ".float()" in r.fix
    _assert_unchanged(model, snap)


def test_wrong_output_size(cls_batch):
    x, y = cls_batch
    y = y.clone()
    y[0] = 5
    model = MLP(n_out=3)
    r = tm.smoke_test(model, (x, y), nn.CrossEntropyLoss())
    assert r.status == "fail"
    assert "5" in r.message and "3" in r.message
    assert "fc2" in r.fix and "6" in r.fix


def test_input_feature_mismatch():
    model = MLP(d_in=10)
    r = tm.smoke_test(
        model, (torch.randn(4, 8), torch.zeros(4, dtype=torch.long)), nn.CrossEntropyLoss()
    )
    assert r.status == "fail" and "fc1" in r.message and "in_features=8" in r.fix


def test_nan_layer(cls_batch):
    model = NaNModel()
    snap = _snapshot(model)
    r = tm.smoke_test(model, cls_batch, nn.CrossEntropyLoss())
    assert r.status == "fail"
    assert "bad" in r.message and "log(0)" in r.fix
    _assert_unchanged(model, snap)


def test_optimizer_state_restored(cls_batch):
    model = MLP()
    opt = torch.optim.Adam(model.parameters())
    snap = _snapshot(model)
    tm.smoke_test(model, cls_batch, nn.CrossEntropyLoss(), optimizer=opt)
    assert len(opt.state) == 0
    _assert_unchanged(model, snap)


def test_check_init_collapse():
    layers = []
    for _ in range(12):
        lin = nn.Linear(32, 32)
        nn.init.normal_(lin.weight, std=0.01)
        nn.init.zeros_(lin.bias)
        layers += [lin, nn.Tanh()]
    model = nn.Sequential(*layers)
    r = tm.check_init(model, (torch.randn(16, 32), None))
    assert r.status == "warn" and "collapse" in r.message


def test_leakage():
    x, y = make_cls_data(40)
    a = TensorDataset(x[:30], y[:30])
    b = TensorDataset(torch.cat([x[25:], x[:2]]), torch.cat([y[25:], y[:2]]))
    r = tm.check_leakage(a, b)
    assert r.status == "fail" and r.data["pairs"]["train-val"]["exact"] == 7
    assert (
        tm.check_leakage(TensorDataset(x[:20], y[:20]), TensorDataset(x[20:], y[20:])).status
        == "ok"
    )


def test_loader_speed_and_batch_size(cls_loader):
    model = MLP()
    snap = _snapshot(model)
    r = tm.loader_speed(cls_loader, model, batches=3, loss_fn=nn.CrossEntropyLoss())
    assert r.status in ("ok", "warn") and r.data["batches"] == 3
    _assert_unchanged(model, snap)
    bs = tm.find_batch_size(model, cls_loader.dataset, verbose=False)
    assert bs == 64


def test_doctor(cls_loader):
    model = TinyCNN()
    x = torch.randn(32, 3, 16, 16)
    y = torch.randint(0, 3, (32,))
    tr = DataLoader(TensorDataset(x[:24], y[:24]), batch_size=8)
    va = DataLoader(TensorDataset(x[24:], y[24:]), batch_size=8)
    snap = _snapshot(model)
    rep = tm.doctor(model, tr, nn.CrossEntropyLoss(), val_dl=va, quick=True)
    names = [r.name for r in rep.results]
    assert names[:4] == ["summary", "smoke_test", "grad_check", "check_init"]
    assert "loader_speed" in names and "check_leakage" in names
    assert rep.to_dict()["verdict"] in ("ok", "warn", "fail")
    assert "Doctor report" in repr(rep)
    _assert_unchanged(model, snap)


def test_near_duplicate_images():
    g = torch.Generator().manual_seed(0)
    coarse = torch.rand(10, 3, 4, 4, generator=g)
    base = torch.nn.functional.interpolate(coarse, size=(32, 32), mode="bilinear")
    copies = (base + 0.01 * torch.randn(10, 3, 32, 32, generator=g)).clamp(0, 1)
    y = torch.zeros(10, dtype=torch.long)
    r = tm.check_leakage(TensorDataset(base, y), TensorDataset(copies, y), verbose=False)
    assert r.status == "warn" and r.data["pairs"]["train-val"]["near"] == 10
    bars = torch.zeros(20, 1, 28, 28)
    bars[:, :, 10:14, 4:24] = 1.0
    bars += 0.3 * torch.randn(20, 1, 28, 28, generator=g)
    r = tm.check_leakage(TensorDataset(bars[:10], y), TensorDataset(bars[10:], y), verbose=False)
    assert r.status == "ok"
