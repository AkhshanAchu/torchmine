from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import torchmine as tm
from torchmine import _console
from torchmine.viz import dashboard as D

from .conftest import MLP, make_cls_data


@pytest.fixture
def loud():
    _console.set_verbosity("normal")
    yield
    _console.set_verbosity("quiet")


def _dl(n=64, bs=16):
    x, y = make_cls_data(n)
    return DataLoader(TensorDataset(x, y), batch_size=bs)


def test_dashboard_fallbacks(monkeypatch, loud):
    monkeypatch.setattr(D, "_is_tty", lambda: False)
    assert isinstance(D.make_dashboard("auto"), D.TqdmDashboard)
    monkeypatch.setattr(D, "_is_tty", lambda: True)
    monkeypatch.setattr(D, "has", lambda name: name != "rich")
    assert isinstance(D.make_dashboard("auto"), D.TqdmDashboard)
    assert isinstance(D.make_dashboard("rich"), D.TqdmDashboard)
    monkeypatch.setattr(D, "has", lambda name: False)
    assert isinstance(D.make_dashboard("auto"), D.PlainDashboard)
    assert type(D.make_dashboard("off")) is D.Dashboard


def test_dashboards_render(loud, capsys):
    for mode in ("plain", "tqdm"):
        db = D.make_dashboard(mode)
        db.start(2, 3)
        for e in range(2):
            db.epoch_start(e)
            for _ in range(3):
                db.step(1, loss=1.0 / (e + 1), lr=0.1)
            db.epoch_end({"epoch": e + 1, "train_loss": 1.0 / (e + 1), "time": 0.1})
        db.close()
    out = capsys.readouterr().out
    assert "train_loss" in out and "↓" in out
    rd = D.RichDashboard()
    rd.start(1, 2)
    rd.step(1, loss=0.5)
    rd.epoch_end({"epoch": 1, "train_loss": 0.5})
    rd.warn("careful")
    assert rd.__rich__() is not None
    rd.close()
    assert D.sparkline([1, 2, 3]) == "▁▄█"


class FlakyNaN(nn.Module):
    def __init__(self, bad_call: int):
        super().__init__()
        self.fc = nn.Linear(8, 3)
        self.calls = 0
        self.bad_call = bad_call

    def forward(self, x):
        self.calls += 1
        out = self.fc(x)
        if self.calls == self.bad_call:
            out = out * float("nan")
        return out


def test_nan_guard_rollback():
    model = FlakyNaN(bad_call=6)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    tr = tm.Trainer(
        model,
        opt,
        nn.CrossEntropyLoss(),
        device="cpu",
        nan_guard="rollback",
        run_dir=None,
        dashboard="off",
    )
    hist = tr.fit(_dl(), epochs=3)
    assert tr.nan_guard.rollbacks == 1
    assert opt.param_groups[0]["lr"] == pytest.approx(0.05)
    assert len(hist) == 3
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_nan_guard_stop_and_warn(tmp_path):
    model = FlakyNaN(bad_call=2)
    tr = tm.Trainer(
        model,
        torch.optim.SGD(model.parameters(), lr=0.1),
        nn.CrossEntropyLoss(),
        device="cpu",
        nan_guard="stop",
        run_dir=tmp_path,
        dashboard="off",
        report=False,
    )
    with pytest.raises(tm.NonFiniteLossError, match="step 1"):
        tr.fit(_dl(), epochs=1)
    assert (tr.run_dir / "checkpoints" / "last.pt").exists()
    model = FlakyNaN(bad_call=2)
    tr = tm.Trainer(
        model,
        torch.optim.SGD(model.parameters(), lr=0.1),
        nn.CrossEntropyLoss(),
        device="cpu",
        nan_guard="warn",
        run_dir=None,
        dashboard="off",
    )
    tr.fit(_dl(), epochs=1)
    assert tr.nan_guard.events == 1 and tr.global_step == 3


def test_lr_find_restores_state():
    model = MLP()
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    tr = tm.Trainer(model, opt, nn.CrossEntropyLoss(), device="cpu", run_dir=None, dashboard="off")
    res = tr.lr_find(_dl(256), steps=60)
    assert len(res.lrs) > 10 and res.suggestion is not None
    assert 1e-7 <= res.suggestion <= 10
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k])
    assert opt.param_groups[0]["lr"] == 0.01 and len(opt.state) == 0


def test_swa_and_ema(tmp_path):
    model = nn.Sequential(nn.Linear(8, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Linear(16, 3))
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    tr = tm.Trainer(
        model,
        opt,
        nn.CrossEntropyLoss(),
        device="cpu",
        swa=dict(start_epoch=1, lr=0.01),
        ema=True,
        run_dir=tmp_path,
        dashboard="off",
        report=False,
    )
    tr.fit(_dl(), _dl(), epochs=3)
    assert tr.swa.n_averaged == 2 and tr.swa_results is not None
    assert (tr.run_dir / "checkpoints" / "swa.pt").exists()
    assert tr.ema.updates == 12


def test_tensorboard_logger(tmp_path):
    pytest.importorskip("tensorboard")
    model = MLP()
    tr = tm.Trainer(
        model,
        torch.optim.SGD(model.parameters(), lr=0.1),
        nn.CrossEntropyLoss(),
        device="cpu",
        run_dir=tmp_path,
        logger=["csv", "tensorboard"],
        dashboard="off",
        report=False,
    )
    tr.fit(_dl(), _dl(), epochs=1)
    assert any((tr.run_dir / "tensorboard").iterdir())
    assert (tr.run_dir / "steps.csv").exists()


def test_notify_never_raises():
    assert tm.notify("hi", target="bogus:target") is False
    assert tm.notify("hi", target="discord:http://127.0.0.1:9/nowhere") is False
