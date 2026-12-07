from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import torchmine as tm
from torchmine.inspection.calibration import calibration_from_probs

from .conftest import MLP, TinyCNN, make_cls_data


def _dl(n=64):
    x, y = make_cls_data(n)
    return DataLoader(TensorDataset(x, y), batch_size=16)


def test_dead_neurons_forced_negative_bias():
    model = MLP()
    with torch.no_grad():
        model.fc1.bias.fill_(-100.0)
    r = tm.dead_neurons(model, _dl(), verbose=False)
    assert r.rows[0]["dead_pct"] == 100.0
    assert any("dead" in n for n in r.notes)
    healthy = tm.dead_neurons(MLP(), _dl(), verbose=False)
    assert healthy.rows[0]["dead_pct"] < 50


def test_weight_change_frozen_layer():
    model = MLP()
    tm.freeze(model.fc1)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.5)
    tr = tm.Trainer(model, opt, nn.CrossEntropyLoss(), device="cpu", run_dir=None, dashboard="off")
    tr.fit(_dl(), epochs=2)
    ws = tm.weight_stats(model, tr.init_state, verbose=False)
    rows = {r["name"]: r for r in ws.rows}
    assert rows["fc1.weight"]["rel_change"] == pytest.approx(0.0, abs=1e-12)
    assert rows["fc1.weight"]["frozen"]
    assert rows["fc2.weight"]["rel_change"] > 1e-3
    assert "fc1.weight" in ws.data["frozen"]
    ur = tm.update_ratio(tr, verbose=False)
    assert ur.rows and "fc2.weight" in {r["name"] for r in ur.rows}


def test_ece_zero_for_perfect_calibration():
    n = 100
    probs = torch.tensor([[0.75, 0.25]]).repeat(n, 1)
    targets = torch.tensor([0] * 75 + [1] * 25)
    res = calibration_from_probs(probs, targets, n_bins=10)
    assert res["ece"] == pytest.approx(0.0, abs=1e-12)
    over = calibration_from_probs(torch.tensor([[0.99, 0.01]]).repeat(n, 1), targets, 10)
    assert over["ece"] == pytest.approx(0.24, abs=1e-6)


def test_calibration_and_temperature():
    torch.manual_seed(0)
    y = torch.randint(0, 3, (300,))
    logits = torch.nn.functional.one_hot(y, 3).float() * 2 + torch.randn(300, 3)
    logits_hot = logits * 5
    t = tm.temperature_scale(None, logits=logits_hot, targets=y)
    assert t > 1.5
    sec = tm.calibration(None, logits=logits_hot, targets=y, plots=False, verbose=False)
    assert sec["ece"] > 0.05 and "over-confident" in sec.notes[0]


def test_spectral_and_overfit_report():
    sec = tm.spectral(MLP(64, 128, 10), verbose=False)
    assert len(sec.rows) == 2 and sec.rows[0]["stable_rank"] >= 1
    assert sec.rows[0]["alpha"] is None or sec.rows[0]["alpha"] > 1
    hist = [
        {"epoch": i + 1, "train_loss": 1.0 / (i + 1), "val_loss": v}
        for i, v in enumerate([1.0, 0.8, 0.7, 0.75, 0.8, 0.9])
    ]
    r = tm.overfit_report(hist, verbose=False)
    assert r["best_epoch"] == 3 and r["epochs_since_best"] == 3
    assert "overfitting since epoch 3" in r["verdict"]
    r2 = tm.overfit_report(hist[:3], verbose=False)
    assert "train longer" in r2["verdict"]


def test_evaluate_classification():
    model = MLP()
    res = tm.evaluate(model, _dl(), verbose=False)
    assert res.task == "multiclass" and res.confusion.shape == (3, 3)
    assert res.confusion.sum() == 64 and len(res.per_class) == 3
    assert 0 <= res.metrics["acc"] <= 1 and "auroc" in res.metrics
    w = res.worst(5)
    assert len(w) == 5 and w[0]["loss"] >= w[-1]["loss"]
    rec, prec, ap = res.pr["0"]
    assert 0 <= ap <= 1 and rec[-1] == pytest.approx(1.0)


def test_evaluate_regression():
    x = torch.randn(40, 3)
    y = x.sum(1, keepdim=True)
    model = nn.Linear(3, 1)
    with torch.no_grad():
        model.weight.fill_(1.0)
        model.bias.zero_()
    res = tm.evaluate(model, DataLoader(TensorDataset(x, y), batch_size=8), verbose=False)
    assert res.task == "regression" and res.metrics["mse"] < 1e-10


def test_gradcam_and_overlay():
    model = TinyCNN()
    imgs = torch.rand(2, 3, 16, 16)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    hm = tm.gradcam(model, imgs)
    assert hm.shape == (2, 16, 16) and hm.min() >= 0 and hm.max() <= 1
    ov = tm.gradcam_overlay(imgs, hm)
    assert ov.shape == (2, 3, 16, 16)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())


def test_embeddings(tmp_path):
    x = torch.rand(20, 3, 16, 16)
    y = torch.randint(0, 3, (20,))
    res = tm.embeddings(
        TinyCNN(), DataLoader(TensorDataset(x, y), batch_size=8), max_samples=12, verbose=False
    )
    assert res.features.shape == (12, 8) and res.labels.shape == (12,)
    if pytest.importorskip("tensorboard"):
        res = tm.embeddings(
            TinyCNN(),
            DataLoader(TensorDataset(x, y), batch_size=8),
            log_dir=tmp_path / "tb",
            verbose=False,
        )
        assert any((tmp_path / "tb").rglob("*"))


def test_inspect_full(tmp_path):
    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    tr = tm.Trainer(model, opt, nn.CrossEntropyLoss(), device="cpu", run_dir=None, dashboard="off")
    tr.fit(_dl(), _dl(), epochs=3)
    rep = tm.inspect(
        model,
        _dl(),
        init_state=tr.init_state,
        history=tr.history,
        update_ratios=tr,
        run_dir=tmp_path,
        verbose=False,
    )
    for key in ("weights", "spectral", "overfit", "dead_neurons", "evaluation", "calibration"):
        assert key in rep.sections, key
    assert (tmp_path / "inspect.json").exists()
    assert "Weights" in str(rep)
