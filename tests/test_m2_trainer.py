from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import torchmine as tm
from torchmine.train.schedulers import simulate_lr, warmup_cosine

from .conftest import MLP, make_cls_data


def _loaders(n=64, bs=16, shuffle=False):
    x, y = make_cls_data(n)
    ds = TensorDataset(x, y)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle), DataLoader(ds, batch_size=bs)


def test_model_identity_and_loss_decreases(tmp_path):
    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    tr = tm.Trainer(
        model, opt, nn.CrossEntropyLoss(), device="cpu", run_dir=tmp_path, dashboard="off"
    )
    assert tr.model is model and tr.optimizer is opt
    train_dl, val_dl = _loaders()
    hist = tr.fit(train_dl, val_dl, epochs=8)
    assert hist[-1]["train_loss"] < hist[0]["train_loss"] * 0.7
    assert "val_acc" in hist[-1] and "val_f1" in hist[-1]
    run = tr.run_dir
    for f in (
        "config.json",
        "env.json",
        "history.csv",
        "checkpoints/best.pt",
        "checkpoints/last.pt",
    ):
        assert (run / f).exists(), f
    assert len(tm.History.from_csv(run / "history.csv")) == 8


def test_evaluate_predict_test(tmp_path):
    model = MLP()
    tr = tm.Trainer(
        model,
        torch.optim.SGD(model.parameters(), lr=0.1),
        nn.CrossEntropyLoss(),
        device="cpu",
        run_dir=tmp_path,
        dashboard="off",
    )
    train_dl, val_dl = _loaders()
    tr.fit(train_dl, epochs=1)
    r = tr.evaluate(val_dl)
    assert set(r) >= {"loss", "acc"}
    p = tr.predict(val_dl)
    assert p.shape == (64, 3)
    p2 = tr.predict(torch.randn(10, 8))
    assert p2.shape == (10, 3)
    res = tr.test(val_dl)
    assert "test_acc" in res and (tr.run_dir / "test_results.json").exists()


def _run(tmp_path, name, epochs, resume=False):
    tm.seed_everything(0)
    model = MLP()
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    losses = []

    class Rec:
        def on_batch_end(self, trainer, loss=None, **kw):
            losses.append(float(loss))

    tr = tm.Trainer(
        model,
        opt,
        nn.CrossEntropyLoss(),
        device="cpu",
        run_dir=tmp_path,
        run_name=name,
        dashboard="off",
        callbacks=[Rec()],
        report=False,
    )
    x, y = make_cls_data(64)
    dl = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=True)
    tr.fit(dl, epochs=epochs, resume=resume)
    return tr, losses


def test_resume_matches_uninterrupted(tmp_path):
    _, full = _run(tmp_path / "a", "full", 2)
    _run(tmp_path / "b", "part", 1)
    tr, resumed = _run(tmp_path / "b", "part", 2, resume=True)
    assert tr.epoch == 2
    assert resumed[0] == pytest.approx(full[4], abs=1e-6)
    assert resumed == pytest.approx(full[4:], abs=1e-6)


def test_grad_accum_matches_large_batch():
    x, y = make_cls_data(16)
    ds = TensorDataset(x, y)
    torch.manual_seed(0)
    m1 = MLP()
    m2 = copy.deepcopy(m1)
    t1 = tm.Trainer(
        m1,
        torch.optim.SGD(m1.parameters(), lr=0.1),
        nn.CrossEntropyLoss(),
        device="cpu",
        grad_accum=2,
        run_dir=None,
        dashboard="off",
    )
    t2 = tm.Trainer(
        m2,
        torch.optim.SGD(m2.parameters(), lr=0.1),
        nn.CrossEntropyLoss(),
        device="cpu",
        run_dir=None,
        dashboard="off",
    )
    t1.fit(DataLoader(ds, batch_size=8), epochs=1)
    t2.fit(DataLoader(ds, batch_size=16), epochs=1)
    assert t1.global_step == t2.global_step == 1
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(p1, p2, atol=1e-6)


def test_grad_clip_amp_scheduler_ema(tmp_path):
    model = MLP()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    sched = tm.schedulers.warmup_cosine(opt, warmup_steps=2, total_steps=8)
    tr = tm.Trainer(
        model,
        opt,
        nn.CrossEntropyLoss(),
        device="cpu",
        amp=True,
        grad_clip=0.5,
        scheduler=sched,
        ema=0.9,
        run_dir=None,
        dashboard="off",
    )
    assert tr.scheduler_step == "batch"
    train_dl, val_dl = _loaders()
    hist = tr.fit(train_dl, val_dl, epochs=2)
    assert tr.global_step == 8
    assert opt.param_groups[0]["lr"] < 1e-2
    assert tr.ema.updates == 8
    assert all(gn >= 0 for _, gn in tr.grad_norms)
    assert hist[-1]["val_loss"] > 0


def test_early_stopping_and_callbacks():
    model = MLP()
    tr = tm.Trainer(
        model,
        torch.optim.SGD(model.parameters(), lr=0.0),
        nn.CrossEntropyLoss(),
        device="cpu",
        run_dir=None,
        dashboard="off",
    )
    train_dl, val_dl = _loaders()
    hist = tr.fit(train_dl, val_dl, epochs=20, early_stopping=dict(monitor="val_loss", patience=2))
    assert len(hist) == 3


def test_step_fn_and_dict_batches():
    class DictModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 3)

        def forward(self, features):
            return {"logits": self.fc(features)}

    x, y = make_cls_data(32)
    data = [{"features": x[i : i + 8], "labels": y[i : i + 8]} for i in range(0, 32, 8)]
    model = DictModel()
    tr = tm.Trainer(
        model,
        torch.optim.SGD(model.parameters(), lr=0.1),
        nn.CrossEntropyLoss(),
        device="cpu",
        run_dir=None,
        dashboard="off",
    )
    hist = tr.fit(data, data, epochs=2)
    assert "val_acc" in hist[-1]

    calls = []

    def step(model, batch, loss_fn):
        calls.append(1)
        out = model(batch["features"])["logits"]
        return loss_fn(out, batch["labels"]), out

    tr2 = tm.Trainer(
        model,
        torch.optim.SGD(model.parameters(), lr=0.1),
        nn.CrossEntropyLoss(),
        device="cpu",
        run_dir=None,
        dashboard="off",
        step_fn=step,
    )
    tr2.fit(data, epochs=1)
    assert len(calls) == 4


def test_scheduler_simulation_does_not_mutate():
    model = MLP()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = warmup_cosine(opt, 5, 50)
    lrs = simulate_lr(sched, 50)
    assert len(lrs) == 50 and max(r[0] for r in lrs) == pytest.approx(0.1)
    assert opt.param_groups[0]["lr"] == pytest.approx(0.02)
    assert sched.last_epoch == 0
    lrs = simulate_lr(lambda o: torch.optim.lr_scheduler.StepLR(o, 10, 0.1), 30, lr=1.0)
    assert lrs[25][0] == pytest.approx(0.01)


def test_tracker_plain_loop(tmp_path):
    model = MLP()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_fn = nn.CrossEntropyLoss()
    dl, _ = _loaders()
    t = tm.Tracker(epochs=2, run_dir=tmp_path, dashboard="plain")
    for _ in t.epochs():
        for x, y in t.steps(dl):
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            opt.zero_grad()
            t.log(loss=loss, lr=opt.param_groups[0]["lr"])
        t.end_epoch(val_loss=0.5)
    assert len(t.history) == 2 and t.history[0]["val_loss"] == 0.5
    assert (tmp_path / "history.csv").exists()


def test_keyboard_interrupt_saves(tmp_path):
    class Boom:
        def on_batch_end(self, trainer, batch_idx=0, **kw):
            if trainer.epoch == 1 and batch_idx == 1:
                raise KeyboardInterrupt

    model = MLP()
    tr = tm.Trainer(
        model,
        torch.optim.SGD(model.parameters(), lr=0.1),
        nn.CrossEntropyLoss(),
        device="cpu",
        run_dir=tmp_path,
        dashboard="off",
        callbacks=[Boom()],
        report=False,
    )
    dl, _ = _loaders()
    hist = tr.fit(dl, epochs=5)
    assert len(hist) == 1
    assert (tr.run_dir / "checkpoints" / "last.pt").exists()


def test_save_load_roundtrip(tmp_path):
    model = MLP()
    tr = tm.Trainer(
        model,
        torch.optim.Adam(model.parameters()),
        nn.CrossEntropyLoss(),
        device="cpu",
        run_dir=None,
        dashboard="off",
    )
    dl, _ = _loaders()
    tr.fit(dl, epochs=1)
    tr.save(tmp_path / "c.pt")
    m2 = MLP()
    tr2 = tm.Trainer(
        m2,
        torch.optim.Adam(m2.parameters()),
        nn.CrossEntropyLoss(),
        device="cpu",
        run_dir=None,
        dashboard="off",
    )
    tr2.load(tmp_path / "c.pt")
    assert tr2.epoch == 1 and len(tr2.history) == 1
    for a, b in zip(model.parameters(), m2.parameters()):
        assert torch.equal(a, b)
