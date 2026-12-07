from __future__ import annotations

import re

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import torchmine as tm
from torchmine.viz import plots

from .conftest import MLP, make_cls_data

pytest.importorskip("matplotlib")


def _dl(n=64, seed=0):
    x, y = make_cls_data(n, seed=seed)
    return DataLoader(TensorDataset(x, y), batch_size=16)


def _run(root, lr, name):
    model = MLP()
    tr = tm.Trainer(
        model,
        torch.optim.Adam(model.parameters(), lr=lr),
        nn.CrossEntropyLoss(),
        device="cpu",
        run_dir=root,
        run_name=name,
        dashboard="off",
    )
    tr.fit(_dl(), _dl(32, 1), epochs=3)
    tr.test(_dl(32, 2))
    return tr


def test_report_self_contained(tmp_path):
    tr = _run(tmp_path, 1e-2, "a")
    tm.doctor(tr.model, _dl(), nn.CrossEntropyLoss(), quick=True, verbose=False, run_dir=tr.run_dir)
    tm.data.describe(_dl().dataset, plots=False, verbose=False, save=tr.run_dir)
    tm.inspect(
        tr.model,
        _dl(),
        init_state=tr.init_state,
        history=tr.history,
        update_ratios=tr,
        run_dir=tr.run_dir,
        verbose=False,
    )
    path = tm.report(tr.run_dir, verbose=False)
    html = path.read_text(encoding="utf-8")
    for section in (
        "Summary",
        "Curves",
        "Checks",
        "Inspection",
        "Data",
        "Config",
        "Environment",
        "Test results",
    ):
        assert f"<h2>{section}" in html, section
    srcs = re.findall(r"""(?:src|href)\s*=\s*['"]([^'"]+)['"]""", html)
    assert srcs and all(s.startswith("data:") for s in srcs)
    assert "http://" not in html and "https://" not in html


def test_report_written_by_fit(tmp_path):
    tr = _run(tmp_path, 1e-2, "b")
    assert (tr.run_dir / "report.html").exists()
    assert (tr.run_dir / "plots" / "confusion.png").exists()


def test_compare(tmp_path):
    _run(tmp_path, 1e-2, "fast")
    _run(tmp_path, 1e-4, "slow")
    rows = tm.compare(tmp_path, verbose=False)
    assert sorted(r["run"].split("_")[-1] for r in rows) == ["fast", "slow"]
    assert "lr" in rows[0] and "best_val_loss" in rows[0]
    assert rows[0]["run"].endswith("fast")
    assert (tmp_path / "compare_val_loss.png").exists()


def test_plot_functions(tmp_path):
    hist = [
        {"epoch": i, "train_loss": 1 / i, "val_loss": 1.2 / i, "val_acc": 0.5 + i / 20}
        for i in range(1, 5)
    ]
    figs = [
        plots.plot_history(hist),
        tm.plot_lr(lambda o: torch.optim.lr_scheduler.StepLR(o, 5), 20),
        plots.plot_confusion(torch.tensor([[5, 1], [2, 7]]), ["a", "b"]),
        plots.plot_class_counts({"a": 5, "b": 3}),
        plots.plot_pr({"a": ([0, 0.5, 1], [1, 0.8, 0.5], 0.7)}),
        plots.plot_roc({"a": ([0, 0.2, 1], [0, 0.7, 1], 0.8)}),
        plots.plot_reliability(
            {
                "edges": [0, 0.5, 1],
                "accuracy": [0.4, 0.8],
                "confidence": [0.3, 0.9],
                "count": [3, 4],
            },
            0.05,
        ),
        plots.plot_grad_flow({"fc1": (1e-3, 1e-2), "fc2": (1e-4, 1e-3)}),
        plots.plot_weight_change([{"name": "w", "rel_change": 0.1}]),
        plots.plot_spectral([{"name": "w", "alpha": 3.0}]),
        plots.image_grid(
            torch.rand(4, 3, 8, 8),
            torch.tensor([0, 1, 0, 1]),
            torch.tensor([0, 0, 0, 1]),
            ["cat", "dog"],
        ),
    ]
    for i, f in enumerate(figs):
        out = tmp_path / f"{i}.png"
        f.savefig(out)
        assert out.stat().st_size > 1000
    tm.plot_lr(lambda o: torch.optim.lr_scheduler.StepLR(o, 5), 20, save=tmp_path / "lr.png")
    assert (tmp_path / "lr.png").exists()
