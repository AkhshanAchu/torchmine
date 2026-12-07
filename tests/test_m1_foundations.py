from __future__ import annotations

from collections import namedtuple
from dataclasses import dataclass

import pytest
import torch
import torch.nn as nn

import torchmine as tm
from torchmine import _optional
from torchmine.train import metrics as M
from torchmine.utils.batch import forward, logits_of, unpack

from .conftest import MLP, TinyCNN


def test_unpack_tuple_and_extra():
    x, y, e = torch.zeros(2, 3), torch.zeros(2), torch.ones(2)
    assert unpack((x, y)) == (x, y, ())
    inp, tgt, extra = unpack([x, y, e])
    assert inp is x and tgt is y and extra[0] is e


def test_unpack_dict_and_batch_fn():
    b = {
        "input_ids": torch.zeros(2, 4),
        "attention_mask": torch.ones(2, 4),
        "labels": torch.ones(2),
    }
    inp, tgt, _ = unpack(b)
    assert set(inp) == {"input_ids", "attention_mask"} and tgt is b["labels"]
    inp, tgt, _ = unpack("anything", batch_fn=lambda batch, device: (1, 2))
    assert (inp, tgt) == (1, 2)


def test_to_device_nested():
    NT = namedtuple("NT", "a b")

    @dataclass
    class DC:
        t: torch.Tensor
        n: int = 3

    obj = {"a": [torch.zeros(1), (torch.ones(1), NT(torch.zeros(1), "s"))], "d": DC(torch.ones(1))}
    out = tm.to_device(obj, "cpu")
    assert isinstance(out["a"][1][1], NT) and out["a"][1][1].b == "s"
    assert isinstance(out["d"], DC) and out["d"].n == 3
    assert out["a"][0].device.type == "cpu"


def test_forward_dispatch():
    class Two(nn.Module):
        def forward(self, a, b=None):
            return a + (0 if b is None else b)

    m = Two()
    assert forward(m, (torch.ones(1), torch.ones(1))).item() == 2
    assert forward(m, {"a": torch.ones(1), "b": torch.ones(1)}).item() == 2
    assert logits_of({"logits": 5}) == 5


def test_optional():
    assert _optional.has("torch")
    assert not _optional.has("definitely_not_a_module_xyz")
    with pytest.raises(ImportError, match=r"pip install torchmine\[plots\]"):
        _optional.require("definitely_not_a_module_xyz", "plots")


def test_seed_and_params():
    tm.seed_everything(1)
    a = torch.rand(3)
    tm.seed_everything(1)
    assert torch.equal(a, torch.rand(3))
    m = MLP()
    n = tm.count_params(m)
    tm.freeze(m.fc1)
    assert tm.count_params(m, trainable_only=True) == n - (8 * 16 + 16)
    tm.unfreeze(m)
    assert tm.count_params(m, trainable_only=True) == n
    assert tm.get_device() in ("cpu", "cuda", "mps")


def test_metrics_classification():
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0], [2.0, 0.0], [0.0, 2.0]])
    y = torch.tensor([0, 1, 1, 1])
    assert M.accuracy(logits, y) == 0.75
    cm = M.confusion_matrix(logits, y)
    assert cm.tolist() == [[1, 0], [1, 2]]
    f1 = M.build_metric("f1")
    f1.update(logits, y)
    assert 0 < f1.compute() <= 1
    top = M.build_metric("top2")
    top.update(torch.randn(5, 3), torch.randint(0, 3, (5,)))
    assert top.compute() >= 0


def test_auroc_rank():
    s = torch.tensor([0.1, 0.4, 0.35, 0.8])
    t = torch.tensor([0, 0, 1, 1])
    assert abs(M.binary_auroc(s, t) - 0.75) < 1e-9


def test_metrics_regression_and_task():
    m = M.build_metric("r2")
    t = torch.randn(50)
    m.update(t, t)
    assert abs(m.compute() - 1) < 1e-9
    assert M.infer_task(torch.randn(4, 3), torch.tensor([0, 1, 2, 0])) == "multiclass"
    assert M.infer_task(torch.randn(4, 3), torch.randint(0, 2, (4, 3)).float()) == "multilabel"
    assert M.infer_task(torch.randn(4, 1), torch.randn(4, 1)) == "regression"
    assert M.infer_task(torch.randn(2, 3, 4, 4), torch.randint(0, 3, (2, 4, 4))) == "segmentation"


def test_segmentation_iou_perfect():
    t = torch.randint(0, 3, (2, 4, 4))
    logits = torch.nn.functional.one_hot(t, 3).permute(0, 3, 1, 2).float()
    m = M.IoU()
    m.update(logits, t)
    assert m.compute() == 1.0


def test_summary_mlp_and_cnn():
    r = tm.summary(MLP(), input_shape=(8,), verbose=False)
    assert r.total_params == 8 * 16 + 16 + 16 * 3 + 3
    assert r.layers[0]["name"] == "fc1" and r.layers[0]["output_shape"] == "[2, 16]"
    r = tm.summary(TinyCNN(), input_shape=(3, 16, 16), verbose=False)
    names = [x["name"] for x in r.layers]
    assert names[0] == "features" and "head" in names
    assert r.activation_mb > 0
    assert "Total params" in str(r)


def test_summary_embedding_and_tuple_out():
    class Text(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(50, 8)
            self.lstm = nn.LSTM(8, 8, batch_first=True)
            self.fc = nn.Linear(8, 2)

        def forward(self, x):
            out, _ = self.lstm(self.emb(x))
            return self.fc(out[:, -1]), out

    m = Text()
    m.train()
    r = tm.summary(m, (10,), dtype=torch.long, verbose=False)
    lstm = next(x for x in r.layers if x["name"] == "lstm")
    assert lstm["output_shape"].startswith("([2, 10, 8]")
    assert m.training


def test_summary_dict_input():
    class D(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 2)

        def forward(self, a, b):
            return {"logits": self.fc(a + b)}

    r = tm.summary(D(), input_data={"a": torch.randn(3, 4), "b": torch.randn(3, 4)}, verbose=False)
    assert r.layers[0]["output_shape"] == "[3, 2]"
