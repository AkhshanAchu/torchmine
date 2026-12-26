from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

import torchmine as tm
from tests.test_m10_layers import CASES, IDS


class Net(nn.Module):
    def __init__(self, fc_in: int = 16 * 5 * 5) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(fc_in, 10)

    def forward(self, x):
        return self.fc(self.drop(self.features(x).flatten(1)))


class BadView(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3)
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(self.conv(x).view(x.shape[0], 7, -1))


class DictNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(20, 8)
        self.head = nn.Linear(8, 3)

    def forward(self, input_ids, mask=None):
        h = self.emb(input_ids)
        if mask is not None:
            h = h * mask.unsqueeze(-1)
        return {"logits": self.head(h.mean(1)), "hidden": h}


def _batch():
    torch.manual_seed(0)
    return torch.randn(4, 3, 28, 28), torch.randint(0, 10, (4,))


def _state(model):
    return (
        {k: v.clone() for k, v in model.state_dict().items()},
        [m.training for m in model.modules()],
        [p.grad for p in model.parameters()],
    )


def _same_state(model, before):
    sd, modes, grads = before
    after = model.state_dict()
    assert all(torch.equal(sd[k], after[k]) for k in sd)
    assert modes == [m.training for m in model.modules()]
    assert all(a is b for a, b in zip(grads, (p.grad for p in model.parameters())))


# check_shapes


def test_check_shapes_ok_and_loss():
    m = Net()
    before = _state(m)
    r = tm.check_shapes(m, _batch(), nn.CrossEntropyLoss(), verbose=False)
    assert r.status == "ok" and r.data["output"] == "[4, 10]"
    steps = {s["layer"]: s for s in r.data["steps"]}
    assert steps["fc"]["input"] == "[4, 400]" and steps["features.3"]["output"] == "[4, 16, 11, 11]"
    _same_state(m, before)


def test_check_shapes_wrong_linear():
    m = Net(fc_in=999)
    before = _state(m)
    r = tm.check_shapes(m, _batch(), verbose=False)
    assert r.status == "fail" and r.data["failed_at"] == "fc"
    assert "in_features=999" in r.message and "got 400" in r.message
    _same_state(m, before)


def test_check_shapes_wrong_channels_nested():
    r = tm.check_shapes(Net(), torch.randn(2, 1, 28, 28), verbose=False)
    assert r.data["failed_at"] == "features.0" and "in_channels=3" in r.message
    status = {s["layer"]: s["status"] for s in r.data["steps"]}
    assert status["features"] == "error (inside)"


def test_check_shapes_error_between_layers():
    r = tm.check_shapes(BadView(), torch.randn(2, 3, 8, 8), verbose=False)
    assert r.status == "fail" and r.data["failed_at"] == "BadView.forward"
    assert "after `conv`" in r.message and "[2, 4, 6, 6]" in r.message


def test_check_shapes_flags_silent_broadcast_and_loss_errors():
    lin = nn.Sequential(nn.Linear(4, 1))
    r = tm.check_shapes(lin, (torch.randn(8, 4), torch.randn(8)), nn.MSELoss(), verbose=False)
    assert r.status == "warn" and "broadcast" in r.message
    r = tm.check_shapes(
        Net(), (_batch()[0], torch.full((4,), 12)), nn.CrossEntropyLoss(), verbose=False
    )
    assert r.status == "fail" and "12" in r.message


def test_check_shapes_dict_inputs_kwargs_and_embedding_hint():
    batch = {"input_ids": torch.randint(0, 20, (2, 5)), "mask": torch.ones(2, 5), "label": None}
    r = tm.check_shapes(DictNet(), batch, verbose=False)
    assert r.status == "ok" and "logits" in r.data["output"]
    r = tm.check_shapes(DictNet(), {"input_ids": torch.randint(20, 30, (2, 5))}, verbose=False)
    assert r.status == "fail" and "num_embeddings=20" in r.message


def test_check_shapes_depth_and_shared_module():
    shared = nn.Linear(4, 4)
    m = nn.Sequential(shared, nn.ReLU(), shared)
    r = tm.check_shapes(m, torch.randn(2, 4), depth=1, verbose=False)
    assert r.status == "ok" and len(r.data["steps"]) == 3
    r = tm.check_shapes(Net(), _batch(), depth=1, verbose=False)
    assert r.status == "ok"


def test_check_shapes_batchnorm_batch_one_hint():
    m = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4))
    r = tm.check_shapes(m, torch.randn(1, 4), verbose=False)
    assert r.status == "fail" and "batch size 1" in r.message


# profile


def test_profile_inference_and_training():
    m = Net()
    before = _state(m)
    p = tm.profile(m, _batch(), steps=2, warmup=1, verbose=False)
    names = {r["layer"] for r in p.layers}
    assert {"features.0", "features.3", "fc"} <= names
    assert p.forward_ms > 0 and p.backward_ms is None
    assert p.bottleneck["type"] not in ("Sequential",)
    assert all(r["self_ms"] <= r["time_ms"] + 1e-9 for r in p.layers)
    assert all(r["calls"] == 1 for r in p.layers)
    _same_state(m, before)
    p = tm.profile(
        m, _batch(), nn.CrossEntropyLoss(), steps=2, sort="order", ops=False, verbose=False
    )
    assert p.backward_ms is not None and p.backward_ms > 0
    assert "Bottleneck" in str(p) and p.to_dict()["layers"]
    _same_state(m, before)


def test_profile_depth_calls_and_ops():
    shared = nn.Linear(16, 16)
    m = nn.Sequential(nn.Sequential(shared, nn.ReLU(), shared))
    p = tm.profile(m, torch.randn(8, 16), steps=3, warmup=0, verbose=False)
    calls = {r["layer"]: r["calls"] for r in p.layers}
    assert calls["0.0"] == 2
    assert any(o["op"].startswith("aten::") for o in p.ops)
    p = tm.profile(m, torch.randn(8, 16), depth=1, steps=1, ops=False, verbose=False)
    assert {r["layer"] for r in p.layers} == {"0"}


def test_profile_bad_args():
    with pytest.raises(ValueError):
        tm.profile(Net(), _batch(), sort="speed", verbose=False)
    with pytest.raises(ValueError):
        tm.profile(Net(), _batch(), steps=0, verbose=False)


# compare_models


def test_compare_models_identical_and_dropout_ignored():
    a = Net()
    b = copy.deepcopy(a)
    before = _state(a)
    r = tm.compare_models(a, b, _batch(), verbose=False)
    assert r.status == "ok" and r.data["outputs"]["out"]["max_abs"] == 0.0
    assert r.data["outputs"]["out"]["top1_agree_%"] == 100.0
    _same_state(a, before)


def test_compare_models_localizes_difference():
    a = Net()
    b = copy.deepcopy(a)
    with torch.no_grad():
        b.features[3].weight.add_(0.1)
    r = tm.compare_models(a, b, _batch(), verbose=False)
    assert r.status == "fail" and "`features.3`" in r.message
    assert not any(row["layer"] == "features.0" and not row["close"] for row in r.data["layers"])


def test_compare_models_reparameterize_and_tolerance():
    blk = tm.nn.RepVGGBlock(8, 8).eval()
    fused = copy.deepcopy(blk)
    fused.reparameterize()
    x = torch.randn(2, 8, 12, 12)
    assert tm.compare_models(blk, fused, x, verbose=False).ok
    double = copy.deepcopy(blk).to(torch.float64)
    assert tm.compare_models(blk, double, x, verbose=False).ok
    with torch.no_grad():
        double.conv1[0].weight.add_(1e-3)
    r = tm.compare_models(blk, double, x, rtol=0, atol=0, layers=False, verbose=False)
    assert r.status == "fail" and "max abs diff" in r.message


def test_compare_models_structure_and_shape_mismatch():
    r = tm.compare_models(
        DictNet(), nn.Sequential(nn.Embedding(20, 3)), torch.randint(0, 20, (2, 5)), verbose=False
    )
    assert r.status == "fail"
    r = tm.compare_models(nn.Linear(4, 3), nn.Linear(4, 2), torch.randn(2, 4), verbose=False)
    assert r.status == "fail" and "shapes differ" in r.message
    r = tm.compare_models(nn.Linear(4, 3), nn.Linear(5, 3), torch.randn(2, 4), verbose=False)
    assert r.status == "fail" and "forward failed" in r.message
    with pytest.raises(ValueError):
        tm.compare_models(nn.Linear(4, 3), nn.Linear(4, 3), torch.randn(2, 4), rtol=-1)


def test_compare_models_dict_outputs_and_ported_weights():
    a, b = DictNet(), DictNet()
    ids = torch.randint(0, 20, (3, 5))
    assert tm.compare_models(a, b, ids, verbose=False).status == "fail"
    b.load_state_dict(a.state_dict())
    r = tm.compare_models(a, b, {"input_ids": ids}, verbose=False)
    assert r.ok and set(r.data["outputs"]) == {"out['logits']", "out['hidden']"}


# integrity across every research layer


@pytest.mark.parametrize("name", IDS)
def test_tools_on_every_layer(name):
    make, inputs, _ = CASES[name]
    torch.manual_seed(0)
    layer = make()
    args = inputs()
    before = _state(layer)
    r = tm.check_shapes(layer, (args,), verbose=False)
    assert r.status == "ok", r.message
    p = tm.profile(layer, (args,), steps=1, warmup=0, ops=False, verbose=False)
    assert p.forward_ms > 0
    r = tm.compare_models(layer, copy.deepcopy(layer), (args,), verbose=False)
    assert r.ok, r.message
    _same_state(layer, before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_tools_on_cuda():
    m = Net().cuda()
    x, y = _batch()
    assert tm.check_shapes(m, (x, y), nn.CrossEntropyLoss(), verbose=False).ok
    p = tm.profile(m, (x, y), nn.CrossEntropyLoss(), steps=2, verbose=False)
    assert p.device.startswith("cuda") and p.peak_mb is not None and p.peak_mb > 0
    assert all(r["mem_mb"] is not None for r in p.layers)
    assert not p.ops or "self_cuda_ms" in p.ops[0]
    cpu = copy.deepcopy(m).cpu()
    assert tm.compare_models(m, cpu, x, rtol=1e-3, atol=1e-4, verbose=False).ok
    half = copy.deepcopy(m).half()
    r = tm.compare_models(m, half, x, rtol=5e-2, atol=5e-2, verbose=False)
    assert r.data["outputs"]["out"]["top1_agree_%"] >= 75.0
    assert next(m.parameters()).device.type == "cuda"
