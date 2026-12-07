from __future__ import annotations

import pytest
import torch
from torch.utils.data import TensorDataset

import torchmine as tm

PIL = pytest.importorskip("PIL")
pytest.importorskip("torchvision")
from PIL import Image  # noqa: E402


def _img(path, color, size=(20, 16), mode="RGB"):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new(mode, size, color).save(path)


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "ds"
    for i in range(6):
        _img(root / "cat" / "indoor" / f"c{i}.png", (10 * i, 0, 0))
        _img(root / "cat" / "outdoor" / f"o{i}.jpg", (0, 10 * i, 0))
    for i in range(4):
        _img(root / "dog" / f"d{i}.png", (0, 0, 20 * i), size=(32, 24))
    (root / "dog" / "broken.jpg").write_bytes(b"not an image")
    (root / "dog" / "notes.txt").write_text("ignore me")
    return root


def test_imagefolder_nested_and_corrupt(tree):
    ds = tm.data.ImageFolder(tree, verbose=False)
    assert ds.classes == ["dog", "indoor", "outdoor"]
    assert len(ds) == 16 and len(ds.skipped) == 1 and "broken.jpg" in ds.skipped[0][0]
    ds1 = tm.data.ImageFolder(tree, class_depth=1, verbose=False)
    assert ds1.classes == ["cat", "dog"]
    assert ds1.targets.count(0) == 12
    x, y = ds1[0]
    assert x.dtype == torch.uint8 and x.shape[0] == 3 and isinstance(y, int)


def test_imagefolder_split_dirs(tmp_path):
    root = tmp_path / "sd"
    for split, n in (("train", 4), ("valid", 2)):
        for c in ("a", "b"):
            for i in range(n):
                _img(root / split / c / f"{i}.png", (i * 30, 0, 0))
    _img(root / "test" / "c" / "0.png", (1, 2, 3))
    ds = tm.data.ImageFolder(root, split_dirs=True, verbose=False)
    assert set(ds.splits) == {"train", "val", "test"}
    assert ds.splits["train"].classes == ds.splits["val"].classes == ["a", "b", "c"]
    assert len(ds.splits["train"]) == 8 and len(ds) == 13


def test_stratified_split_proportions():
    y = torch.tensor([0] * 80 + [1] * 20)
    ds = TensorDataset(torch.randn(100, 2), y)
    tr, va, te = tm.data.split(ds, (0.8, 0.1, 0.1), stratify=True, seed=0)
    assert (len(tr), len(va), len(te)) == (80, 10, 10)
    for part, n1 in ((tr, 16), (va, 2), (te, 2)):
        assert sum(int(y[i]) for i in part.indices) == n1
    all_idx = set(tr.indices) | set(va.indices) | set(te.indices)
    assert len(all_idx) == 100


def test_describe_image_text_tensor(tree, tmp_path):
    ds = tm.data.ImageFolder(tree, class_depth=1, verbose=False)
    st = tm.data.describe(ds, plots=False, verbose=False)
    assert st.kind == "image" and st.class_counts == {"cat": 12, "dog": 4}
    assert st.imbalance_ratio == 3 and len(st.image["mean"]) == 3
    assert st.image["width"]["max"] == 32
    sub = tm.data.split(ds, (0.5, 0.5))[0]
    assert tm.data.describe(sub, plots=False, verbose=False).n == 8

    td = TensorDataset(torch.randn(50, 4), torch.randint(0, 2, (50,)))
    st = tm.data.describe(td, plots=False, verbose=False)
    assert st.kind == "tensor" and len(st.tensor["feature_mean"]) == 4

    texts = tmp_path / "texts"
    for c, words in (("pos", "good great fine"), ("neg", "bad awful")):
        for i in range(3):
            (texts / c).mkdir(parents=True, exist_ok=True)
            (texts / c / f"{i}.txt").write_text(f"{words} {i}")
    tds = tm.data.TextFolder(texts)
    st = tm.data.describe(tds, plots=False, verbose=False)
    assert st.kind == "text" and st.text["vocab_size"] >= 5 and "p95" in st.text["tokens"]


def test_suggest_transforms_code_reproduces(tree):
    ds = tm.data.ImageFolder(tree, verbose=False)
    res = tm.data.suggest_transforms(ds, verbose=False)
    ns: dict = {}
    exec(res.code, ns)
    assert repr(ns["train_tfms"]) == repr(res.train)
    assert repr(ns["val_tfms"]) == repr(res.val)
    img = Image.new("RGB", (40, 30), (100, 50, 25))
    out = res.train(img)
    assert out.dtype == torch.float32 and out.shape[0] == 3
    strong = tm.data.suggest_transforms(
        ds, strength="strong", image_size=64, pretrained=True, verbose=False
    )
    assert "RandomErasing" in strong.code and "0.4850" in strong.code
    assert strong.val(img).shape == (3, 64, 64)


def test_imbalance_helpers():
    y = torch.tensor([0] * 90 + [1] * 10)
    ds = TensorDataset(torch.randn(100, 2), y)
    w = tm.data.class_weights(ds)
    assert w.mean().item() == pytest.approx(1.0) and w[1] > w[0]
    s = tm.data.balanced_sampler(ds)
    drawn = torch.tensor([int(y[i]) for i in s])
    assert 0.3 < drawn.float().mean() < 0.7
    loss = tm.suggest_loss(ds, verbose=False)
    assert type(loss).__name__ == "FocalLoss"
    y2 = torch.tensor([0] * 95 + [1] * 2 + [2] * 3)
    assert (
        type(tm.suggest_loss(TensorDataset(y2.float(), y2), verbose=False)).__name__
        == "ClassBalancedLoss"
    )


def test_text_csv_tokenizer_loader(tmp_path):
    p = tmp_path / "d.csv"
    rows = ["review,sentiment"] + [f'"this movie was great number {i}",pos' for i in range(10)]
    rows += [f'"terrible film, really bad {i}",neg' for i in range(10)]
    p.write_text("\n".join(rows), encoding="utf-8")
    ds = tm.data.TextCSV(p, text="review", label="sentiment")
    assert ds.classes == ["neg", "pos"] and len(ds) == 20
    tok = tm.data.SimpleTokenizer.fit(ds, min_freq=2)
    assert tok.encode("great movie")[0] > 3
    assert tok.decode(tok.encode("great movie")) == "great movie"
    tok.save(tmp_path / "tok.json")
    assert len(tm.data.SimpleTokenizer.load(tmp_path / "tok.json")) == len(tok)
    dl = tm.data.text_loader(ds, tok, max_len="p95", batch_size=4, shuffle=False)
    ids, labels, lengths = next(iter(dl))
    assert ids.shape[0] == 4 and ids.shape[1] == int(lengths.max()) and labels.dtype == torch.long
    dl = tm.data.text_loader(ds, tok, max_len=3, return_dict=True)
    b = next(iter(dl))
    assert b["input_ids"].shape[1] <= 3 and set(b) == {"input_ids", "attention_mask", "labels"}


def test_leakage_on_image_folder(tree):
    ds = tm.data.ImageFolder(tree, class_depth=1, verbose=False)
    a, b = tm.data.split(ds, (0.5, 0.5))
    assert tm.check_leakage(a, b, verbose=False).status == "ok"
    assert tm.check_leakage(a, a, verbose=False).status == "fail"
