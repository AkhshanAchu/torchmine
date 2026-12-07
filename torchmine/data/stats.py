"""describe: dataset statistics for images, text and tensors."""

from __future__ import annotations

import math
import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch.utils.data import Subset

from torchmine import _console
from torchmine._optional import has
from torchmine.data.hashing import md5_bytes, text_md5
from torchmine.data.split import labels_of

PCTS = (50, 90, 95, 99)


@dataclass
class DataStats:
    n: int = 0
    kind: str = "tensor"
    classes: list | None = None
    class_counts: dict = field(default_factory=dict)
    imbalance_ratio: float | None = None
    balance: float | None = None
    image: dict = field(default_factory=dict)
    text: dict = field(default_factory=dict)
    tensor: dict = field(default_factory=dict)
    target: dict = field(default_factory=dict)
    figures: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        from torchmine.utils.run_dir import to_jsonable

        return to_jsonable({k: v for k, v in self.__dict__.items() if k != "figures"})

    def __str__(self) -> str:
        lines = [f"{self.kind} dataset: {self.n} samples"]
        if self.class_counts:
            rows = [
                {"class": k, "count": v, "share": v / max(1, sum(self.class_counts.values()))}
                for k, v in self.class_counts.items()
            ]
            lines.append(_console.table(rows[:50]))
            if len(rows) > 50:
                lines.append(f"... {len(rows) - 50} more classes")
            lines.append(
                f"imbalance ratio (max/min): {self.imbalance_ratio:.2f}   "
                f"balance (normalized entropy): {self.balance:.3f}"
            )
        for title, d in (
            ("image", self.image),
            ("text", self.text),
            ("tensor", self.tensor),
            ("target", self.target),
        ):
            if d:
                lines.append(f"{title}:")
                for k, v in d.items():
                    if k in ("top_tokens",):
                        v = ", ".join(f"{t}({c})" for t, c in v[:15])
                    lines.append(f"  {k}: {_short(v)}")
        return "\n".join(lines)

    __repr__ = __str__


def _short(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {_short(x)}" for k, x in v.items()) + "}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_short(x) for x in v[:8]) + (", …" if len(v) > 8 else "") + "]"
    return str(v)


def _pct(values: list[float]) -> dict:
    if not values:
        return {}
    a = np.asarray(values, dtype=np.float64)
    out = {f"p{p}": float(np.percentile(a, p)) for p in PCTS}
    out["min"], out["max"], out["mean"] = float(a.min()), float(a.max()), float(a.mean())
    return out


def _base(ds: Any) -> tuple[Any, list[int] | None]:
    idx = None
    while isinstance(ds, Subset):
        cur = [int(i) for i in ds.indices]
        idx = cur if idx is None else [cur[i] for i in idx]
        ds = ds.dataset
    return ds, idx


class _Welford:
    """Streaming per-channel mean/std."""

    def __init__(self) -> None:
        self.n = 0
        self.mean: np.ndarray | None = None
        self.m2: np.ndarray | None = None

    def update(self, x: np.ndarray) -> None:
        # x: (pixels, C) in [0,1]; parallel-merge batch stats into running stats
        n_b = x.shape[0]
        if n_b == 0:
            return
        mean_b = x.mean(0)
        m2_b = ((x - mean_b) ** 2).sum(0)
        if self.mean is None:
            self.n, self.mean, self.m2 = n_b, mean_b, m2_b
            return
        delta = mean_b - self.mean
        tot = self.n + n_b
        self.mean = self.mean + delta * n_b / tot
        self.m2 = self.m2 + m2_b + delta**2 * self.n * n_b / tot
        self.n = tot

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self.m2 / max(1, self.n - 1))


def _class_stats(stats: DataStats, labels: list | None, classes: list | None) -> None:
    if not labels:
        return
    if not all(isinstance(y, (int, np.integer, str)) for y in labels[:200]):
        vals = torch.tensor(
            [
                float(y) if not isinstance(y, torch.Tensor) else float(y.float().mean())
                for y in labels
            ]
        )
        stats.target = {
            "mean": float(vals.mean()),
            "std": float(vals.std()),
            "min": float(vals.min()),
            "max": float(vals.max()),
        }
        return
    c = Counter(labels)
    keys = sorted(c, key=lambda k: (str(type(k)), k))
    names = [
        classes[k] if classes and isinstance(k, (int, np.integer)) and k < len(classes) else k
        for k in keys
    ]
    stats.class_counts = {str(n): c[k] for n, k in zip(names, keys)}
    counts = list(stats.class_counts.values())
    stats.imbalance_ratio = max(counts) / max(1, min(counts))
    p = np.asarray(counts, dtype=np.float64) / sum(counts)
    ent = -(p * np.log(p)).sum()
    stats.balance = float(ent / math.log(len(p))) if len(p) > 1 else 1.0
    stats.classes = classes or [str(k) for k in keys]


def _image_files(stats: DataStats, paths: list[str], max_samples: int, verbose: bool) -> None:
    from PIL import Image

    ws, hs, ar, sizes = [], [], [], []
    modes: Counter = Counter()
    hashes: Counter = Counter()
    wf = _Welford()
    stat_limit = min(len(paths), max_samples, 1000)
    for i, p in enumerate(paths[:max_samples]):
        try:
            with open(p, "rb") as f:
                b = f.read()
            sizes.append(len(b) / 1024)
            hashes[md5_bytes(b)] += 1
            with Image.open(p) as im:
                w, h = im.size
                modes[im.mode] += 1
                if i < stat_limit:
                    arr = (
                        np.asarray(
                            im.convert("RGB" if im.mode not in ("L", "I;16", "I") else "L"),
                            dtype=np.float32,
                        )
                        / 255.0
                    )
                    if arr.ndim == 2:
                        arr = arr[:, :, None]
                    if wf.mean is not None and arr.shape[2] != wf.mean.shape[0]:
                        arr = (
                            np.repeat(arr[:, :, :1], wf.mean.shape[0], axis=2)
                            if arr.shape[2] == 1
                            else arr.mean(2, keepdims=True)
                        )
                    step = max(1, int(math.sqrt(arr.shape[0] * arr.shape[1] / 65536)))
                    wf.update(arr[::step, ::step].reshape(-1, arr.shape[2]))
            ws.append(w)
            hs.append(h)
            ar.append(w / h if h else 0)
        except Exception:
            continue
    stats.image = {
        "width": _pct(ws),
        "height": _pct(hs),
        "aspect_ratio": _pct(ar),
        "short_side": _pct([min(w, h) for w, h in zip(ws, hs)]),
        "modes": dict(modes),
        "file_kb": _pct(sizes),
        "mean": [round(float(v), 4) for v in wf.mean] if wf.mean is not None else None,
        "std": [round(float(v), 4) for v in wf.std] if wf.mean is not None else None,
        "duplicates": sum(v - 1 for v in hashes.values() if v > 1),
        "grayscale": modes.get("L", 0) + modes.get("1", 0) + modes.get("LA", 0),
        "rgba": modes.get("RGBA", 0) + modes.get("LA", 0) + modes.get("P", 0),
        "sampled": len(ws),
    }


def _text(stats: DataStats, texts: list[str]) -> None:
    chars = [len(t) for t in texts]
    toks = [t.split() for t in texts]
    counter: Counter = Counter(w.lower() for ts in toks for w in ts)
    hashes = Counter(text_md5(t) for t in texts)
    stats.text = {
        "chars": _pct(chars),
        "tokens": _pct([len(t) for t in toks]),
        "vocab_size": len(counter),
        "top_tokens": counter.most_common(20),
        "empty": sum(1 for t in texts if not t.strip()),
        "duplicates": sum(v - 1 for v in hashes.values() if v > 1),
    }


def _tensors(stats: DataStats, ds: Any, n: int) -> None:
    xs = []
    nan = 0
    for i in range(n):
        item = ds[i]
        x = item[0] if isinstance(item, (tuple, list)) else item
        if isinstance(x, dict):
            x = next((v for v in x.values() if isinstance(v, torch.Tensor)), None)
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(np.asarray(x))
        xs.append(x)
    if not xs:
        return
    shapes = Counter(tuple(x.shape) for x in xs)
    info: dict[str, Any] = {
        "shape": list(shapes.most_common(1)[0][0]),
        "dtype": str(xs[0].dtype).replace("torch.", ""),
        "distinct_shapes": len(shapes),
    }
    if len(shapes) == 1:
        X = torch.stack(xs).float()
        nan = int((~torch.isfinite(X)).sum())
        Xf = torch.nan_to_num(X)
        if X.dim() == 2:
            info["feature_mean"] = Xf.mean(0).tolist()[:64]
            info["feature_std"] = Xf.std(0).tolist()[:64]
            info["feature_min"] = Xf.min(0).values.tolist()[:64]
            info["feature_max"] = Xf.max(0).values.tolist()[:64]
        elif X.dim() == 4:
            info["channel_mean"] = Xf.mean((0, 2, 3)).tolist()
            info["channel_std"] = Xf.std((0, 2, 3)).tolist()
        info["mean"], info["std"] = float(Xf.mean()), float(Xf.std())
        info["min"], info["max"] = float(Xf.min()), float(Xf.max())
    info["nan_or_inf"] = nan
    stats.tensor = info


def describe(
    ds: Any,
    max_samples: int = 5000,
    plots: bool = True,
    save: str | os.PathLike | None = None,
    verbose: bool = True,
) -> DataStats:
    """Class balance plus image / text / tensor statistics. Prints a table.

    Args:
        save: a run folder (writes `data_stats.json`, picked up by `report()`) or a .json path.
    """
    base, idx = _base(ds)
    n = len(ds)
    stats = DataStats(n=n)
    classes = getattr(base, "classes", None)
    labels = labels_of(ds, max_samples=max_samples if n > max_samples else None)
    samples = getattr(base, "samples", None)
    texts = getattr(base, "texts", None)
    if (
        samples is not None
        and samples
        and isinstance(samples[0], (tuple, list))
        and isinstance(samples[0][0], (str, os.PathLike))
        and has("PIL")
    ):
        stats.kind = "image"
        sel = idx if idx is not None else range(len(samples))
        paths = [str(samples[i][0]) for i in list(sel)[:max_samples]]
        _image_files(stats, paths, max_samples, verbose)
    elif texts is not None:
        stats.kind = "text"
        sel = idx if idx is not None else range(len(texts))
        _text(stats, [texts[i] for i in list(sel)[:max_samples]])
    else:
        first = ds[0]
        x = first[0] if isinstance(first, (tuple, list)) else first
        if isinstance(x, str):
            stats.kind = "text"
            _text(stats, [ds[i][0] for i in range(min(n, max_samples))])
        else:
            stats.kind = (
                "image"
                if isinstance(x, torch.Tensor) and x.dim() == 3 and x.shape[0] in (1, 3, 4)
                else "tensor"
            )
            _tensors(stats, ds, min(n, max_samples))
    _class_stats(stats, labels, classes)
    if plots and stats.class_counts and has("matplotlib"):
        from torchmine.viz.plots import plot_class_counts

        stats.figures["class_counts"] = plot_class_counts(stats.class_counts)
    _console.echo(str(stats), verbose=verbose)
    if save is not None:
        from pathlib import Path

        from torchmine.utils.run_dir import write_json

        p = Path(save)
        write_json(p if p.suffix == ".json" else p / "data_stats.json", stats.to_dict())
    return stats
