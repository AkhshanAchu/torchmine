"""Sample hashing for duplicate and leakage detection."""

from __future__ import annotations

import hashlib
import re
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import Subset


def md5_bytes(b: bytes) -> str:
    return hashlib.md5(b, usedforsecurity=False).hexdigest()


def tensor_md5(t: torch.Tensor) -> str:
    t = t.detach().cpu().contiguous()
    return md5_bytes(str(tuple(t.shape)).encode() + str(t.dtype).encode() + t.numpy().tobytes())


def text_md5(s: str) -> str:
    return md5_bytes(re.sub(r"\s+", " ", s.strip().lower()).encode())


def average_hash(img: torch.Tensor, size: int = 8) -> int | None:
    """64-bit average hash of a CHW (or HW) image tensor; None for flat images."""
    t = img.detach().float().cpu()
    if t.dim() == 2:
        t = t[None]
    g = t.mean(0, keepdim=True)[None]
    small = F.interpolate(g, size=(size, size), mode="area")[0, 0].flatten()
    if float(small.max() - small.min()) < 1e-6 * max(1.0, float(small.abs().max())):
        return None
    bits = (small > small.mean()).tolist()
    return sum(1 << i for i, b in enumerate(bits) if b)


NEAR_THRESHOLD = 0.04


def near_key(img: torch.Tensor) -> tuple[int, torch.Tensor] | None:
    """(coarse 4x4 average hash, 16x16 min-max normalized gray thumbnail) or None if flat.

    The coarse hash buckets candidates (stable under small noise); the thumbnail confirms them
    (mean abs diff < NEAR_THRESHOLD)."""
    h = average_hash(img, size=4)
    if h is None:
        return None
    t = img.detach().float().cpu()
    if t.dim() == 2:
        t = t[None]
    g = F.interpolate(t.mean(0, keepdim=True)[None], size=(16, 16), mode="area")[0, 0]
    g = (g - g.min()) / (g.max() - g.min()).clamp(min=1e-12)
    return h, g


def first_near(
    query: torch.Tensor, thumbs: torch.Tensor, threshold: float = NEAR_THRESHOLD
) -> int | None:
    """Index of the first thumbnail in `thumbs` (K,16,16) within `threshold` of `query`."""
    d = (thumbs - query).abs().mean((1, 2))
    hits = (d < threshold).nonzero()
    return int(hits[0]) if hits.numel() else None


def _base(ds: Any, idx: int) -> tuple[Any, int]:
    while isinstance(ds, Subset):
        idx = int(ds.indices[idx])
        ds = ds.dataset
    return ds, idx


def _is_image(x: Any) -> bool:
    return (
        isinstance(x, torch.Tensor)
        and x.dim() == 3
        and x.shape[0] in (1, 3, 4)
        and min(x.shape[1:]) >= 8
    )


def sample_hash(ds: Any, idx: int) -> tuple[str, tuple[int, torch.Tensor] | None]:
    """(exact hash, near-duplicate key or None) for sample `idx`."""
    base, j = _base(ds, idx)
    samples = getattr(base, "samples", None)
    if samples is not None and j < len(samples) and isinstance(samples[j], (tuple, list)):
        path = samples[j][0]
        if isinstance(path, (str, bytes)) or hasattr(path, "__fspath__"):
            try:
                with open(path, "rb") as f:
                    exact = md5_bytes(f.read())
                near = None
                try:
                    from PIL import Image

                    with Image.open(path) as im:
                        im = im.convert("L").resize((32, 32), Image.BILINEAR)
                        near = near_key(
                            torch.tensor(list(im.getdata()), dtype=torch.float32).view(1, 32, 32)
                        )
                except Exception:
                    pass
                return exact, near
            except OSError:
                pass
    texts = getattr(base, "texts", None)
    if texts is not None and j < len(texts):
        return text_md5(texts[j]), None
    item = ds[idx]
    x = item[0] if isinstance(item, (tuple, list)) else item
    if isinstance(x, str):
        return text_md5(x), None
    if isinstance(x, dict):
        x = next((v for v in x.values() if isinstance(v, torch.Tensor)), None)
    if isinstance(x, torch.Tensor):
        return tensor_md5(x), (near_key(x) if _is_image(x) else None)
    if hasattr(x, "tobytes"):
        return md5_bytes(x.tobytes()), None
    return md5_bytes(repr(x).encode()), None


def dataset_hashes(ds: Any, max_samples: int | None = None) -> list[tuple[str, Any]]:
    n = len(ds) if max_samples is None else min(len(ds), max_samples)
    return [sample_hash(ds, i) for i in range(n)]
