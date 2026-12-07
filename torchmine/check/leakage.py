"""check_leakage: duplicate samples across dataset splits."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import torch

from torchmine.check.result import CheckResult
from torchmine.data.hashing import dataset_hashes, first_near

_DEFAULT_NAMES = ("train", "val", "test")
_BUCKET = 512


def check_leakage(
    *datasets: Any,
    method: str = "hash",
    max_samples: int | None = 20000,
    names: list[str] | None = None,
    verbose: bool = True,
) -> CheckResult:
    """Count exact (md5) and near duplicates (images: average-hash bucket confirmed by a
    16x16 thumbnail distance) between splits."""
    name = "check_leakage"
    datasets = tuple(d for d in datasets if d is not None)
    if len(datasets) < 2:
        return CheckResult(name, "ok", "need at least two datasets; skipped").print(verbose)
    if method != "hash":
        raise ValueError("only method='hash' is supported")
    names = list(names or [_DEFAULT_NAMES[i] if i < 3 else f"ds{i}" for i in range(len(datasets))])
    hashes = [dataset_hashes(d, max_samples) for d in datasets]
    pairs = {}
    exact_total = near_total = 0
    for (i, a), (j, b) in combinations(enumerate(hashes), 2):
        exact_b: dict[str, int] = {}
        buckets: dict[int, list] = {}
        for k, (e, n) in enumerate(b):
            exact_b.setdefault(e, k)
            if n is not None:
                bucket = buckets.setdefault(n[0], [])
                if len(bucket) < _BUCKET:
                    bucket.append((k, n[1]))
        near_b = {
            h: ([k for k, _ in items], torch.stack([t for _, t in items]))
            for h, items in buckets.items()
        }
        exact, near = [], []
        for k, (e, n) in enumerate(a):
            if e in exact_b:
                exact.append((k, exact_b[e]))
            elif n is not None and n[0] in near_b:
                idx, thumbs = near_b[n[0]]
                hit = first_near(n[1], thumbs)
                if hit is not None:
                    near.append((k, idx[hit]))
        key = f"{names[i]}-{names[j]}"
        pairs[key] = {
            "exact": len(exact),
            "near": len(near),
            "examples_exact": exact[:5],
            "examples_near": near[:5],
        }
        exact_total += len(exact)
        near_total += len(near)
    checked = [len(h) for h in hashes]
    data = {"pairs": pairs, "checked": checked}
    if exact_total:
        worst = max(pairs, key=lambda k: pairs[k]["exact"])
        return CheckResult(
            name,
            "fail",
            f"{exact_total} exact duplicates across splits (worst {worst}: "
            f"{pairs[worst]['exact']}, e.g. indices {pairs[worst]['examples_exact'][:3]})",
            "deduplicate before splitting (hash files) or split by group/source",
            data,
        ).print(verbose)
    if near_total:
        worst = max(pairs, key=lambda k: pairs[k]["near"])
        return CheckResult(
            name,
            "warn",
            f"{near_total} near-duplicate images across splits (worst {worst}: "
            f"{pairs[worst]['near']}, e.g. {pairs[worst]['examples_near'][:3]})",
            "inspect these pairs; resized/re-encoded copies of one image inflate val scores",
            data,
        ).print(verbose)
    return CheckResult(
        name,
        "ok",
        f"no duplicates across {len(datasets)} splits "
        f"({', '.join(map(str, checked))} samples checked)",
        None,
        data,
    ).print(verbose)
