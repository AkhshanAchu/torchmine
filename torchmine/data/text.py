"""Text datasets, a simple tokenizer and a padded DataLoader."""

from __future__ import annotations

import csv
import json
import os
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from torchmine import _console

_WORD = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class TextFolder(Dataset):
    """`root/<class>/*.txt`: one sample per file, or per non-empty line with `lines=True`."""

    def __init__(
        self,
        root: str | os.PathLike,
        encoding: str = "utf-8",
        recursive: bool = True,
        lines: bool = False,
        extensions: tuple = (".txt",),
    ) -> None:
        self.root = Path(root)
        files = sorted(self.root.rglob("*") if recursive else self.root.glob("*/*"))
        files = [
            f
            for f in files
            if f.is_file() and f.suffix.lower() in extensions and f.parent != self.root
        ]
        self.classes = sorted({f.relative_to(self.root).parts[0] for f in files})
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.texts: list[str] = []
        self.targets: list[int] = []
        self.sources: list[str] = []
        for f in files:
            cls = self.class_to_idx[f.relative_to(self.root).parts[0]]
            content = f.read_text(encoding=encoding, errors="replace")
            chunks = [ln for ln in content.splitlines() if ln.strip()] if lines else [content]
            for c in chunks:
                self.texts.append(c)
                self.targets.append(cls)
                self.sources.append(str(f))

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, i: int) -> tuple[str, int]:
        return self.texts[i], self.targets[i]


class TextCSV(Dataset):
    """Rows of a CSV: `text` column and optional `label` column (mapped to ints in `.classes`)."""

    def __init__(
        self,
        path: str | os.PathLike,
        text: str,
        label: str | None = None,
        sep: str = ",",
        encoding: str = "utf-8",
    ) -> None:
        self.path = Path(path)
        self.texts: list[str] = []
        raw: list[str] = []
        with open(self.path, newline="", encoding=encoding) as f:
            for row in csv.DictReader(f, delimiter=sep):
                self.texts.append(row.get(text) or "")
                if label is not None:
                    raw.append(row.get(label, ""))
        if label is not None:
            self.classes = sorted(set(raw), key=_natural)
            self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
            self.targets: list[int] | None = [self.class_to_idx[r] for r in raw]
        else:
            self.classes, self.class_to_idx, self.targets = [], {}, None

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, i: int) -> tuple[str, int]:
        return self.texts[i], (self.targets[i] if self.targets is not None else -1)


def _natural(s: str) -> tuple:
    try:
        return (0, float(s), "")
    except ValueError:
        return (1, 0.0, s)


def _texts_of(ds_or_texts: Any) -> list[str]:
    if isinstance(ds_or_texts, (list, tuple)) and (
        not ds_or_texts or isinstance(ds_or_texts[0], str)
    ):
        return list(ds_or_texts)
    if hasattr(ds_or_texts, "texts"):
        return list(ds_or_texts.texts)
    if hasattr(ds_or_texts, "dataset") and hasattr(ds_or_texts, "indices"):
        base = _texts_of(ds_or_texts.dataset)
        return [base[int(i)] for i in ds_or_texts.indices]
    return [ds_or_texts[i][0] for i in range(len(ds_or_texts))]


class SimpleTokenizer:
    """Word- or char-level vocabulary. Specials: <pad>=0, <unk>=1, <bos>=2, <eos>=3."""

    PAD, UNK, BOS, EOS = 0, 1, 2, 3
    SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>"]

    def __init__(self, vocab: list[str], lower: bool = True, level: str = "word") -> None:
        self.itos = list(vocab)
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.lower = lower
        self.level = level

    @classmethod
    def fit(
        cls,
        ds_or_texts: Any,
        max_vocab: int = 30000,
        min_freq: int = 2,
        lower: bool = True,
        level: str = "word",
    ) -> SimpleTokenizer:
        tok = cls(cls.SPECIALS, lower, level)
        counter: Counter = Counter()
        for t in _texts_of(ds_or_texts):
            counter.update(tok.tokenize(t))
        words = [w for w, c in counter.most_common() if c >= min_freq]
        words = words[: max(0, max_vocab - len(cls.SPECIALS))]
        return cls(cls.SPECIALS + words, lower, level)

    def tokenize(self, text: str) -> list[str]:
        if self.lower:
            text = text.lower()
        return list(text) if self.level == "char" else _WORD.findall(text)

    def encode(self, text: str, add_special: bool = False, max_len: int | None = None) -> list[int]:
        ids = [self.stoi.get(t, self.UNK) for t in self.tokenize(text)]
        if add_special:
            ids = [self.BOS, *ids, self.EOS]
        return ids[:max_len] if max_len else ids

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        toks = [
            self.itos[i] if 0 <= i < len(self.itos) else "<unk>"
            for i in ids
            if not (skip_special and i in (self.PAD, self.BOS, self.EOS))
        ]
        return ("" if self.level == "char" else " ").join(toks)

    def __len__(self) -> int:
        return len(self.itos)

    def save(self, path: str | os.PathLike) -> None:
        Path(path).write_text(
            json.dumps({"vocab": self.itos, "lower": self.lower, "level": self.level}),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | os.PathLike) -> SimpleTokenizer:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["vocab"], d.get("lower", True), d.get("level", "word"))

    def __repr__(self) -> str:
        return f"SimpleTokenizer(vocab={len(self)}, level={self.level!r}, lower={self.lower})"


def _is_simple(tokenizer: Any) -> bool:
    return isinstance(tokenizer, SimpleTokenizer)


def _lengths(tokenizer: Any, texts: list[str]) -> list[int]:
    if _is_simple(tokenizer):
        return [len(tokenizer.encode(t)) for t in texts]
    out = tokenizer(texts)
    ids = out["input_ids"] if isinstance(out, dict) or hasattr(out, "keys") else out.input_ids
    return [len(x) for x in ids]


class _Collate:
    def __init__(self, tokenizer: Any, max_len: int, return_dict: bool) -> None:
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.return_dict = return_dict

    def __call__(self, batch: list) -> Any:
        texts = [b[0] for b in batch]
        labels = torch.tensor([int(b[1]) for b in batch], dtype=torch.long)
        if _is_simple(self.tokenizer):
            seqs = [
                self.tokenizer.encode(t, max_len=self.max_len) or [SimpleTokenizer.UNK]
                for t in texts
            ]
            L = max(len(s) for s in seqs)
            ids = torch.zeros(len(seqs), L, dtype=torch.long)
            for i, s in enumerate(seqs):
                ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
            if self.return_dict:
                return {"input_ids": ids, "attention_mask": (ids != 0).long(), "labels": labels}
            return ids, labels, lengths
        enc = self.tokenizer(
            texts, truncation=True, max_length=self.max_len, padding=True, return_tensors="pt"
        )
        out = {k: v for k, v in dict(enc).items()}
        out["labels"] = labels
        if self.return_dict:
            return out
        return out["input_ids"], labels, out.get("attention_mask")


def text_loader(
    ds: Any,
    tokenizer: Any,
    max_len: Any = "p95",
    batch_size: int = 32,
    shuffle: bool = True,
    return_dict: bool | None = None,
    **dl_kwargs: Any,
) -> DataLoader:
    """DataLoader that tokenizes and pads to the batch max (<= max_len).

    Args:
        max_len: int, or "pXX" for the XX-th percentile of tokenized lengths (from a sample).
        return_dict: default False for SimpleTokenizer ((ids, labels, lengths)), True for HF
            tokenizers ({"input_ids", "attention_mask", "labels"}).
    """
    if return_dict is None:
        return_dict = not _is_simple(tokenizer)
    if isinstance(max_len, str):
        m = re.fullmatch(r"p(\d{1,2}(?:\.\d+)?)", max_len)
        if not m:
            raise ValueError("max_len must be an int or 'pXX', e.g. 'p95'")
        texts = _texts_of(ds)
        rng = np.random.default_rng(0)
        sample = [texts[i] for i in rng.choice(len(texts), min(len(texts), 2000), replace=False)]
        lens = _lengths(tokenizer, sample)
        max_len = max(1, int(np.ceil(np.percentile(lens, float(m.group(1))))))
        _console.echo(
            f"text_loader: max_len={max_len} ({m.group(0)} of tokenized lengths)", level="debug"
        )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=_Collate(tokenizer, int(max_len), return_dict),
        **dl_kwargs,
    )
