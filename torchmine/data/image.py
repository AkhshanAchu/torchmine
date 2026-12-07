"""ImageFolder for nested class folders and train/val/test layouts."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch.utils.data import Dataset

from torchmine import _console
from torchmine._optional import has, require

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp", ".ppm", ".pgm")
SPLIT_NAMES = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "dev": "val",
    "test": "test",
    "testing": "test",
}


def pil_loader(path: str | os.PathLike, mode: str | None = "RGB") -> Any:
    Image = require("PIL.Image", "vision")
    with open(path, "rb") as f:
        img = Image.open(f)
        img.load()
    if mode is not None and img.mode != mode:
        img = img.convert(mode)
    return img


def to_tensor_uint8(img: Any) -> torch.Tensor:
    """PIL → uint8 CHW tensor (torchvision's to_image when available)."""
    if has("torchvision"):
        from torchvision.transforms.v2.functional import to_image

        return to_image(img).as_subclass(torch.Tensor)
    arr = np.asarray(img)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous()


def _verify(path: Path, level: str) -> str | None:
    if level == "none":
        return None
    Image = require("PIL.Image", "vision")
    try:
        with Image.open(path) as im:
            if level == "full":
                im.load()
            else:
                im.verify()
        return None
    except Exception as e:
        return f"{type(e).__name__}: {str(e)[:100]}"


class ImageFolder(Dataset):
    """Images in `root/<class>/.../file`; class from folder at `class_depth`. Returns (img, idx).

    Args:
        class_depth: -1 = immediate parent folder; k >= 1 = k-th folder under root.
        split_dirs: treat top-level train/val/test folders as splits (see `.splits`).
        verify: "fast" (header check), "full" (decode) or "none"; bad files go to `.skipped`.
        mode: PIL mode to convert to ("RGB" default; None keeps the file's mode).
    """

    def __init__(
        self,
        root: str | os.PathLike,
        transform: Callable | None = None,
        target_transform: Callable | None = None,
        recursive: bool = True,
        class_depth: int = -1,
        extensions: tuple = IMG_EXTS,
        split_dirs: bool = False,
        verify: str = "fast",
        loader: Any = "pil",
        mode: str | None = "RGB",
        classes: list[str] | None = None,
        verbose: bool = True,
        _files: list[tuple[Path, str]] | None = None,
    ) -> None:
        self.root = Path(root)
        self.transform = transform
        self.target_transform = target_transform
        self.mode = mode
        self.loader = (lambda p: pil_loader(p, self.mode)) if loader == "pil" else loader
        self.extensions = tuple(e.lower() for e in extensions)
        self.skipped: list[tuple[str, str]] = []
        self.splits: dict[str, ImageFolder] = {}
        if not self.root.is_dir() and _files is None:
            raise FileNotFoundError(f"ImageFolder root not found: {self.root}")

        if split_dirs and _files is None:
            split_files: dict[str, list[tuple[Path, str]]] = {}
            for d in sorted(p for p in self.root.iterdir() if p.is_dir()):
                key = SPLIT_NAMES.get(d.name.lower())
                if key:
                    split_files.setdefault(key, []).extend(self._scan(d, recursive, class_depth))
            if not split_files:
                raise ValueError(f"split_dirs=True but no train/val/test folders in {self.root}")
            all_classes = classes or sorted({c for fs in split_files.values() for _, c in fs})
            for key, files in split_files.items():
                self.splits[key] = ImageFolder(
                    self.root,
                    transform,
                    target_transform,
                    extensions=extensions,
                    verify=verify,
                    loader=loader,
                    mode=mode,
                    classes=all_classes,
                    verbose=False,
                    _files=files,
                )
            files = [f for fs in split_files.values() for f in fs]
        elif _files is not None:
            files = _files
        else:
            files = self._scan(self.root, recursive, class_depth)

        self.classes = list(classes) if classes else sorted({c for _, c in files})
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.samples: list[tuple[str, int]] = []
        for path, cls in files:
            if cls not in self.class_to_idx:
                continue
            reason = _verify(path, verify) if not self.splits else None
            if reason:
                self.skipped.append((str(path), reason))
                continue
            self.samples.append((str(path), self.class_to_idx[cls]))
        if self.splits:
            self.skipped = [s for sp in self.splits.values() for s in sp.skipped]
            self.samples = [s for sp in self.splits.values() for s in sp.samples]
        self.targets = [t for _, t in self.samples]
        msg = f"ImageFolder: {len(self.samples)} images, {len(self.classes)} classes"
        if self.splits:
            msg += " (" + ", ".join(f"{k}={len(v)}" for k, v in self.splits.items()) + ")"
        _console.echo(msg, verbose=verbose)
        if self.skipped:
            _console.warn(
                f"ImageFolder skipped {len(self.skipped)} unreadable files "
                f"(see .skipped), e.g. {self.skipped[0][0]}",
                verbose=verbose,
            )

    def _scan(self, root: Path, recursive: bool, class_depth: int) -> list[tuple[Path, str]]:
        out = []
        it = (
            root.rglob("*")
            if recursive
            else (f for d in root.iterdir() if d.is_dir() for f in d.iterdir())
        )
        for p in sorted(it):
            if not p.is_file() or p.suffix.lower() not in self.extensions:
                continue
            parts = p.relative_to(root).parts[:-1]
            if not parts:
                self.skipped.append((str(p), "no class folder"))
                continue
            if class_depth == -1:
                cls = parts[-1]
            elif 1 <= class_depth <= len(parts):
                cls = parts[class_depth - 1]
            else:
                self.skipped.append((str(p), f"shallower than class_depth={class_depth}"))
                continue
            out.append((p, cls))
        return out

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[Any, Any]:
        path, target = self.samples[idx]
        img = self.loader(path)
        img = self.transform(img) if self.transform is not None else to_tensor_uint8(img)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return img, target

    def describe(self, **kw: Any) -> Any:
        from torchmine.data.stats import describe

        return describe(self, **kw)

    def __repr__(self) -> str:
        return (
            f"ImageFolder(root={str(self.root)!r}, n={len(self)}, "
            f"classes={len(self.classes)}, skipped={len(self.skipped)})"
        )
