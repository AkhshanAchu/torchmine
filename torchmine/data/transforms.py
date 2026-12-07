"""suggest_transforms: reasoned torchvision.transforms.v2 pipelines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from torchmine import _console
from torchmine._optional import require

SIZES = (64, 96, 128, 160, 224, 256, 320, 384, 512)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass
class SuggestedTransforms:
    train: Any
    val: Any
    code: str
    reasons: list[str] = field(default_factory=list)
    image_size: Any = None

    def __str__(self) -> str:
        return self.code

    __repr__ = __str__


def _snap(v: float) -> int:
    return min(SIZES, key=lambda s: abs(s - v))


def _fmt_list(xs: list[float]) -> str:
    return "[" + ", ".join(f"{x:.4f}" for x in xs) + "]"


def suggest_transforms(
    ds: Any,
    task: str = "classification",
    image_size: Any = "auto",
    strength: str = "medium",
    pretrained: bool = False,
    no_flip: bool = False,
    channels: int | None = None,
    stats: Any = None,
    verbose: bool = True,
) -> SuggestedTransforms:
    """Build train/val `v2.Compose` from dataset stats; `.code` rebuilds them exactly.

    Args:
        strength: "light", "medium" or "strong".
        no_flip: disable horizontal flips (text, digits, orientation-sensitive data).
        channels: force 3 channels for grayscale data (e.g. pretrained RGB backbones).
    """
    require("torchvision", "vision")
    if task != "classification":
        raise ValueError("suggest_transforms currently supports task='classification'")
    if stats is None:
        from torchmine.data.stats import describe

        stats = describe(ds, plots=False, verbose=False)
    img = stats.image or {}
    n = stats.n
    short = (img.get("short_side") or {}).get("p50")
    if short is None and stats.tensor.get("shape"):
        short = min(stats.tensor["shape"][-2:])
    modes = img.get("modes") or {}
    total_modes = sum(modes.values()) or 1
    gray = (img.get("grayscale", 0) / total_modes) > 0.5
    if not modes and stats.tensor.get("shape"):
        gray = stats.tensor["shape"][0] == 1
    reasons: list[str] = []
    train: list[tuple[str, str]] = []
    val: list[tuple[str, str]] = []

    native = False
    if image_size == "auto":
        if pretrained:
            size = 224
            why = "pretrained backbones expect 224"
        elif short is None:
            size = 224
            why = "no size info; default 224"
        elif n < 1000 or short < 64:
            native = True
            size = int(short)
            why = f"small dataset ({n}) or tiny images (short side {short:.0f}); keep native"
        else:
            size = _snap(short)
            why = f"median short side {short:.0f} snapped to {size}"
    else:
        size = int(image_size)
        why = "user-specified"
    reasons.append(f"size={size}: {why}")

    if gray and channels == 3:
        g = ("v2.Grayscale(num_output_channels=3)", "grayscale data, 3 channels requested")
        train.append(g)
        val.append(g)
    elif gray:
        g = ("v2.Grayscale(num_output_channels=1)", "grayscale majority; one channel")
        train.append(g)
        val.append(g)

    if native:
        train.append((f"v2.Resize(({size}, {size}), antialias=True)", "uniform size for batching"))
        train.append(
            (
                f"v2.RandomCrop({size}, padding={max(1, size // 8)})",
                "shift augmentation that keeps native resolution",
            )
        )
        val.append((f"v2.Resize(({size}, {size}), antialias=True)", "uniform size for batching"))
    else:
        scale = 0.6 if strength == "strong" else 0.8
        train.append(
            (
                f"v2.RandomResizedCrop({size}, scale=({scale}, 1.0), antialias=True)",
                f"scale/aspect augmentation, keeps >= {scale:.0%} of the image",
            )
        )
        val.append(
            (
                f"v2.Resize({int(size / 0.875)}, antialias=True)",
                "resize then center-crop (0.875 ratio, standard eval)",
            )
        )
        val.append((f"v2.CenterCrop({size})", "deterministic eval crop"))
    if not no_flip:
        train.append(
            ("v2.RandomHorizontalFlip()", "left/right symmetry; pass no_flip=True for text/digits")
        )
    if not gray and strength != "light":
        train.append(
            (
                "v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)",
                "light photometric robustness for RGB",
            )
        )
    if strength == "strong" and n >= 5000:
        train.append(("v2.TrivialAugmentWide()", "strong policy augmentation for >= 5k images"))

    if pretrained:
        mean, std = IMAGENET_MEAN, IMAGENET_STD
        norm_why = "ImageNet stats for pretrained weights"
        if gray and channels != 3:
            mean, std = [sum(mean) / 3], [sum(std) / 3]
    else:
        mean = img.get("mean") or stats.tensor.get("channel_mean") or [0.5]
        std = img.get("std") or stats.tensor.get("channel_std") or [0.25]
        norm_why = "dataset channel mean/std"
        want = 1 if gray and channels != 3 else 3
        if len(mean) != want:
            mean = [sum(mean) / len(mean)] * want
            std = [sum(std) / len(std)] * want
    std = [max(s, 1e-3) for s in std]
    tail = [
        ("v2.ToImage()", "PIL/array → tensor image"),
        ("v2.ToDtype(torch.float32, scale=True)", "uint8 [0,255] → float [0,1]"),
        (f"v2.Normalize(mean={_fmt_list(mean)}, std={_fmt_list(std)})", norm_why),
    ]
    train += tail
    val += tail
    if strength == "strong":
        train.append(("v2.RandomErasing(p=0.25)", "occlusion robustness (strong)"))

    def block(name: str, items: list[tuple[str, str]]) -> str:
        lines = [f"{name} = v2.Compose(["]
        lines += [f"    {t},  # {r}" for t, r in items]
        lines.append("])")
        return "\n".join(lines)

    code = "\n".join(
        [
            "import torch",
            "from torchvision.transforms import v2",
            "",
            block("train_tfms", train),
            "",
            block("val_tfms", val),
            "",
        ]
    )
    ns: dict[str, Any] = {}
    exec(compile(code, "<suggest_transforms>", "exec"), ns)
    _console.echo("Suggested transforms (copy and edit freely):\n" + code, verbose=verbose)
    return SuggestedTransforms(ns["train_tfms"], ns["val_tfms"], code, reasons, size)
