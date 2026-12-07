"""ImageFolder → describe → suggested transforms → stratified split → train a tiny CNN.

Creates a synthetic folder tree (nested class folders, plus one corrupt file) in a temp dir.
"""

import random
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

import torchmine as tm

SHAPES = ["circle", "square", "triangle"]


def make_tree(root: Path, per_class: int = 60) -> None:
    rng = random.Random(0)
    for cls in SHAPES:
        for i in range(per_class):
            sub = root / cls / ("indoor" if i % 2 else "outdoor")
            sub.mkdir(parents=True, exist_ok=True)
            img = Image.new("RGB", (72, 64), tuple(rng.randint(0, 80) for _ in range(3)))
            d = ImageDraw.Draw(img)
            x, y, s = rng.randint(8, 30), rng.randint(8, 24), rng.randint(18, 30)
            color = tuple(rng.randint(150, 255) for _ in range(3))
            if cls == "circle":
                d.ellipse([x, y, x + s, y + s], fill=color)
            elif cls == "square":
                d.rectangle([x, y, x + s, y + s], fill=color)
            else:
                d.polygon([(x, y + s), (x + s, y + s), (x + s // 2, y)], fill=color)
            img.save(sub / f"{i}.png")
    (root / "circle" / "broken.jpg").write_bytes(b"definitely not a jpeg")


class TinyCNN(nn.Module):
    def __init__(self, n: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, n),
        )

    def forward(self, x):
        return self.net(x)


def main() -> None:
    tm.seed_everything(0)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "shapes"
        make_tree(root)
        ds = tm.data.ImageFolder(root, class_depth=1)
        stats = ds.describe(plots=False)
        tfms = tm.data.suggest_transforms(ds, image_size=48, stats=stats)

        train_ds, val_ds = tm.data.split(ds, (0.8, 0.2), stratify=True, seed=0)
        train_ds.dataset = tm.data.ImageFolder(
            root, class_depth=1, transform=tfms.train, verbose=False
        )
        val_ds.dataset = tm.data.ImageFolder(root, class_depth=1, transform=tfms.val, verbose=False)
        train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)
        val_dl = DataLoader(val_ds, batch_size=64)

        model = TinyCNN(len(ds.classes))
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        trainer = tm.Trainer(model, opt, nn.CrossEntropyLoss(), run_dir=Path(tmp) / "runs")
        trainer.fit(train_dl, val_dl, epochs=3)
        res = tm.evaluate(model, val_dl, classes=ds.classes)
        print(res.worst(3))


if __name__ == "__main__":
    main()
