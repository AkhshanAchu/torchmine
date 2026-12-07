"""Segmentation with Dice/Tversky/Lovász losses on synthetic blob masks."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import torchmine as tm


def make_data(n: int, seed: int, size: int = 32) -> TensorDataset:
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    imgs, masks = [], []
    for _ in range(n):
        mask = torch.zeros(size, size, dtype=torch.long)
        for cls in (1, 2):
            cx, cy = torch.randint(6, size - 6, (2,), generator=g).tolist()
            r = int(torch.randint(3, 7, (1,), generator=g))
            mask[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = cls
        img = torch.stack([(mask == 1).float(), (mask == 2).float(), torch.zeros(size, size)])
        imgs.append(img + 0.3 * torch.randn(3, size, size, generator=g))
        masks.append(mask)
    return TensorDataset(torch.stack(imgs), torch.stack(masks))


def seg_net() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 16, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 3, 1),
    )


def main() -> None:
    tm.seed_everything(0)
    train_dl = DataLoader(make_data(128, 0), batch_size=16, shuffle=True)
    val_dl = DataLoader(make_data(32, 1), batch_size=32)
    losses = {
        "dice_ce": tm.nn.DiceCELoss(),
        "tversky": tm.nn.TverskyLoss(alpha=0.3, beta=0.7),
        "lovasz": tm.nn.LovaszSoftmaxLoss(),
    }
    for name, loss_fn in losses.items():
        tm.seed_everything(0)
        model = seg_net()
        trainer = tm.Trainer(
            model,
            torch.optim.Adam(model.parameters(), lr=1e-2),
            loss_fn,
            metrics=["iou", "dice"],
            run_dir="runs/",
            run_name=f"seg_{name}",
            dashboard="plain",
        )
        hist = trainer.fit(train_dl, val_dl, epochs=3)
        print(f"{name}: val_iou={hist[-1]['val_iou']:.3f}")
    tm.compare("runs/", metrics=["val_iou"])


if __name__ == "__main__":
    main()
