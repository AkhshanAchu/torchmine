"""Image classification on synthetic 28x28 digits-like data: doctor → fit → test → inspect."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import torchmine as tm


def make_data(n: int, seed: int) -> TensorDataset:
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 10, (n,), generator=g)
    x = torch.randn(n, 1, 28, 28, generator=g) * 0.3
    for i, c in enumerate(y.tolist()):
        x[i, 0, 2 * c + 2 : 2 * c + 6, 4:24] += 1.5
    return TensorDataset(x, y)


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),
        )
        self.head = nn.Linear(32 * 16, 10)

    def forward(self, x):
        return self.head(self.features(x).flatten(1))


def main() -> None:
    tm.seed_everything(0)
    train_dl = DataLoader(make_data(2000, 0), batch_size=64, shuffle=True)
    val_dl = DataLoader(make_data(400, 1), batch_size=128)
    test_dl = DataLoader(make_data(400, 2), batch_size=128)

    model = Net()
    loss_fn = nn.CrossEntropyLoss()
    tm.summary(model, input_shape=(1, 28, 28))
    tm.doctor(model, train_dl, loss_fn, val_dl=val_dl, quick=True)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    sched = tm.schedulers.warmup_cosine(opt, warmup_steps=30, total_steps=3 * len(train_dl))
    trainer = tm.Trainer(
        model,
        opt,
        loss_fn,
        scheduler=sched,
        ema=0.99,
        grad_clip=1.0,
        metrics=["acc", "f1"],
        run_dir="runs/",
        run_name="mnist_like",
    )
    trainer.fit(train_dl, val_dl, epochs=3, early_stopping=dict(patience=3))
    trainer.test(test_dl)
    tm.inspect(
        model,
        val_dl,
        init_state=trainer.init_state,
        history=trainer.history,
        update_ratios=trainer,
        run_dir=trainer.run_dir,
    )
    print("report:", tm.report(trainer.run_dir))


if __name__ == "__main__":
    main()
