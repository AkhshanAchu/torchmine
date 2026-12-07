"""Your own training loop, with torchmine pieces next to it (no Trainer)."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import torchmine as tm


def main() -> None:
    tm.seed_everything(0)
    x = torch.randn(1024, 16)
    y = (x[:, :4].sum(1) > 0).long()
    train_dl = DataLoader(TensorDataset(x[:900], y[:900]), batch_size=32, shuffle=True)
    val_x, val_y = x[900:], y[900:]

    model = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 2))
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)

    batch = next(iter(train_dl))
    tm.smoke_test(model, batch, loss_fn)
    tm.grad_check(model, batch, loss_fn)
    init = {k: v.clone() for k, v in model.named_parameters()}

    tracker = tm.Tracker(epochs=5, steps_per_epoch=len(train_dl), run_dir="runs/plain_loop")
    for _ in tracker.epochs():
        model.train()
        for xb, yb in tracker.steps(train_dl):
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            tracker.log(loss=loss, lr=optimizer.param_groups[0]["lr"])
        model.eval()
        with torch.no_grad():
            out = model(val_x)
            val_loss = loss_fn(out, val_y)
            val_acc = (out.argmax(1) == val_y).float().mean()
        tracker.end_epoch(val_loss=val_loss, val_acc=val_acc)

    tm.overfit_report(tracker.history)
    tm.weight_stats(model, init)


if __name__ == "__main__":
    main()
