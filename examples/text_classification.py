"""Text classification: TextCSV → SimpleTokenizer → text_loader → Trainer with a custom batch_fn."""

import csv
import random
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

import torchmine as tm

POS = ["great", "wonderful", "loved", "excellent", "fun", "brilliant"]
NEG = ["awful", "boring", "hated", "terrible", "dull", "bad"]
FILL = ["the", "movie", "was", "really", "plot", "acting", "and", "a", "story", "very"]


def make_csv(path: Path, n: int = 1200) -> None:
    rng = random.Random(0)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["review", "sentiment"])
        for _ in range(n):
            label = rng.random() < 0.5
            words = rng.choices(FILL, k=rng.randint(5, 25)) + rng.choices(
                POS if label else NEG, k=rng.randint(1, 3)
            )
            rng.shuffle(words)
            w.writerow([" ".join(words), "pos" if label else "neg"])


class BagOfEmbeddings(nn.Module):
    def __init__(self, vocab: int, dim: int = 32, n: int = 2) -> None:
        super().__init__()
        self.emb = nn.EmbeddingBag(vocab, dim, mode="mean", padding_idx=0)
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(dim, n))

    def forward(self, ids):
        return self.head(self.emb(ids))


def main() -> None:
    tm.seed_everything(0)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "reviews.csv"
        make_csv(p)
        ds = tm.data.TextCSV(p, text="review", label="sentiment")
        tm.data.describe(ds, plots=False)
        train_ds, val_ds = tm.data.split(ds, (0.8, 0.2))
        tok = tm.data.SimpleTokenizer.fit(train_ds, max_vocab=5000, min_freq=1)
        train_dl = tm.data.text_loader(train_ds, tok, max_len="p95", batch_size=32)
        val_dl = tm.data.text_loader(val_ds, tok, max_len="p95", batch_size=64, shuffle=False)

        model = BagOfEmbeddings(len(tok))
        tm.summary(model, (20,), dtype=torch.long)
        trainer = tm.Trainer(
            model,
            torch.optim.Adam(model.parameters(), lr=1e-2),
            nn.CrossEntropyLoss(),
            batch_fn=lambda b, device: (b[0], b[1]),
            run_dir=Path(tmp) / "runs",
        )
        trainer.fit(train_dl, val_dl, epochs=3)


if __name__ == "__main__":
    main()
