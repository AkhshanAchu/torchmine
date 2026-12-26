# torchmine

[![CI](https://github.com/AkhshanAchu/torchmine/actions/workflows/ci.yml/badge.svg)](https://github.com/AkhshanAchu/torchmine/actions/workflows/ci.yml) [![PyPI](https://img.shields.io/pypi/v/torchmine)](https://pypi.org/project/torchmine/)

**A supporter for plain PyTorch training. Not a framework.**

📖 **Documentation: [akhshanachu.github.io/torchmine](https://akhshanachu.github.io/torchmine/)**

You write normal PyTorch: your own `nn.Module`, any `torch.optim` optimizer, any loss, any `DataLoader`. torchmine stands next to it and checks, tracks, plots and warns. Every feature is a standalone function, so you can use one piece without adopting the rest.

```python
import torch
import torchmine as tm

tm.summary(model, input_shape=(3, 224, 224))   # layer shapes, params, devices
tm.doctor(model, train_dl, loss_fn)            # smoke test, grad flow, NaNs, loader speed

trainer = tm.Trainer(model, optimizer, loss_fn, amp=True, ema=True)
trainer.fit(train_dl, val_dl, epochs=20)
trainer.test(test_dl)

tm.inspect(model, val_dl)                      # how well did it learn?
```

Nothing is wrapped or replaced. `trainer.model` is your model, `trainer.optimizer` is your optimizer.

---

## Install

```bash
pip install torchmine            # core: torch, numpy, tqdm
pip install torchmine[all]       # + rich, tensorboard, matplotlib, pynvml, torchvision, pillow
```

Requires Python 3.10+ and PyTorch 2.1+ (CPU, CUDA or MPS). CI tests on the latest Python with the latest PyTorch.

Optional extras: `[rich]`, `[tb]`, `[plots]`, `[vision]`, `[gpu]`. Every feature that needs an extra degrades gracefully with a one-line message if it is missing.

From source:

```bash
pip install -e ".[dev]"
pytest -q            # CPU-only, < 2 minutes
ruff check . && ruff format --check .
```

Full documentation is hosted at **[akhshanachu.github.io/torchmine](https://akhshanachu.github.io/torchmine/)**; the Markdown sources live in [`docs/`](https://github.com/AkhshanAchu/torchmine/tree/main/docs/): [training](https://github.com/AkhshanAchu/torchmine/blob/main/docs/training.md), [checks](https://github.com/AkhshanAchu/torchmine/blob/main/docs/checks.md), [inspection](https://github.com/AkhshanAchu/torchmine/blob/main/docs/inspection.md), [data](https://github.com/AkhshanAchu/torchmine/blob/main/docs/data.md), [losses](https://github.com/AkhshanAchu/torchmine/blob/main/docs/losses.md), [activations](https://github.com/AkhshanAchu/torchmine/blob/main/docs/activations.md), [layers](https://github.com/AkhshanAchu/torchmine/blob/main/docs/layers.md), [visualization](https://github.com/AkhshanAchu/torchmine/blob/main/docs/visualization.md), [utilities](https://github.com/AkhshanAchu/torchmine/blob/main/docs/utilities.md), [FAQ](https://github.com/AkhshanAchu/torchmine/blob/main/docs/faq.md). Runnable examples (CPU, synthetic data, under a minute each) are in [`examples/`](https://github.com/AkhshanAchu/torchmine/tree/main/examples/).

---

## Contents

2. [Training](#training)
3. [Checks (before training)](#checks)
4. [Inspection (after training)](#inspection)
5. [Data](#data)
6. [Losses, activations and layers](#losses-activations-and-layers)
7. [Visualization and reports](#visualization-and-reports)
8. [Utilities](#utilities)
9. [Run folder layout](#run-folder-layout)

---

## Training

### Trainer

```python
trainer = tm.Trainer(
    model, optimizer, loss_fn,
    device="auto",            # cuda > mps > cpu
    amp=True,                 # bf16 if supported, else fp16
    grad_accum=4,
    grad_clip=1.0,
    scheduler=None,           # any torch scheduler, or tm.schedulers.warmup_cosine(...)
    ema=0.999,                # weight EMA decay, or False
    compile=False,            # torch.compile
    channels_last=False,
    metrics=["acc", "f1"],    # names or callables (preds, targets) -> float
    run_dir="runs/",
    logger=["csv", "tensorboard"],
    callbacks=[],
)

history = trainer.fit(train_dl, val_dl, epochs=20, val_every=1,
                      early_stopping=dict(monitor="val_loss", patience=5))
results = trainer.test(test_dl)
preds   = trainer.predict(dl_or_tensor)
```

Batches can be `(x, y)`, `(x, y, *extra)`, or a dict. For anything else, pass `batch_fn=lambda batch, device: (x, y)`.

For custom training steps, pass `step_fn=my_step(model, batch, loss_fn) -> loss` and torchmine handles everything around it (AMP, accumulation, clipping, logging).

### Plain loop users

Don't want the Trainer? Use the pieces inside your own loop:

```python
tracker = tm.Tracker(epochs=20, steps_per_epoch=len(train_dl))
for epoch in tracker.epochs():
    for x, y in tracker.steps(train_dl):
        loss = loss_fn(model(x), y)
        loss.backward(); optimizer.step(); optimizer.zero_grad()
        tracker.log(loss=loss, lr=optimizer.param_groups[0]["lr"])
    tracker.end_epoch(val_loss=evaluate(model, val_dl))
```

### Features

| Feature | How |
|---|---|
| Live dashboard (rich, tqdm fallback) | default on |
| Best/last checkpoints | automatic in `run_dir` |
| Auto-resume | `trainer.fit(..., resume=True)` |
| Graceful Ctrl+C | saves checkpoint and report, exits cleanly |
| NaN guard | `nan_guard="rollback"` rolls back, halves LR, continues. `"stop"` stops. |
| Auto batch size | `tm.find_batch_size(model, dataset)` or `batch_size="auto"` with `trainer.fit_dataset(...)` |
| LR finder | `trainer.lr_find(train_dl)` |
| EMA / SWA | `ema=0.999`, `swa=dict(start_epoch=15)` |
| Notifications | `notify="discord:<webhook>"`, `"telegram:<token>:<chat>"`, `"desktop"` |
| Callbacks | any object with `on_fit_start`, `on_epoch_end`, `on_batch_end`, ... |

### Schedulers

`tm.schedulers.warmup_cosine(optimizer, warmup_steps, total_steps)`, `warmup_linear`, `one_cycle`. All return standard `torch.optim.lr_scheduler.LRScheduler` objects. `tm.plot_lr(scheduler, steps)` draws the schedule **before** you train.

---

## Checks

Run before training. Each returns a `CheckResult` (status ok/warn/fail, message, fix, data) and prints a line.

```python
tm.doctor(model, train_dl, loss_fn, val_dl=None, test_dl=None)
```

runs all of these:

| Check | What it catches |
|---|---|
| `tm.smoke_test(model, batch, loss_fn, optimizer=None)` | crashes, shape errors, dtype/device mismatch in forward + backward |
| `tm.overfit_one_batch(model, batch, loss_fn, steps=100)` | loss that can't go to ~0 on one batch means a bug |
| `tm.grad_check(model, batch, loss_fn)` | `None` grads (disconnected layers), vanishing/exploding norms, NaN/Inf |
| `tm.check_leakage(train_ds, val_ds, test_ds)` | duplicate samples across splits |
| `tm.loader_speed(dl, model=None)` | data loading slower than compute |
| `tm.find_batch_size(model, dataset_or_shape)` | largest batch that fits VRAM, minus a 10% margin |
| `tm.check_init(model, batch)` | activation std collapsing or exploding through depth |
| `tm.check_shapes(model, batch, loss_fn=None)` | layer-by-layer input → output shape trace that names the layer where a shape breaks |
| `tm.profile(model, batch, loss_fn=None)` | time and memory per layer, the bottleneck layer and the top ops (torch.profiler) |
| `tm.compare_models(a, b, batch)` | whether two models compute the same function (after refactoring, `reparameterize()`, fp16/quantization, ported weights) and the first layer that differs |

### Model summary

```python
tm.summary(model, input_shape=(3, 224, 224))   # or input_data=tensor / dict
```

Shows every layer's output shape, params (trainable/frozen), device, dtype, plus total params, model size in MB and estimated activation memory. `tm.summary(model, (seq_len,), dtype=torch.long)` works for text models.

---

## Inspection

How well did the model learn?

```python
report = tm.inspect(model, val_dl, init_state=trainer.init_state)
```

| Piece | Function |
|---|---|
| Per-layer weight stats and distance moved from init | `tm.weight_stats(model, init_state)` |
| Update-to-weight ratio (healthy ~1e-3) | tracked during training, `tm.update_ratio(trainer)` |
| Dead ReLU neurons | `tm.dead_neurons(model, dl)` |
| Spectral analysis, effective rank, heavy-tail alpha | `tm.spectral(model)` |
| Train/val gap and overfitting epoch | `tm.overfit_report(history)` |
| Calibration (ECE + reliability diagram) | `tm.calibration(model, dl)` |
| Grad-CAM for images | `tm.gradcam(model, images, target_layer)` |
| Embeddings to TensorBoard projector | `tm.embeddings(model, dl, layer)` |
| Confusion matrix, per-class metrics, worst samples | `tm.evaluate(model, dl, num_classes)` |

---

## Data

### Images

```python
ds = tm.data.ImageFolder("dataset/", transform=None, recursive=True)
train_ds, val_ds, test_ds = tm.data.split(ds, (0.8, 0.1, 0.1), stratify=True, seed=0)
```

- Walks nested folders, infers classes from the folder name directly above the image (or set `class_depth`).
- Also supports `split_dirs=True` for `dataset/train/<class>/`, `dataset/val/<class>/` layouts.
- Skips and reports corrupt files. Returns a normal `torch.utils.data.Dataset`.

```python
stats = tm.data.describe(ds)        # alias: ds.describe()
```

Shows count per class, imbalance ratio, image size and aspect-ratio distribution, channel mean/std, grayscale/RGBA counts, duplicates.

```python
tfms = tm.data.suggest_transforms(ds, task="classification")
```

Returns real `torchvision.transforms.v2.Compose` objects (`train`, `val`), and prints them as copy-pasteable code with a reason per line.

### Imbalance

```python
tm.data.class_weights(ds)              # tensor, pass to CrossEntropyLoss(weight=...)
tm.data.balanced_sampler(ds)           # WeightedRandomSampler
tm.suggest_loss(ds)                    # prints a recommendation
```

### Text

```python
ds = tm.data.TextFolder("texts/")                    # <class>/*.txt
ds = tm.data.TextCSV("data.csv", text="review", label="sentiment")
tm.data.describe(ds)       # length percentiles, vocab size, class balance, empty/duplicate rows
tok = tm.data.SimpleTokenizer.fit(ds, max_vocab=30000)   # or any HF tokenizer
dl = tm.data.text_loader(ds, tokenizer=tok, max_len="p95", batch_size=32)
```

`max_len="p95"` picks the 95th-percentile length. Padding and collate are handled for you.

### Generic

`tm.data.describe(tensor_dataset)` works for any dataset that returns `(x, y)`.

---

## Losses, activations and layers

All are `nn.Module` with a matching function in `tm.nn.functional`.

**Losses** (`tm.nn`):

| Loss | Use when |
|---|---|
| `FocalLoss(gamma=2, alpha=None)` | class imbalance, hard examples |
| `ClassBalancedLoss(samples_per_class, beta=0.999, base="focal")` | long-tail imbalance |
| `LDAMLoss(samples_per_class)` | long-tail imbalance |
| `PolyLoss(epsilon=1.0)` | drop-in CE improvement |
| `AsymmetricLoss(gamma_neg=4, gamma_pos=0)` | multi-label |
| `DiceLoss`, `TverskyLoss`, `FocalTverskyLoss`, `LovaszSoftmaxLoss`, `DiceCELoss` | segmentation |
| `SymmetricCELoss`, `GeneralizedCELoss` | noisy labels |
| `SupConLoss`, `InfoNCELoss`, `SigmoidContrastiveLoss` | contrastive / metric learning |
| `ArcFace`, `CosFace` | margin heads for embedding classification |

**Activations** (`tm.nn`): `SwiGLU`, `GeGLU`, `ReGLU`, `SquaredReLU`, `StarReLU`, `Snake`, plus learnable `SplineActivation` (trainable B-spline curve, starts equal to SiLU/GELU/...) and `RationalActivation` (Padé unit). Built-in torch activations are not duplicated.

**Layers** (`tm.nn`): research building blocks in pure PyTorch, CPU-safe and autocast-safe, with argument and shape validation.

| Family | Layers |
|---|---|
| Kolmogorov–Arnold | `KANLinear`, `KAN`, `ChebyKANLinear`, `LegendreKANLinear`, `WavKANLinear` |
| Efficient convs | `DepthwiseSeparableConv2d`, `GhostConv2d`, `PartialConv2d`, `MixConv2d`, `LargeKernelConv2d`, `OctaveConv2d`, `WSConv2d` |
| Difference / reparam convs | `CDConv2d`, `PixelDifferenceConv2d`, `RepVGGBlock` (fuse with `.reparameterize()`) |
| Dynamic convs | `DeformConv2d` (DCNv1/v2), `DynamicSnakeConv2d`, `DynamicSnakeBlock`, `CondConv2d`, `DynamicConv2d`, `ODConv2d`, `Involution2d` |
| Attention gates | `SEBlock`, `ECA`, `CoordAttention`, `SimAM`, `TripletAttention`, `PolarizedSelfAttention`, `GlobalContextBlock` |
| Attention / mixing | `NeighborhoodAttention2d`, `AxialAttention2d`, `CrissCrossAttention`, `FocalModulation`, `CrossCovarianceAttention`, `ExternalAttention`, `MultiHeadLatentAttention`, `MixerBlock`, `GMLPBlock`, `MixtureOfExperts` |
| Fourier | `SpectralConv1d`, `SpectralConv2d`, `FNOBlock2d`, `AFNO2d`, `GlobalFilter2d`, `FFC2d` |
| Graph | `GCNConv`, `GATConv`, `EdgeConv` |
| Recurrent | `ConvLSTM`, `ConvGRU`, `RecurrentConv2d`, `RecurrentResidualBlock` |

```python
head = torch.nn.Sequential(tm.nn.KANLinear(64, 32), tm.nn.SplineActivation(), tm.nn.KANLinear(32, 10))
```

---

## Visualization and reports

TensorBoard is the main backend. PNGs are also saved to `run_dir/plots/`.

- Loss/metric curves, LR schedule, gradient norms, update ratios
- Weight and gradient histograms per layer, per epoch
- Sample prediction grid each epoch (wrong predictions in red)
- Confusion matrix, per-class F1, PR/ROC curves, reliability diagram
- Worst-predicted samples
- **`report.html`**: one self-contained file with config, environment, best metrics, all plots and inspection results.

```python
tm.report(run_dir)                  # rebuild report from a run folder
tm.compare("runs/")                 # table + overlaid curves across runs
```

---

## Utilities

```python
tm.seed_everything(42, deterministic=False)
tm.get_device()                     # "cuda" | "mps" | "cpu"
tm.to_device(batch, device)         # nested tuples/lists/dicts
tm.count_params(model)
tm.freeze(model.backbone); tm.unfreeze(model.head)
tm.gpu_status()                     # util, memory, temperature
tm.notify("done", target="desktop")
```

---

## Run folder layout

```
runs/2026-12-07_1704_resnet18/
  config.json        hyperparams, model name, optimizer, loss
  env.json           torch/cuda/python versions, GPU, git hash
  history.csv        per-epoch metrics
  steps.csv          step-level scalars (step, key, value)
  checkpoints/       best.pt, last.pt (epoch_N.pt, swa.pt)
  tensorboard/
  plots/
  update_ratios.json, train_meta.json
  test_results.json, inspect.json, doctor.json, data_stats.json   (when produced)
  report.html
```

`tm.doctor(..., run_dir=...)` and `tm.data.describe(..., save=run_dir)` drop their results into the folder so `tm.report(run_dir)` includes them.

---

Made with ❤️ by NiceGuy
