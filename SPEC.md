# torchmine — Implementation Spec

This is the build spec. README.md is the user-facing doc. When they disagree, this file wins for behavior and README.md wins for public names. Fix README.md to match whatever ships.

---

## 0. Global rules

### 0.1 Torch compatibility contract
- Accept: any `nn.Module`, any `torch.optim.Optimizer`, any loss callable `(outputs, targets) -> Tensor`, any `Dataset`/`IterableDataset`, any `DataLoader`.
- Never wrap, subclass or replace the user's model/optimizer. `trainer.model is model` must be true (except when `compile=True`; then keep the original at `trainer.raw_model`).
- Datasets we create subclass `torch.utils.data.Dataset` and return `(x, y)`.
- Losses and activations subclass `nn.Module`; each has a pure function in `torchmine.nn.functional`.
- Schedulers return real `torch.optim.lr_scheduler.LRScheduler` instances.
- Transforms return real `torchvision.transforms.v2` objects.
- Must work on CPU, CUDA and MPS. Must work with `torch>=2.1`.

### 0.2 Batch handling (shared helper `torchmine/utils/batch.py`)
- `unpack(batch) -> (inputs, targets, extra)`:
  - tuple/list len 2 → `(b[0], b[1], ())`
  - tuple/list len > 2 → `(b[0], b[1], b[2:])`
  - dict → inputs = dict without keys `"label"|"labels"|"target"|"targets"|"y"`; targets = that key's value
  - user `batch_fn(batch, device) -> (inputs, targets)` overrides everything
- `forward(model, inputs)`: dict → `model(**inputs)`; tuple → `model(*inputs)`; else `model(inputs)`.
- Outputs: if model returns a dict/HF-style object with `.logits` or `["logits"]`, use that for metrics; if it has `.loss`, allow `loss_fn=None` and use it.
- `to_device(obj, device, non_blocking=True)`: recursive over tensor/list/tuple/dict/namedtuple/dataclass.

### 0.3 Results
- Every check returns `CheckResult(name, status: Literal["ok","warn","fail"], message, fix: str|None, data: dict)`.
- Every check also prints a single line: `✅ name — message`, `⚠️ name — message → fix`, `❌ name — message → fix`. Respect `verbose=False`.
- `doctor()` returns `DoctorReport(results: list[CheckResult])` with `.ok`, `.to_dict()`, `__repr__` table.

### 0.4 Optional dependencies
Core: `torch`, `numpy`, `tqdm`.
Extras:
- `rich`: dashboard
- `tensorboard`: TB logging
- `matplotlib`: plots, report images
- `pynvml` (`nvidia-ml-py`): GPU util/temp
- `torchvision`, `pillow`: image data, transforms, Grad-CAM image overlays
- `scikit-learn`: not required; implement metrics in torch

Use a single `torchmine/_optional.py` with `require(name, extra)` that raises `ImportError("pip install torchmine[extra]")`, and `has(name) -> bool` for graceful fallback.

### 0.5 Logging/printing
- One module `torchmine/_console.py` that uses rich if present, else plain print. All user-facing output goes through it.
- Global `tm.set_verbosity("quiet"|"normal"|"debug")`.

---

## 1. Package layout

```
torchmine/
  __init__.py            re-exports the public API listed in README
  _optional.py
  _console.py
  train/
    trainer.py           Trainer
    tracker.py           Tracker (for plain loops)
    callbacks.py         Callback base (protocol), EarlyStopping, ModelCheckpoint, LRMonitor
    checkpoint.py        save/load/resume
    schedulers.py        warmup_cosine, warmup_linear, one_cycle, plot_lr
    ema.py               ModelEMA
    swa.py               thin wrapper over torch.optim.swa_utils
    amp.py               autocast dtype selection, GradScaler
    nan_guard.py
    lr_find.py
    metrics.py           accuracy, topk, precision/recall/f1 (macro/micro), confusion matrix, mse/mae, iou, dice
  check/
    doctor.py
    smoke.py             smoke_test, overfit_one_batch
    grads.py             grad_check
    init.py              check_init
    leakage.py
    loader.py            loader_speed
    batch_size.py        find_batch_size
    summary.py           summary
    shapes.py            check_shapes
    profile.py           profile
    equivalence.py       compare_models
  inspection/            (named `inspection`, not `inspect`, so the subpackage can't shadow tm.inspect())
    report.py            inspect()
    weights.py           weight_stats, update_ratio
    neurons.py           dead_neurons
    spectral.py
    overfit.py
    calibration.py
    gradcam.py
    embeddings.py
    evaluate.py
  data/
    image.py             ImageFolder
    text.py              TextFolder, TextCSV, SimpleTokenizer, text_loader
    split.py
    stats.py             describe
    transforms.py        suggest_transforms
    imbalance.py         class_weights, balanced_sampler, suggest_loss
    hashing.py           image/text hashing for dupes & leakage
  nn/
    losses/              one file per family
    activations.py
    functional.py
    layers/              research layers, one file per family (kan, conv, attention, fourier, ...)
  viz/
    dashboard.py         rich live + tqdm fallback
    tensorboard.py
    plots.py             matplotlib figures, all return Figure and optionally save
    report.py            HTML report builder
    compare.py
  utils/
    batch.py
    device.py
    seed.py
    run_dir.py
    params.py            count_params, freeze, unfreeze
    gpu.py
    notify.py
tests/
docs/
examples/
```

---

## 2. Training

### 2.1 `Trainer`
```python
Trainer(model, optimizer, loss_fn=None, *, device="auto", amp=False, amp_dtype="auto",
        grad_accum=1, grad_clip=None, scheduler=None, scheduler_step="batch"|"epoch"|"auto",
        ema=False, swa=None, compile=False, channels_last=False,
        metrics=None, task="auto", run_dir="runs/", run_name=None,
        logger=("csv",), callbacks=(), batch_fn=None, step_fn=None,
        nan_guard="warn", notify=None, dashboard="auto", seed=None)
```
- `device="auto"` → `utils.device.get_device()`. Moves model once.
- `amp=True`: CUDA → bf16 if `torch.cuda.is_bf16_supported()` else fp16 + `GradScaler`; MPS → fp16 autocast if supported, else disable with warning; CPU → bf16 autocast.
- `grad_accum`: divide loss by N, step every N batches and on last batch.
- `grad_clip`: `clip_grad_norm_` after unscale; log the pre-clip total norm every step.
- `scheduler_step="auto"`: `OneCycleLR`, `CyclicLR` and our warmup schedulers → per batch; others → per epoch; `ReduceLROnPlateau` → per epoch with `val_loss`.
- `ema`: float decay or True (0.999). Validation uses EMA weights if enabled; log both if `log_ema_and_raw=True`.
- `swa=dict(start_epoch=int, lr=float)`: use `torch.optim.swa_utils`; call `update_bn` at end.
- `task="auto"`: infer from first batch: targets long 1-D + outputs 2-D → `"multiclass"`; float targets same shape as outputs and values in {0,1} → `"multilabel"`; float targets → `"regression"`; targets 3-D long + outputs 4-D → `"segmentation"`. Picks default metrics.
- Stores `init_state = {k: v.detach().cpu().clone()}` of params at start (for inspect). Skip when total params > 500M unless `keep_init=True`.

Methods:
- `fit(train_dl, val_dl=None, epochs=1, *, val_every=1, val_every_steps=None, early_stopping=None, resume=False, max_steps=None) -> History`
- `fit_dataset(train_ds, val_ds=None, batch_size="auto", num_workers="auto", **fit_kwargs)` builds loaders; `"auto"` batch size calls `find_batch_size`; `num_workers="auto"` → `min(8, os.cpu_count())`, `pin_memory=cuda`.
- `evaluate(dl) -> dict`, `test(dl) -> dict` (test also writes `test_results.json` and confusion matrix plot when classification).
- `predict(dl_or_tensor, return_targets=False) -> Tensor` (concat outputs on CPU).
- `lr_find(train_dl, start_lr=1e-7, end_lr=10, steps=100, smooth=0.98) -> LRFindResult(lrs, losses, suggestion)`. Restores model/optimizer state afterwards. Suggestion = steepest negative gradient of smoothed loss. Plot saved.
- `save(path)`, `load(path)`.
- Attributes: `model`, `raw_model`, `optimizer`, `scheduler`, `history`, `run_dir`, `best_metric`, `epoch`, `global_step`, `init_state`.

`History`: list of per-epoch dicts plus `.to_csv()`, `.best(monitor, mode)`, `.plot()`.

### 2.2 Step internals (in order)
1. `unpack` → `to_device` → `channels_last` if set.
2. autocast forward; `loss = step_fn(...)` if given else `loss_fn(outputs, targets)`.
3. NaN guard check on loss.
4. backward (scaled), accumulate.
5. On step: unscale, compute grad norm, clip, `optimizer.step`, scaler update, `zero_grad(set_to_none=True)`, scheduler step, EMA update.
6. Every `log_every` steps (default 10 or 20 per epoch, whichever is fewer): update ratio per layer (‖lr·grad‖/‖w‖ approx: store weight before step and compute ‖Δw‖/‖w‖), grad norm, lr, throughput, GPU mem.
7. Callbacks `on_batch_end`.

### 2.3 NaN guard
`nan_guard="warn"|"stop"|"rollback"|"off"`. On non-finite loss or grad norm:
- warn: skip step, zero grads, count; if > 10 consecutive, escalate to stop.
- stop: save `last.pt`, raise `NonFiniteLossError` with the step, last good lr and suggestion.
- rollback: reload last good checkpoint (in memory snapshot every epoch), multiply all lrs by 0.5, continue; max 3 rollbacks.

### 2.4 Checkpointing
`checkpoint.pt` contents: `model`, `optimizer`, `scheduler`, `scaler`, `ema`, `epoch`, `global_step`, `best_metric`, `history`, `config`, `rng_states` (python, numpy, torch, cuda).
- `best.pt` by `monitor` (default `val_loss`, mode min; if no val, `train_loss`).
- `last.pt` every epoch. `save_every=N` epochs optional keeps `epoch_{n}.pt`.
- `resume=True` finds `last.pt` in `run_dir/run_name` and restores everything including RNG.
- `KeyboardInterrupt` during fit: save `last.pt`, write report, print resume command, re-raise only if `raise_on_interrupt=True`, else return history.

### 2.5 Callbacks
Protocol (duck-typed, no base class required; `Callback` exists for convenience):
`on_fit_start, on_fit_end, on_epoch_start, on_epoch_end, on_batch_start, on_batch_end, on_validation_end, on_exception`. Each receives `(trainer, **kwargs)`. A callback can set `trainer.should_stop = True`.

Built-in: `EarlyStopping(monitor, patience, mode, min_delta)`, `ModelCheckpoint`, `LRMonitor`, `GradHistogram(every=1)`, `SamplePredictions(n=16)`, `Notify(target)`.

### 2.6 Tracker (plain-loop users)
```python
Tracker(epochs, steps_per_epoch=None, run_dir=None, logger=("csv",), dashboard="auto")
.epochs() -> iterator of ints
.steps(iterable) -> wraps iterable with progress
.log(**scalars)            tensors → .item(), running mean per epoch
.end_epoch(**scalars)      prints epoch table row, writes history
.history
```

### 2.7 Dashboard (`viz/dashboard.py`)
Rich live layout when rich available and stdout is a TTY, else tqdm, else plain prints (`dashboard="plain"`). Notebooks: tqdm.auto.
Shows: epoch x/N, step bar with ETA, it/s, samples/s, running loss, lr, grad norm, GPU util/mem/temp (pynvml), and an epoch table: epoch, train_loss, val_loss, metrics, time, with best value green and ↑/↓ arrows vs previous epoch. Loss sparkline (unicode ▁▂▃▄▅▆▇█) of last 50 logged values. Warnings appear in a panel below, deduplicated.

### 2.8 Schedulers
- `warmup_cosine(optimizer, warmup_steps, total_steps, min_lr_ratio=0.0)` → `LambdaLR`.
- `warmup_linear(optimizer, warmup_steps, total_steps)`.
- `one_cycle(optimizer, max_lr, total_steps, **kw)` → `OneCycleLR`.
- `plot_lr(scheduler_or_factory, steps, save=None) -> Figure`: deep-copies optimizer/scheduler, simulates, never mutates the originals.

### 2.9 Metrics
Pure torch, accumulating classes with `update(preds, targets)`, `compute()`, `reset()`. Names usable as strings: `acc`, `top5`, `precision`, `recall`, `f1` (macro default), `f1_micro`, `mse`, `mae`, `rmse`, `r2`, `iou`, `dice`, `auroc` (binary/ovr via rank method). Any callable `(preds, targets) -> float` accepted and averaged per batch weighted by batch size.

### 2.10 Loggers
`csv` (always cheap), `tensorboard`, `wandb` (only if installed and `logger` includes it). Single `Logger` interface: `log_scalars(dict, step)`, `log_histogram(name, tensor, step)`, `log_image(name, img, step)`, `log_figure(name, fig, step)`, `log_hparams(dict, metrics)`, `close()`.

---

## 3. Checks

All take `verbose=True` and return `CheckResult`. None mutate the model permanently (save/restore `state_dict` and optimizer state; restore `model.train()/eval()` mode).

- `smoke_test(model, batch, loss_fn, optimizer=None, device="auto")`: forward + backward on one batch; catch exceptions and translate common ones into fixes (shape mismatch → print shapes of outputs vs targets; dtype long vs float for CE/BCE; device mismatch → name the offending tensor/param; CE with targets out of range → show max target vs num outputs).
- `overfit_one_batch(model, batch, loss_fn, steps=100, lr=1e-3)`: Adam on a deep-copied model; pass if final loss < 10% of initial (or < 0.05 abs). Return loss curve in `data`.
- `grad_check(model, batch, loss_fn)`: per-parameter: `grad is None` and `requires_grad` → fail (list names); grad norm < 1e-7 → warn vanishing; > 1e3 → warn exploding; non-finite → fail. Also report the ratio of max/min layer grad norm. Table output.
- `check_init(model, batch)`: forward hooks on leaf modules; record output std per layer; warn if std drops below 1e-3 or grows above 1e3 across depth, or ratio last/first < 0.01 or > 100.
- `check_leakage(*datasets, method="hash")`: hash each sample (images: 8x8 average hash of the tensor/file + exact md5 of bytes if files; text: normalized-string md5; tensors: md5 of bytes). Report counts of overlaps per pair, plus example indices. Limit with `max_samples`.
- `loader_speed(dl, model=None, batches=20)`: time `next()` on loader vs forward+backward time. If data_time > 0.3·total → warn with suggested `num_workers`, `pin_memory`, `persistent_workers`, and if images, "decode at lower resolution / cache".
- `find_batch_size(model, dataset_or_input_shape, loss_fn=None, start=2, max_bs=4096, margin=0.1, amp=False) -> int`: double until OOM, then binary search; run full forward+backward(+optimizer step with temp Adam for memory realism); `torch.cuda.empty_cache()` between tries; final = floor(found·(1−margin)) rounded down to a multiple of 8 when ≥ 8. CPU/MPS: warn and return a heuristic. Print what was chosen and why.
- `check_shapes(model, batch, loss_fn=None, depth=None)`: forward pre/post hooks on every module record input and output shapes. On an exception the deepest module still running is the failing layer; a layer-specific hint (Linear in_features, conv channels/rank/kernel size, BatchNorm features/batch 1, LayerNorm shape, Embedding range) is preferred, else `translate_error`. Errors outside any module are reported as "in Model.forward after `<last layer>`". With `loss_fn`, the loss is evaluated and silent broadcasting warnings turn into `warn`. Train mode, no grad, state restored.
- `profile(model, batch, loss_fn=None, steps=5, warmup=2, depth=None, sort="self_time", top=20, ops=True) -> ProfileResult`: hook timers per module (synchronizing CUDA/MPS) give inclusive and self time, calls, output MB and on CUDA the allocated-memory delta; hook bookkeeping is charged to the child, not the parent. Without `loss_fn`: eval + no grad; with it: train mode, forward + backward, backward total reported. `ops=True` runs `torch.profiler` once and lists the top `aten::` ops by self time. `bottleneck` ignores pure containers.
- `compare_models(a, b, batch, rtol=1e-4, atol=1e-5, layers=True)`: both models in eval mode under no grad, inputs moved to each model's device and cast to its float dtype; nested outputs compared in float64 (max abs/rel diff, mismatch %, top-1 agreement for 2D logits). On a mismatch, reruns with hooks and names the first module (matched by name and shape, execution order) whose output differs.
- `doctor(model, train_dl, loss_fn, val_dl=None, test_dl=None, optimizer=None, quick=False)`: summary (short), smoke_test, grad_check, check_init, overfit_one_batch (skip when quick), loader_speed, check_leakage (datasets from loaders), class balance via `describe` if labels available. Ends with ✅/⚠️/❌ table and overall verdict.

### 3.1 `summary`
```python
summary(model, input_shape=None, input_data=None, batch_size=2, dtype=None, device="auto",
        depth=3, col=("output_shape","params","trainable","device","dtype"), verbose=True) -> SummaryResult
```
Forward hooks on modules up to `depth`. Handles tuple/dict outputs (show each shape). Totals: total/trainable/frozen params, param size MB, buffer size MB, estimated forward activation MB (sum of output tensor bytes). Works for text (`dtype=torch.long`, random ints in `[0, vocab)`; infer vocab from first `nn.Embedding`). Restores train/eval mode. `SummaryResult` has `.layers` (list of dicts) and `__str__`.

---

## 4. Inspection

`inspect(model, dl=None, init_state=None, history=None, num_classes=None, max_batches=20) -> InspectReport`. Runs whatever is possible given inputs; writes `inspect.json` and plots if `run_dir` given.

- `weight_stats(model, init_state=None)`: per param tensor: shape, mean, std, L2 norm, frac near zero (|w|<1e-6), relative change `‖w−w0‖/‖w0‖`. Flag layers with relative change < 1e-3 ("barely learned") or that are frozen.
- `update_ratio` history: logged in training; inspection summarizes median per layer; healthy band 1e-4..1e-2.
- `dead_neurons(model, dl, max_batches=10)`: hooks after ReLU/GELU/etc. modules (and `F.relu` via module-level only); a unit is dead if activation ≤ 0 for all samples (ReLU family) — report % per layer.
- `spectral(model)`: for Linear and Conv (reshape to 2-D): singular values (on CPU, float32; for matrices > 4096 dims use randomized SVD via `torch.svd_lowrank`), stable rank `‖W‖_F²/‖W‖_2²`, effective rank (entropy of normalized singular values), and power-law alpha via simple MLE fit on the tail of the eigenvalue distribution of `WᵀW` (xmin = median). Interpretation hint: alpha in ~2–6 usually well-trained, > 6 under-trained, < 2 possibly over-fit. Label these as heuristics.
- `overfit_report(history)`: gap curve, epoch where val loss is minimal, epochs since; verdict text.
- `calibration(model, dl, n_bins=15)`: ECE, MCE, reliability diagram figure; optional `temperature_scale(model, val_dl) -> float` returning the fitted temperature (does not modify model).
- `gradcam(model, images, target_layer=None, class_idx=None) -> Tensor heatmaps`: if `target_layer` None, pick last Conv2d. `gradcam_overlay(images, heatmaps)` returns RGB tensors; saved as grid.
- `embeddings(model, dl, layer=None, max_samples=2000)`: hook layer (default: input to last Linear), write to TB projector with labels and image thumbnails when images.
- `evaluate(model, dl, num_classes=None, task="auto")`: preds/targets, confusion matrix, per-class precision/recall/F1/support, PR/ROC curves for classification, `worst(k)` samples by loss with indices.

---

## 5. Data

### 5.1 `ImageFolder`
```python
ImageFolder(root, transform=None, target_transform=None, recursive=True, class_depth=-1,
            extensions=IMG_EXTS, split_dirs=False, verify="fast"|"full"|"none", loader="pil")
```
- `class_depth=-1`: class = immediate parent folder; `1` = first folder under root, so `root/cat/indoor/x.jpg` → `cat`.
- `split_dirs=True`: detects `train/val/test` (also `valid`, `validation`) top-level folders and exposes `.splits` dict of datasets sharing one class mapping.
- Attributes: `classes`, `class_to_idx`, `samples` (path, idx), `targets`, `skipped` (path, reason).
- `verify="fast"`: header check with PIL `verify()`; `"full"`: full decode; bad files skipped and listed.
- Default output without transform: `torchvision.transforms.v2.functional.to_image` → uint8 tensor CHW. (Document that users should add `ToDtype(float32, scale=True)`; `suggest_transforms` does it.)
- `.describe()` → `data.describe(self)`.

### 5.2 `split(ds, fractions, stratify=True, seed=0)` → `torch.utils.data.Subset`s. Stratify uses `ds.targets` if present, else iterates labels once.

### 5.3 `describe(ds, max_samples=5000, plots=True)`
Returns `DataStats` dataclass, prints a table.
- Classification: counts per class, imbalance ratio (max/min), entropy-normalized balance score, bar chart.
- Images: width/height/aspect percentiles, mode counts (RGB/L/RGBA/CMYK), channel mean/std computed on float [0,1] from a sample (resize-free, streaming Welford), duplicate count, file size percentiles.
- Text: char and token (whitespace) length percentiles p50/p90/p95/p99/max, vocab size, top tokens, empty rows, duplicate rows, language-agnostic.
- Generic tensors: x shape/dtype, per-feature mean/std/min/max, NaN count, target stats.

### 5.4 `suggest_transforms(ds, task="classification", image_size="auto", strength="medium") -> SuggestedTransforms(train, val, code)`
Rules (print reason per line):
- size: `"auto"` = median short side snapped to {64, 96, 128, 160, 224, 256, 320, 384, 512}; small datasets (<1k) or tiny images keep native.
- train: `RandomResizedCrop(size, scale=(0.6 or 0.8,1))`, `RandomHorizontalFlip` unless a `no_flip=True` (text/digits), `ColorJitter` light for RGB, `RandAugment`/`TrivialAugmentWide` when strength="strong" and n ≥ 5k, `RandomErasing` when strong.
- grayscale-majority datasets: convert to 1 channel or `Grayscale(3)` if user sets `channels=3`.
- val: `Resize(int(size/0.875))`, `CenterCrop(size)`.
- both end with `ToImage()`, `ToDtype(torch.float32, scale=True)`, `Normalize(mean, std)` using computed stats (or ImageNet stats when `pretrained=True`).
- `code` is a string of valid Python that builds exactly these objects.

### 5.5 Imbalance
- `class_weights(ds, method="inverse"|"sqrt_inverse"|"effective", beta=0.999) -> Tensor` normalized to mean 1.
- `balanced_sampler(ds, replacement=True) -> WeightedRandomSampler`.
- `suggest_loss(ds_or_stats, task="auto")`: ratio < 3 → CE; 3–20 → CE with weights or Focal; > 20 → ClassBalanced/LDAM or balanced sampler; multilabel → AsymmetricLoss; segmentation → DiceCE. Prints rationale; returns an instantiated loss module.

### 5.6 Text
- `TextFolder(root, encoding="utf-8", recursive=True)`: `<class>/*.txt` (one sample per file) or `lines=True` (one sample per line).
- `TextCSV(path, text, label=None, sep=",")`: uses stdlib csv (pandas optional). Labels mapped to ints with `.classes`.
- `SimpleTokenizer.fit(ds_or_texts, max_vocab=30000, min_freq=2, lower=True, level="word"|"char")`: specials `<pad>=0, <unk>=1, <bos>=2, <eos>=3`; `encode(str) -> list[int]`, `decode`, `save/load` json, `__len__`.
- Any object with `__call__(texts, ...)` returning `input_ids` (HF tokenizers) is accepted.
- `text_loader(ds, tokenizer, max_len="p95", batch_size=32, shuffle=True, **dl_kwargs)`: collate pads to the batch max (≤ max_len), returns dict `{"input_ids", "attention_mask", "labels"}` for HF tokenizers or `(ids, labels)` tuple plus `lengths` in extra for SimpleTokenizer (choose via `return_dict`). `max_len="pXX"` computed from tokenized lengths of a sample.

---

## 6. nn

### 6.1 Losses
Each: `nn.Module` with `reduction="mean"|"sum"|"none"`, supports `ignore_index` where meaningful, works with AMP (compute in float32 internally). Shapes documented in docstring one-liners and `docs/losses.md`.

- `FocalLoss(gamma=2.0, alpha=None, reduction, ignore_index=-100, task="multiclass"|"binary"|"multilabel")`. alpha: float (binary) or tensor per class.
- `ClassBalancedLoss(samples_per_class, beta=0.999, base="focal"|"ce"|"bce", gamma=2.0)` (Cui et al. 2019).
- `LDAMLoss(samples_per_class, max_m=0.5, s=30, weight=None)` (Cao et al. 2019).
- `PolyLoss(epsilon=1.0)` Poly-1 (Leng et al. 2022), multiclass, label smoothing optional.
- `AsymmetricLoss(gamma_neg=4, gamma_pos=0, clip=0.05)` (Ridnik et al. 2021), multilabel logits.
- `DiceLoss(smooth=1.0, multiclass=True, ignore_index=None, from_logits=True)`, `TverskyLoss(alpha=0.5, beta=0.5)`, `FocalTverskyLoss(alpha, beta, gamma=0.75)`, `LovaszSoftmaxLoss`, `DiceCELoss(dice_weight=0.5)`. Input `(N,C,H,W)` logits, target `(N,H,W)` long; binary `(N,1,H,W)` + float target.
- `SymmetricCELoss(alpha=0.1, beta=1.0)`, `GeneralizedCELoss(q=0.7)`.
- `SupConLoss(temperature=0.07)` features `(N, views, D)` + labels; `InfoNCELoss(temperature=0.07)` pairs `(N,D),(N,D)`; `SigmoidContrastiveLoss(t_init=log(10), b_init=-10)` with learnable t, b.
- `ArcFace(in_features, num_classes, s=64.0, m=0.5)`, `CosFace(in_features, num_classes, s=64.0, m=0.35)`: modules that take `(embeddings, labels)` and return logits; use with `CrossEntropyLoss`.

### 6.2 Activations
`SwiGLU(dim_in, dim_hidden, dim_out=None, bias=False)`, `GeGLU`, `ReGLU` (full gated FFN blocks), plus pointwise `SquaredReLU`, `StarReLU(scale=0.8944, bias=-0.4472, learnable=True)`, `Snake(channels, alpha=1.0, learnable=True)`.

Learnable: `SplineActivation(channels=None, grid_size=8, degree=3, x_range=(-3, 3), init="silu")` (base fn + zero-init B-spline, exact base at init), `RationalActivation(init="leaky_relu", degrees=(5, 4), channels=None)` (safe PAU, fitted inits).

### 6.4 Layers
`torchmine/nn/layers/`, re-exported from `tm.nn`. Pure PyTorch, CPU, autocast-safe (FFT in float32), complex weights stored as real `(..., 2)`. Vision `(N,C,H,W)`, tokens `(N,L,D)`, graphs `(num_nodes,F)` + `(2,E)` edge_index. Odd kernels, "same" padding. Constructors and forwards validate and raise `ValueError` naming the layer and shapes. Families: KAN (`KANLinear`, `KAN`, `ChebyKANLinear`, `LegendreKANLinear`, `WavKANLinear`); efficient convs; difference/reparam convs (`to_conv2d()`, `reparameterize()` exact in eval); dynamic convs incl. `DeformConv2d` matching `torchvision.ops.deform_conv2d` and `DynamicSnakeConv2d`/`DynamicSnakeBlock` (DSCNet); attention gates; attention/token mixers incl. `MultiHeadLatentAttention` with latent cache and `MixtureOfExperts` with `aux_loss`; Fourier (FNO, AFNO, GFNet, FFC); graph (GCN, GAT, EdgeConv); ConvLSTM/ConvGRU. Full list: `docs/layers.md`.

### 6.3 Tests for nn
Each loss: matches reference formula on small tensors; gradients finite; reduction modes; `torch.compile` smoke; AMP fp16 autocast smoke on CUDA if available (skip otherwise). Focal with gamma=0 equals CE. Poly with epsilon=0 equals CE. Tversky with α=β=0.5 equals Dice.
Each layer: shape, finite output and grads for every parameter, no in-place input mutation, state_dict/deepcopy round trip, eval determinism and batch independence, float64, CPU bf16 autocast, bad-argument `ValueError`. Equivalences: RepVGG fused == eval, CDC θ=0 == conv, PDC `to_conv2d` exact, DeformConv == torchvision, NA full window == global attention, GCN == dense formula, MLA cache == full causal pass, SplineActivation init == base. Integration: a model mixing layers trains with `Trainer`, passes `smoke_test`/`grad_check`/`overfit_one_batch`/`summary`, and reloads from checkpoint.

---

## 7. Visualization and reports

- `viz/plots.py`: functions return `matplotlib.figure.Figure` and accept `save=path`: `plot_history`, `plot_lr`, `plot_confusion`, `plot_class_counts`, `plot_pr`, `plot_roc`, `plot_reliability`, `plot_grad_flow` (mean/max grad per layer bar chart), `plot_weight_change`, `plot_spectral`, `image_grid(images, labels, preds=None, classes=None)` with wrong preds titled in red. Consistent minimal style, colorblind-safe palette, dark/light neutral.
- TensorBoard: scalars every log step; histograms of weights+grads every `hist_every` epochs (default 1, skip for > 100M params unless forced); sample prediction grid every epoch for image classification; hparams at end with best metrics; PR curves at test.
- `report(run_dir) -> path`: builds `report.html` self-contained (images base64 inline, no external assets). Sections: summary (best metrics, epochs, time), config, environment, curves, LR schedule, data stats, checks (doctor results if run), inspection, confusion matrix, worst samples, warnings raised during training. Called automatically at end of `fit` and on interrupt.
- `compare(runs_root_or_list, metrics=None)`: prints table (run, best val metric, epochs, time, key hparams that differ) and saves overlay plot.

---

## 8. Utilities
- `seed_everything(seed, deterministic=False)`: python, numpy, torch, cuda; `deterministic=True` sets cudnn flags and `torch.use_deterministic_algorithms(True, warn_only=True)`; also returns a `worker_init_fn` and `generator` helper via `seed_worker`.
- `get_device(prefer=None)`.
- `count_params(model, trainable_only=False)`, `freeze(module)`, `unfreeze(module)`, `trainable_summary(model)`.
- `gpu_status()`: dict per GPU (name, util %, mem used/total, temp) via pynvml; fallback to `torch.cuda.mem_get_info`.
- `notify(message, target)`: `"desktop"` (notify-send / osascript / win10 toast via powershell; silent fail), `"discord:<url>"`, `"telegram:<token>:<chat_id>"`, `"slack:<webhook>"`. Uses urllib only. Never raise; log warning on failure.
- `run_dir`: `runs/{YYYY-MM-DD_HHMM}_{run_name or model class name}`; writes `config.json` (trainer args, optimizer class + param_group hyperparams without params, loss repr, model class, param count) and `env.json` (python, torch, cuda, cudnn, GPU names, OS, git commit + dirty flag if inside a repo, pip freeze subset of torch-related packages).

---

## 9. Public API (`torchmine/__init__.py`)

```
Trainer, Tracker, History, Callback, EarlyStopping, ModelCheckpoint
schedulers, plot_lr
summary, doctor, smoke_test, overfit_one_batch, grad_check, check_init,
check_leakage, loader_speed, find_batch_size, check_shapes, profile, compare_models
inspect, weight_stats, dead_neurons, spectral, overfit_report, calibration,
gradcam, embeddings, evaluate
data            (module)
nn              (module)
suggest_loss
report, compare
seed_everything, get_device, to_device, count_params, freeze, unfreeze,
gpu_status, notify, set_verbosity
__version__
```
Lazy-import heavy submodules (`inspect`, `viz`, `data`) via module `__getattr__` so `import torchmine` stays fast (< 300 ms beyond torch).
