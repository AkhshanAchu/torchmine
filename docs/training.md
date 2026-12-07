# Training

`import torchmine as tm`. Everything here works with your own `nn.Module`, any `torch.optim` optimizer and any loss callable `(outputs, targets) -> Tensor`.

- [Trainer](#trainer)
- [fit / evaluate / test / predict](#methods)
- [Tracker (plain loops)](#tracker)
- [Callbacks](#callbacks)
- [Schedulers and plot_lr](#schedulers)
- [AMP, EMA, SWA, NaN guard, LR finder](#extras)
- [Checkpoints and resume](#checkpoints)
- [Metrics](#metrics)
- [Loggers and dashboard](#loggers-and-dashboard)

---

## Trainer

```python
tm.Trainer(model, optimizer, loss_fn=None, *, device="auto", amp=False, amp_dtype="auto",
           grad_accum=1, grad_clip=None, scheduler=None, scheduler_step="auto",
           ema=False, swa=None, compile=False, channels_last=False,
           metrics=None, task="auto", run_dir="runs/", run_name=None,
           logger=("csv",), callbacks=(), batch_fn=None, step_fn=None,
           nan_guard="warn", notify=None, dashboard="auto", seed=None,
           monitor=None, mode="auto", log_every=None, save_every=None, hist_every=1,
           keep_init=False, log_ema_and_raw=False, raise_on_interrupt=False,
           report=True, verbose=True)
```

Runs the training loop around *your* objects. It moves the model to `device` once and never wraps or replaces it: `trainer.model is model` (with `compile=True` the compiled module is `trainer.model` and your original is `trainer.raw_model`). The run folder is created lazily, at the first `fit`, `test` or `lr_find`.

| Parameter | Meaning |
|---|---|
| `device` | `"auto"` picks cuda > mps > cpu. |
| `amp` / `amp_dtype` | Mixed precision. CUDA: bf16 if supported, else fp16 with `GradScaler`. CPU: bf16. MPS: fp16 if supported, else disabled with a warning. `amp_dtype` can be `"bf16"`, `"fp16"` or a `torch.dtype`. |
| `grad_accum` | Accumulate N batches per optimizer step (loss divided by N). Also steps on the last batch of the epoch. |
| `grad_clip` | Max total grad norm (`clip_grad_norm_` after unscaling). The pre-clip norm is always logged. |
| `scheduler` / `scheduler_step` | Any torch scheduler. `"auto"`: OneCycleLR, CyclicLR and `tm.schedulers.*` step per batch, `ReduceLROnPlateau` steps per epoch with `val_loss`, everything else per epoch. |
| `ema` | `True` (decay 0.999) or a float decay. Validation and `predict` then use EMA weights. |
| `swa` | `dict(start_epoch=..., lr=..., anneal_epochs=1)`. The averaged model is `trainer.swa.module`. BatchNorm stats are recomputed at the end, and the model is evaluated and saved to `checkpoints/swa.pt`. |
| `metrics` | Names (`"acc"`, `"top5"`, `"f1"`, `"f1_micro"`, `"precision"`, `"recall"`, `"mse"`, `"mae"`, `"rmse"`, `"r2"`, `"iou"`, `"dice"`, `"auroc"`) or callables `(preds, targets) -> float`. Default: chosen from `task`. |
| `task` | `"auto"` infers it from the first batch: multiclass, binary, multilabel, regression or segmentation. |
| `run_dir` / `run_name` | Root folder and run name. `run_dir=None` writes nothing. |
| `logger` | `"csv"`, `"tensorboard"`, `"wandb"`, or `Logger` instances. |
| `batch_fn` | `fn(batch, device) -> (inputs, targets[, *extra])` for unusual batch formats. |
| `step_fn` | `fn(model, batch, loss_fn) -> loss` (or `(loss, outputs)`) for custom steps. AMP, accumulation, clipping and logging are still handled for you. |
| `nan_guard` | `"warn"`, `"stop"`, `"rollback"` or `"off"`. See [NaN guard](#nan-guard). |
| `notify` | `"desktop"`, `"discord:<url>"`, `"telegram:<token>:<chat>"` or `"slack:<url>"`, sent at the end of fit. |
| `dashboard` | `"auto"` (rich on a TTY, else tqdm), `"rich"`, `"tqdm"`, `"plain"` or `"off"`. |
| `monitor` / `mode` | Metric for `best.pt`. Default `val_loss` (or `train_loss` without validation); mode is inferred. |
| `log_every` | Optimizer steps between detailed logs (update ratios, grad norm). Default `max(10, steps_per_epoch/20)`. |
| `keep_init` | Keep `init_state` even for models with more than 500M parameters. |

**Batches** can be `(x, y)`, `(x, y, *extra)` or a dict. In a dict, the target is the first of `label`, `labels`, `target`, `targets` or `y`, and the remaining keys are passed as `model(**inputs)`. A tuple of inputs is passed as `model(*inputs)`. Models that return HF-style outputs with `.logits` or `["logits"]` work too, and if they return `.loss` you can pass `loss_fn=None`.

```python
trainer = tm.Trainer(model, torch.optim.AdamW(model.parameters(), 3e-4), nn.CrossEntropyLoss(),
                     amp=True, ema=0.999, grad_clip=1.0, metrics=["acc", "f1"])
history = trainer.fit(train_dl, val_dl, epochs=20, early_stopping=dict(patience=5))
```

**Common warnings**

- *"AMP on MPS needs a newer torch; running in float32."* Your torch build lacks MPS autocast. Training still works.
- *"Non-finite loss at step N; step skipped."* See [NaN guard](#nan-guard).
- *"tensorboard not installed; skipping TB logging."* Run `pip install torchmine[tb]`.

## Methods

### `fit(train_dl, val_dl=None, epochs=1, *, val_every=1, val_every_steps=None, early_stopping=None, resume=False, max_steps=None) -> History`

Trains for `epochs`. After each epoch it appends a row (`epoch`, `train_*`, `val_*`, `lr`, `time`) to `trainer.history`, saves `last.pt` (and `best.pt` when `monitor` improves) and writes `history.csv`. At the end it writes `report.html`.

| Parameter | Meaning |
|---|---|
| `val_every` | Validate every N epochs (always on the last). |
| `val_every_steps` | Extra mid-epoch validation every N optimizer steps (logged to the loggers only). |
| `early_stopping` | A dict of `EarlyStopping` kwargs, or an `EarlyStopping` instance. |
| `resume` | Continue from `run_dir/<run_name>/checkpoints/last.pt`, restoring RNG states too. |
| `max_steps` | Stop after this many optimizer steps. |

**Ctrl+C** saves `last.pt`, prints the resume command and returns the history. Pass `raise_on_interrupt=True` to the Trainer to re-raise instead.

### `fit_dataset(train_ds, val_ds=None, batch_size="auto", num_workers="auto", **fit_kwargs)`

Builds the DataLoaders for you. `batch_size="auto"` calls `find_batch_size`. `num_workers="auto"` uses `min(8, cpu_count)`. `pin_memory` is turned on for CUDA.

### `evaluate(dl, model=None) -> dict`

Returns the mean loss (weighted by batch size) and the metrics. Uses EMA weights if EMA is enabled.

### `test(dl) -> dict`

Runs `evaluate` with keys prefixed `test_`, writes `test_results.json`, and for classification also writes `plots/confusion.png`.

### `predict(dl_or_tensor, return_targets=False, batch_size=256) -> Tensor`

Returns model outputs (logits) concatenated on the CPU. Plain tensors are split into batches of `batch_size`.

### `lr_find(train_dl, start_lr=1e-7, end_lr=10, steps=100, smooth=0.98) -> LRFindResult`

Raises the LR exponentially and records the smoothed loss. It stops when the loss diverges (more than 4× the best) and restores the model and optimizer afterwards. `result.suggestion` is the LR at the steepest descent of the smoothed loss. Treat it as a heuristic and try ±3×. The plot is saved to `plots/lr_find.png`.

### `save(path)` / `load(path, restore_rng=False)`

Full checkpoint: model, optimizer, scheduler, scaler, EMA, SWA, epoch, step, best metric, history, config and RNG states.

### Attributes

`model`, `raw_model`, `optimizer`, `scheduler`, `history`, `run_dir`, `best_metric`, `monitor`, `epoch` (completed epochs), `global_step`, `init_state`, `update_ratios`, `grad_norms`, `warnings`, `ema`, `swa`, `task`.

### `History`

A `list` of per-epoch dicts, plus `.to_csv(path=None)`, `.from_csv(path)`, `.best(monitor="val_loss", mode="auto")`, `.column(key)` and `.plot(save=None)`.

## Tracker

```python
tm.Tracker(epochs, steps_per_epoch=None, run_dir=None, logger=("csv",), dashboard="auto")
```

Gives a plain training loop the same dashboard, history and logging. Tensors passed to `log` are converted with `.item()`, and each epoch keeps a running mean of every logged value. `end_epoch(**scalars)` writes the history row (epoch means plus whatever you pass) and `history.csv`.

```python
tracker = tm.Tracker(epochs=20, steps_per_epoch=len(train_dl), run_dir="runs/mine")
for epoch in tracker.epochs():
    for x, y in tracker.steps(train_dl):
        loss = loss_fn(model(x), y)
        loss.backward(); opt.step(); opt.zero_grad()
        tracker.log(loss=loss, lr=opt.param_groups[0]["lr"])
    tracker.end_epoch(val_loss=evaluate(model, val_dl))
```

Logged keys keep their names (`loss` stays `loss`). `overfit_report` accepts both `loss` and `train_loss`.

## Callbacks

Callbacks are duck-typed: any object with some of `on_fit_start`, `on_fit_end`, `on_epoch_start`, `on_epoch_end`, `on_batch_start`, `on_batch_end`, `on_before_zero_grad`, `on_validation_end` or `on_exception` works. Each hook gets `(trainer, **kwargs)`. `on_epoch_end` receives `logs=row` (the history row; you may add keys to it). `on_batch_end` receives `batch_idx`, `loss`, `outputs` and `is_last_step`. Set `trainer.should_stop = True` to stop training.

| Built-in | Purpose |
|---|---|
| `EarlyStopping(monitor="val_loss", patience=5, mode="auto", min_delta=0)` | Stops after `patience` epochs without improvement. |
| `ModelCheckpoint(dirpath=None, monitor="val_loss", save_best_only=True, filename="{monitor}_best.pt")` | Extra weight-only checkpoints. |
| `LRMonitor()` | Adds `lr_group{i}` to each history row. |
| `GradHistogram(every=1)` | Weight and gradient histograms to the loggers. Added automatically with TensorBoard when the model has ≤ 100M params. |
| `SamplePredictions(n=16)` | Logs an image grid of predictions each epoch, with wrong predictions marked ✗ in red. |
| `Notify(target)` | Sends a notification at the end of fit or on a crash. |

## Schedulers

`tm.schedulers.warmup_cosine(opt, warmup_steps, total_steps, min_lr_ratio=0.0)`, `warmup_linear(opt, warmup_steps, total_steps)` and `one_cycle(opt, max_lr, total_steps, **kw)` return real `LRScheduler` objects (`LambdaLR` / `OneCycleLR`) and are stepped per batch.

### `tm.plot_lr(scheduler_or_factory, steps, save=None, lr=1e-3) -> Figure`

Plots the schedule **before** you train. It works on an isolated copy and never steps your optimizer or scheduler. You can also pass a factory `lambda opt: StepLR(opt, 10)`, which is run on a dummy SGD at `lr`. `ReduceLROnPlateau` can't be simulated because it depends on validation metrics. To get the raw numbers, use `tm.schedulers.simulate_lr(...)`.

```python
sched = tm.schedulers.warmup_cosine(opt, 500, 10_000)
tm.plot_lr(sched, 10_000, save="lr.png")
```

## Extras

### NaN guard

`nan_guard` controls what happens on a non-finite loss or grad norm:

- `"warn"` (default): skip the step, zero the grads and count the event. More than 10 in a row escalates to `"stop"`.
- `"stop"`: save `last.pt` and raise `tm.NonFiniteLossError`, which carries `.step`, `.lr` (the last good LR) and `.suggestion`.
- `"rollback"`: reload the in-memory snapshot taken at the end of the previous epoch, halve every LR (including scheduler base LRs) and continue. After 3 rollbacks it stops.
- `"off"`: no checks.

With fp16 AMP, inf gradients are normal overflow and are handled by `GradScaler`, not the guard.

### EMA

`ema=0.999` keeps `trainer.ema.module`, a copy of the model whose weights are averaged after every optimizer step, with warmup `min(decay, (1+n)/(10+n))`. Buffers are copied, not averaged. Set `log_ema_and_raw=True` to also log `val_raw_*`.

## Checkpoints

`run_dir/checkpoints/last.pt` is written every epoch, `best.pt` whenever `monitor` improves, `epoch_N.pt` every `save_every` epochs, and `swa.pt` at the end with SWA. To resume:

```python
trainer = tm.Trainer(model, opt, loss_fn, run_name="2026-12-07_1704_ResNet")
trainer.fit(train_dl, val_dl, epochs=30, resume=True)
```

Without `run_name`, `resume=True` picks the most recently modified run that has a `last.pt`. RNG states (python, numpy, torch, cuda) are restored, so a run that is interrupted and resumed takes the same next steps as one that never stopped (on CPU, deterministic ops).

For your own loops, `torchmine.train.checkpoint.save_checkpoint` and `load_checkpoint` are available as standalone functions.

## Metrics

Metrics in `torchmine.train.metrics` are pure torch and accumulate across batches: `update(preds, targets)`, `compute()`, `reset()`. Classification metrics take logits, either `(N, C)` or `(N, C, H, W)` for segmentation, and ignore targets equal to `-100`. `f1`, `precision` and `recall` are macro-averaged; for two classes they report the positive class. `auroc` uses the rank (Mann–Whitney) method: binary, or one-vs-rest averaged. Callables are averaged per batch, weighted by batch size.

## Loggers and dashboard

- **csv**: `steps.csv` in long format (`step,key,value`), plus `history.csv`.
- **tensorboard**: scalars every log step, weight and grad histograms every `hist_every` epochs, hparams with the best metrics at the end.
- **wandb**: used only if installed and requested.

The dashboard shows the epoch and step bar with ETA, it/s, samples/s, running loss, LR, grad norm, a loss sparkline and an epoch table. Changes from the previous epoch are marked ↑/↓, and the best value is marked `*` in plain/tqdm mode or green in rich mode. Warnings are deduplicated. It falls back from rich to tqdm when output isn't a TTY or rich isn't installed, and to plain prints without tqdm. `tm.set_verbosity("quiet")` silences everything.
