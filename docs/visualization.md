# Visualization and reports

TensorBoard is the main live backend. PNGs go to `run_dir/plots/`, and `report.html` collects everything in one file. Plot functions use `matplotlib.figure.Figure` directly (no pyplot global state), return the Figure, and accept `save=path`. They need `pip install torchmine[plots]`.

## Style

All figures share one minimal style: a white surface, hairline grid, no top/right spines and 2 px lines. Series colors come from a fixed, colorblind-checked categorical order (blue, orange, aqua, yellow, magenta, green, violet, red) and are always assigned in that order. Heatmaps such as the confusion matrix use a single-hue blue ramp. Wrong predictions in image grids are marked with **✗ and red**, so the information doesn't rely on color alone. Charts with more than one series get a legend.

## Plot functions (`torchmine.viz.plots`)

| Function | Input |
|---|---|
| `plot_history(history, keys=None)` | Loss curves (left) and up to 4 metrics (right). Train solid, val dashed. |
| `plot_lr(scheduler_or_factory, steps)` | Also available as `tm.plot_lr`; see training.md. |
| `plot_lr_curve(lrs)` | A list of per-step LR lists, one per param group. |
| `plot_lr_find(result)` | Smoothed loss vs LR (log x), with the suggestion marked. |
| `plot_confusion(cm, classes=None, normalize=True)` | Row-normalized heatmap. Cell values are printed for ≤ 15 classes and tick labels for ≤ 30. |
| `plot_class_counts(counts)` | Horizontal bars with counts. |
| `plot_pr(curves)` / `plot_roc(curves)` | `{name: (x, y, score)}`, as produced by `tm.evaluate(...).pr` / `.roc`. |
| `plot_reliability(bins, ece)` | Calibration bars and the ideal diagonal. |
| `plot_grad_flow({name: (mean_abs, max_abs)})` | Gradient magnitude per layer (log y). |
| `plot_weight_change(rows)` | `rel_change` per tensor from `weight_stats`, with a 1e-3 guide line. |
| `plot_spectral(rows)` | Alpha per layer, with the 2–6 band shaded. |
| `image_grid(images, labels=None, preds=None, classes=None)` | CHW tensors, auto-scaled to [0, 1]. |
| `plot_compare(runs, metric)` | One metric overlaid across runs. |

## TensorBoard

With `logger=["csv", "tensorboard"]` the Trainer logs:

- step scalars (`step/grad_norm`, `step/lr`, `step/update_ratio_median`, `step/gpu_mem_gb`)
- epoch scalars (`epoch/train_loss`, `epoch/val_acc`, ...)
- weight and gradient histograms every `hist_every` epochs (skipped above 100M params)
- hparams together with the best metrics at the end

Add `callbacks=[tm.train.callbacks.SamplePredictions(16)]` for a prediction grid each epoch. `tm.embeddings(..., log_dir=run_dir / "tensorboard")` feeds the Projector.

## report

```python
tm.report(run_dir, out=None) -> Path
```

Builds `report.html` from whatever is in the run folder. All images are base64-inlined and there are no external scripts, styles or fonts, so the file works offline and can be emailed. It is called automatically at the end of `fit` and on Ctrl+C. Rebuild it after adding more results:

```python
tm.doctor(model, train_dl, loss_fn, run_dir=trainer.run_dir)                 # → doctor.json
tm.data.describe(train_ds, save=trainer.run_dir)                             # → data_stats.json
tm.inspect(model, val_dl, init_state=trainer.init_state, run_dir=trainer.run_dir)
tm.report(trainer.run_dir)
```

Sections (shown only when their data exists): Summary tiles, Curves (with the history table), Optimization (grad norm, update ratios), Data, Checks, Inspection (notes, evaluation, per-class metrics, worst samples, weights/spectral/dead neuron tables), Plots (every PNG in `plots/`), Test results, Warnings, Config, Environment.

## compare

```python
rows = tm.compare("runs/", metrics=None, save=None)
```

Finds every folder containing `history.csv` and prints a table with one row per run: best value of each metric, epochs, minutes, and only the hyperparameters that **differ** between runs (model, optimizer, lr, weight decay, batch size, AMP, scheduler, ...). Rows are sorted by the first metric. It also saves `compare_<metric>.png` overlays (up to 4 metrics) into the root folder or `save`. `metrics` defaults to every `val_*` column.
