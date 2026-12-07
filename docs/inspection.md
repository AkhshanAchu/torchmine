# Inspection (after training)

How well did the model learn? Every function returns plain data: a `Section` (`.data`, `.rows`, `.notes`, `.figures`), or a dedicated result type for `evaluate` and `embeddings`. The numbers are diagnostics, not verdicts. The ranges below are rules of thumb.

---

## inspect

```python
tm.inspect(model, dl=None, init_state=None, history=None, num_classes=None, max_batches=20,
           run_dir=None, update_ratios=None, classes=None, device="auto", batch_fn=None)
```

Runs whatever the inputs allow: weight stats, spectral, overfit report (needs `history`), update ratios (needs `update_ratios`), and dead neurons, evaluation and calibration (need `dl`). With `run_dir` it also writes `inspect.json` and the plots (`weight_change`, `spectral`, `confusion`, `pr`, `roc`, `reliability`).

```python
report = tm.inspect(model, val_dl, init_state=trainer.init_state, history=trainer.history,
                    update_ratios=trainer, run_dir=trainer.run_dir)
report["evaluation"].worst(10)
report.notes            # every warning/verdict in one list
```

## weight_stats

`tm.weight_stats(model, init_state=None)` reports, for each parameter tensor: shape, mean, std, L2 norm, `frac_zero` (|w| < 1e-6), whether it is frozen, and `rel_change = ‖w − w0‖ / ‖w0‖`.

**How to read it**

- `rel_change` < 1e-3 on a trainable tensor means it **barely learned**. Check its LR (param groups), whether gradients reach it (`grad_check`), and whether it's used at all.
- Frozen tensors have `rel_change` exactly 0.
- A typical full fine-tune moves weights by 1e-2 to 1e-1. Training from scratch often moves them by more than 1.
- A high `frac_zero` without pruning can mean dead units or heavy weight decay.

`init_state` is `trainer.init_state`, or for plain loops `{k: v.clone() for k, v in model.named_parameters()}` taken before training.

## update_ratio

`tm.update_ratio(source)`. `source` can be a Trainer, a run folder (`update_ratios.json`) or a `{name: [ratios]}` dict. The ratio is `‖Δw‖ / ‖w‖` per optimizer step, logged every `log_every` steps.

**How to read it:** the healthy band is roughly **1e-4 to 1e-2**, with about 1e-3 typical (Karpathy's heuristic). Persistently above 1e-2 means the LR is too high for that layer (expect instability). Below 1e-4 means the layer is learning slowly. Adaptive optimizers (Adam) flatten differences between layers, so compare layers with each other, not only with the band.

## dead_neurons

`tm.dead_neurons(model, dl, max_batches=10, threshold=0.0)` hooks every activation **module** (ReLU, LeakyReLU, GELU, SiLU, ...). A unit counts as dead if its output is ≤ `threshold` for every sample seen. Units are channels for conv maps `(N, C, H, W)`, features for `(N, D)`, and the last dim for sequences `(N, T, D)`.

**How to read it:** a few percent dead is normal for ReLU nets. More than 10% in a layer usually means the LR is too high, there's a big negative bias, or a bad init. Try LeakyReLU/GELU or a lower LR. **Caveat:** `F.relu(...)` calls inside `forward` are invisible because only modules can be hooked.

## spectral

`tm.spectral(model, max_dim=4096)`: for each Linear/Conv weight, reshaped to 2-D, it reports:

- `spectral_norm`: the largest singular value.
- `stable_rank` = ‖W‖²_F / ‖W‖²₂: how many directions carry most of the energy.
- `effective_rank` = exp(entropy of normalized singular values).
- `alpha`: a power-law exponent fitted by MLE to the tail (above the median) of the eigenvalues of WᵀW.

Matrices whose smaller side exceeds `max_dim` use randomized SVD (`torch.svd_lowrank`).

**How to read alpha (heuristic, WeightWatcher-style):** about 2–6 usually means well trained. Above 6 means under-trained or still close to random. Below 2 can mean over-fit, or a layer that has collapsed onto a few directions. These bands come from studies of large pretrained models. On small models and early in training, compare layers with each other rather than reading single values.

## overfit_report

`tm.overfit_report(history, patience=3)` accepts a History, a list of dicts, or a run folder. It reports the gap per epoch (`val_loss − train_loss`), the epoch with the lowest `val_loss`, the epochs since then, and a verdict:

- best at the last epoch → *still improving; train longer*
- val loss rising for at least `patience` epochs while train loss falls → *overfitting since epoch N* (use `best.pt`, early stopping, more augmentation or regularization)
- no improvement but train loss not falling either → *plateau*

A negative gap (val < train) is normal when dropout or augmentation is only active during training.

## calibration

`tm.calibration(model, dl, n_bins=15)` reports:

- **ECE**: the bin-weighted mean |accuracy − confidence|.
- **MCE**: the largest gap in any single bin.
- A reliability diagram (`.figures["reliability"]`).

ECE ≤ 0.05 is well calibrated. Above that, the note says whether the model is over-confident (confidence > accuracy) or under-confident. Pass `logits=` and `targets=` to skip running the model.

### temperature_scale

`tm.temperature_scale(model, val_dl) -> float` fits a single temperature T by minimizing the NLL of `logits / T` with LBFGS. **It does not modify the model.** Divide logits by T at inference. T > 1 means the model was over-confident.

## gradcam / gradcam_overlay

```python
heat = tm.gradcam(model, images, target_layer=None, class_idx=None)   # (N, H, W) in [0, 1]
rgb = tm.gradcam_overlay(images, heat, alpha=0.5)                      # (N, 3, H, W) in [0, 1]
```

Grad-CAM (Selvaraju et al. 2017). By default it uses the last `Conv2d` and the predicted class. Model state and grads are restored afterwards. The overlay is a single-hue orange wash weighted by the heat. Save it with `torchvision.utils.save_image` or `tm.viz.plots.image_grid`.

## embeddings

`tm.embeddings(model, dl, layer=None, max_samples=2000, log_dir=None, classes=None)` collects the features **entering** `layer` (by default the last `nn.Linear`, i.e. the penultimate features). Returns `EmbeddingsResult(features, labels, log_dir)`. With `log_dir` it writes them to the TensorBoard projector with labels, plus 32×32 thumbnails for image inputs.

## evaluate

```python
res = tm.evaluate(model, dl, num_classes=None, task="auto", classes=None)
```

Returns an `EvalResult` with `.metrics`, `.confusion` (`cm[true, pred]`), `.per_class` (precision/recall/F1/support), `.pr` and `.roc` (one-vs-rest curves with AP/AUROC, up to 20 classes), `.losses` (per sample) and `.worst(k)`.

- **Classification**: acc, macro F1/precision/recall, mean AUROC.
- **Multilabel**: element accuracy and per-label curves.
- **Regression**: mse, rmse, mae, r2.
- **Segmentation**: pixel accuracy and mIoU.

`worst(k)` indices follow loader order, so use a non-shuffled loader to map them back to samples. Plots: `res.plot_confusion()`, `res.plot_pr()`, `res.plot_roc()`.
