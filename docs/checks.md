# Checks (before training)

Each check returns a `CheckResult(name, status, message, fix, data)` with `status` set to `"ok"`, `"warn"` or `"fail"`, and prints one line:

```
✅ grad_check — 6 params have healthy grads (max/min norm ratio 26.1)
⚠️ loader_speed — data loading is 64% of each step (...) → Try num_workers=8, pin_memory=True
❌ smoke_test — CrossEntropyLoss needs integer class indices (torch.long) ... → convert targets with `y.long()`
```

No check changes your model. Weights, buffers, train/eval flags, `.grad`s and optimizer state are all saved and restored. Pass `verbose=False` to silence the printed line. `batch` means one batch from your loader, such as `next(iter(train_dl))`. `device="auto"` uses the device your model is already on.

---

## doctor

```python
tm.doctor(model, train_dl, loss_fn, val_dl=None, test_dl=None, optimizer=None, quick=False,
          batch_fn=None, run_dir=None, verbose=True) -> DoctorReport
```

Runs, in order: summary, `smoke_test`, `grad_check`, `check_init`, `overfit_one_batch` (skipped when `quick=True`), `loader_speed`, `check_leakage` (when there are two or more loaders) and class balance (via `describe`). It ends with a table and an overall verdict. If the smoke test fails, the model checks that would crash the same way are skipped.

| Parameter | Meaning |
|---|---|
| `quick` | Skip overfit-one-batch, time 5 loader batches and hash at most 2k samples. |
| `run_dir` | Write `doctor.json` so that `tm.report(run_dir)` includes the results. |

**Returns** a `DoctorReport` with `.results`, `.ok` (no fails), `.verdict` and `.to_dict()`. You can index it by check name, e.g. `report["grad_check"]`.

```python
rep = tm.doctor(model, train_dl, nn.CrossEntropyLoss(), val_dl=val_dl)
assert rep.ok
```

## smoke_test

```python
tm.smoke_test(model, batch, loss_fn, optimizer=None, device="auto", batch_fn=None) -> CheckResult
```

Runs one forward and backward pass (plus `optimizer.step()` if an optimizer is given) and translates common failures into fixes. `data` holds the input, target and output shapes, the loss and, on failure, the traceback.

| Error it recognizes | What you see |
|---|---|
| CE target out of range | "targets go up to 9 but the model outputs 5 classes" → set the last layer (`fc`) to output 10 units |
| Float targets for CE / long targets for BCE | "needs integer class indices" → `y.long()` / "needs float targets" → `y.float()` |
| `(N,1)` targets for CE | → `targets.squeeze(1).long()` |
| `mat1 and mat2 shapes cannot be multiplied` | names the Linear layer and the feature count it actually received → `in_features=...` |
| Conv channel mismatch | expected vs got channels, plus layout advice |
| Device mismatch | lists the devices of params, inputs and targets |
| Output/target shape mismatch | prints both shapes |
| Non-finite loss | names the **first layer** whose output became NaN/Inf (from forward hooks), or says the inputs already contain NaN |
| No gradients | "the loss is disconnected from the model" |

**Common warnings**: *"N params got no grad"* means some layers aren't connected to the loss. Run `grad_check` to see which.

## overfit_one_batch

```python
tm.overfit_one_batch(model, batch, loss_fn, steps=100, lr=1e-3, device="auto", batch_fn=None)
```

Trains a **deep copy** of the model with Adam on a single batch. A healthy setup drives the loss below 10% of its starting value (or below 0.05). `data["curve"]` holds the loss per step. **Status**: ok, warn (fell by more than half, but not enough) or fail.

**If it fails:** look for labels that don't match their inputs (e.g. shuffled separately), a softmax/sigmoid before `CrossEntropyLoss`/`BCEWithLogitsLoss`, frozen layers, or an LR that's too low or too high.

## grad_check

```python
tm.grad_check(model, batch, loss_fn, device="auto", batch_fn=None) -> CheckResult
```

Inspects every parameter's gradient:

- `requires_grad=True` but `grad is None` → **fail** (lists the names). Usually caused by `.detach()`, `torch.no_grad()`, a layer defined but never used in `forward`, or outputs that don't feed into the loss.
- non-finite → **fail**.
- norm > 1e3 → **warn** (exploding). Use `grad_clip`, a lower LR, or normalization.
- norm < 1e-7 → **warn** (vanishing). Use residual connections, normalization or better init.

`data["table"]` lists the norm per parameter. `data["max_min_ratio"]` is the spread across layers; a very large ratio means some layers learn much faster than others.

## check_init

```python
tm.check_init(model, batch, device="auto", batch_fn=None, low=1e-3, high=1e3)
```

Hooks every leaf module (dropout and identity layers are skipped) and records the std of its output on one batch. It warns if any std drops below `low` or rises above `high`, or if the std changes by more than 100× from the first layer to the last. `data["layers"]` holds the per-layer mean and std.

**Typical fixes:** Kaiming init for ReLU nets, Xavier for tanh, normalization layers, or standardized inputs.

## check_leakage

```python
tm.check_leakage(*datasets, method="hash", max_samples=20000, names=None)
```

Hashes each sample and counts overlaps between every pair of datasets.

- **Exact** duplicates: md5 of the image file bytes (ImageFolder), of the normalized text, or of the tensor bytes. Any exact overlap is a **fail**.
- **Near** duplicates (images only): candidates are bucketed by a coarse 4×4 average hash, then confirmed by a 16×16 grayscale thumbnail distance (< 0.04). These are a **warn**. Flat, single-color images are skipped.

`data["pairs"]["train-val"]` has `exact`, `near` and example index pairs. Subsets (e.g. from `tm.data.split`) are resolved to the underlying files.

**Caveat:** for datasets that apply *random* transforms in `__getitem__`, hashing happens after the transform, so exact matches can't be found. ImageFolder avoids this by hashing the files directly.

## loader_speed

```python
tm.loader_speed(dl, model=None, batches=20, loss_fn=None, batch_fn=None)
```

Times `next(loader)` (data) against forward + backward (compute) over `batches` batches. The first batch is skipped because it includes worker start-up. It warns when data loading takes more than 30% of the step. The fix suggests `num_workers=min(8, cpus)`, `pin_memory=True` (CUDA) and `persistent_workers=True`, and for image datasets decoding at a lower resolution or caching. Without a model it just reports ms/batch and samples/s.

## find_batch_size

```python
tm.find_batch_size(model, dataset_or_input_shape, loss_fn=None, start=2, max_bs=4096,
                   margin=0.1, amp=False, device="auto") -> int
```

On CUDA: doubles the batch until it runs out of memory, then binary-searches the edge. Each try runs a full forward + backward + temporary Adam step, so the measurement reflects real training memory. It returns `floor(found × (1 − margin))`, rounded down to a multiple of 8 when ≥ 8, capped at the dataset length. On CPU/MPS it warns and returns a heuristic (64 / 32 / 8 by parameter count).

## summary

```python
tm.summary(model, input_shape=None, input_data=None, batch_size=2, dtype=None, device="auto",
           depth=3, col=("output_shape", "params", "trainable", "device", "dtype")) -> SummaryResult
```

Shows every module down to `depth` with its output shape (tuple and dict outputs are shown per element), params, trainable params, device and dtype. Totals: params (total / trainable / frozen), param MB, buffer MB and estimated forward activation MB (sum of leaf output bytes). For text models pass `dtype=torch.long`: ids are drawn from `[0, vocab)`, using the first `nn.Embedding`. `input_shape` excludes the batch dim and can be a tuple of shapes or a dict of shapes. The model's train/eval mode is restored afterwards.

```python
tm.summary(model, input_shape=(3, 224, 224))
tm.summary(text_model, (128,), dtype=torch.long)
tm.summary(model, input_data={"input_ids": ids, "attention_mask": mask})
```

`SummaryResult.layers` is a list of dicts. `.to_dict()` gives the totals.
