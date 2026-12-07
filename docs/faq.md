# FAQ

**Do I have to use the Trainer?**
No. Every check, inspection, loss, data helper and plot works on its own. For plain loops, `tm.Tracker` gives you the dashboard and history. See `examples/plain_loop_with_tracker.py`.

**Does torchmine change my model?**
The Trainer moves it to `device` once (and to channels_last if you ask), and training updates its weights. Nothing else happens to it. Checks and inspection save and restore weights, buffers, modes, grads and optimizer state. `overfit_one_batch` trains a deep copy.

**My batches are not `(x, y)`.**
Dicts work: the target key is one of `label`, `labels`, `target`, `targets` or `y`, and the rest are passed as kwargs. For anything else, pass `batch_fn=lambda batch, device: (inputs, targets)`. For a fully custom step, pass `step_fn=lambda model, batch, loss_fn: loss`.

**My model returns a dict / HF output.**
`.logits` (or `["logits"]`) is used for metrics. If it also has `.loss`, pass `loss_fn=None`.

**`report.html` has no plots.**
Install `torchmine[plots]` (matplotlib). The tables are still there.

**`resume=True` started from scratch.**
It looks for `runs/<run_name>/checkpoints/last.pt`. Pass the full folder name as `run_name` (it's printed when you interrupt), or leave `run_name` unset to take the most recent run with a `last.pt`.

**The loss is NaN.**
Run `tm.smoke_test` on the batch: it names the first layer whose output is NaN. During training, `nan_guard="rollback"` reloads the last epoch snapshot, halves the LR and continues (up to 3 times). Common causes: LR too high, fp16 overflow (try `amp_dtype="bf16"`), `log(0)`, division by zero, or NaN in the data.

**`find_batch_size` returned 64 on my laptop.**
Without CUDA it can't measure memory and returns a heuristic based on model size. On a GPU it actually measures.

**`check_leakage` reports near-duplicates in my synthetic data.**
Near-duplicates are confirmed by thumbnail distance, but very similar images (e.g. renderings of one template) can still match. Inspect the example pairs in `result.data["pairs"]`. Exact duplicates are what fails the check.

**Why is the spectral alpha "under-trained" for my small model?**
The alpha bands are heuristics calibrated on large pretrained networks. Compare layers with each other and across epochs rather than against the band.

**Why is the inspection package named `inspection` and not `inspect`?**
So that `tm.inspect(...)` stays a function. If the subpackage were called `inspect`, importing it would replace the function on the `torchmine` module. The public API is unchanged.

**How fast is `import torchmine`?**
Everything heavy (data, viz, inspection, matplotlib, torchvision, rich) loads lazily on first use. `tests/test_m9_api.py` checks that import takes < 300 ms beyond torch.

**Which torch versions are supported?**
`torch>=2.1`. AMP uses `torch.amp.autocast(device_type=...)`, and `torch.amp.GradScaler` falls back to `torch.cuda.amp.GradScaler` on older builds.
