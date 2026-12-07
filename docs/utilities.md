# Utilities

## seed_everything

`tm.seed_everything(seed, deterministic=False) -> SeedHelpers`

Seeds python, numpy and torch (all CUDA devices) and sets `PYTHONHASHSEED`. With `deterministic=True` it also sets cuDNN deterministic mode, disables benchmark, calls `torch.use_deterministic_algorithms(True, warn_only=True)` and sets `CUBLAS_WORKSPACE_CONFIG`. The return value has `.worker_init_fn` and `.generator` for reproducible DataLoaders:

```python
h = tm.seed_everything(42)
dl = DataLoader(ds, shuffle=True, worker_init_fn=h.worker_init_fn, generator=h.generator)
```

## get_device / to_device

`tm.get_device(prefer=None)` returns `"cuda"`, `"mps"` or `"cpu"`. `tm.to_device(obj, device, non_blocking=True)` moves tensors inside nested tuples, lists, dicts, namedtuples and dataclasses (and HF `BatchEncoding`) without changing the structure. `non_blocking` only applies to CUDA.

## Batch helpers (`torchmine.utils.batch`)

`unpack(batch, batch_fn=None)` returns `(inputs, targets, extra)` using the rules in training.md. `forward(model, inputs)` calls `model(**d)` for dicts, `model(*t)` for tuples and `model(x)` otherwise.

## Parameters

| Function | Purpose |
|---|---|
| `tm.count_params(model, trainable_only=False)` | Counts shared tensors once. |
| `tm.freeze(module)` / `tm.unfreeze(module)` | Sets `requires_grad` and returns the module. |
| `torchmine.utils.trainable_summary(model)` | Trainable and frozen counts per top-level child. |

After freezing, build the optimizer from `filter(lambda p: p.requires_grad, model.parameters())`, or keep the frozen params in it: they get no grads, so they don't change.

## gpu_status

`tm.gpu_status() -> list[dict]` returns name, util %, memory used/total in MB and temperature per GPU, using `pynvml` (`pip install torchmine[gpu]`). Without it, it falls back to `torch.cuda.mem_get_info`, and util and temperature are `None`. Without CUDA it returns an empty list.

## notify

`tm.notify(message, target="desktop", title="torchmine") -> bool`

| Target | Format |
|---|---|
| Desktop | `"desktop"`: notify-send on Linux, osascript on macOS, a toast via PowerShell on Windows |
| Discord | `"discord:<webhook url>"` |
| Slack | `"slack:<webhook url>"` |
| Telegram | `"telegram:<bot token>:<chat id>"` (the token's own colon is fine) |

Uses `urllib` only. It **never raises**: failures print a warning and return `False`. In the Trainer, use `Trainer(..., notify="desktop")`.

## Verbosity

`tm.set_verbosity("quiet" | "normal" | "debug")`. `"quiet"` silences every print, including the dashboard. `"debug"` adds detail tables and internal errors (e.g. why the auto-report failed).

## Run folders (`torchmine.utils.run_dir`)

`make_run_dir(root, run_name, model)` creates `root/{YYYY-MM-DD_HHMM}_{run_name or ModelClass}`. `env_info()` gives python, torch, CUDA and cuDNN versions, GPUs, OS, the git commit plus dirty flag, and versions of torch-related packages. `write_json` and `read_json` handle tensors and numpy values.

```
runs/2026-12-07_1704_ResNet/
  config.json        trainer args, optimizer class + hyperparams, loss repr, model class, params
  env.json           versions, GPU, git
  history.csv        per-epoch rows
  steps.csv          step scalars (long format)
  checkpoints/       best.pt, last.pt (epoch_N.pt, swa.pt)
  tensorboard/
  plots/
  update_ratios.json, train_meta.json, test_results.json, inspect.json, doctor.json, data_stats.json
  report.html
```

## Optional dependencies

`torchmine._optional.has(name)` and `require(name, extra)`. Every feature that needs an extra either degrades with a one-line message or raises `ImportError("... pip install torchmine[extra]")`.

| Extra | Enables |
|---|---|
| `[rich]` | The live dashboard (tqdm otherwise) |
| `[tb]` | TensorBoard logging and the embeddings projector |
| `[plots]` | All figures, PNGs, and images in the report |
| `[vision]` | ImageFolder, transforms, describe on images |
| `[gpu]` | GPU util and temperature |
| `[all]` | Everything above |
