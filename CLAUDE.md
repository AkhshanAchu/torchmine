# CLAUDE.md — building torchmine

Read `SPEC.md` (behavior) and `README.md` (public API) before writing code. Build milestone by milestone. Do not start a milestone until the previous one passes its tests.

## Code style

- **Minimal comments in code.** No tutorial-style comments, no explaining what a line does. Comment only non-obvious math or a workaround, one line max.
- **Docstrings: one line**, plus `Args`/`Returns` only for public functions with non-obvious parameters. All explanation, examples and rationale go in `docs/`, not in code.
- Type hints on all public functions. Python ≥ 3.9 syntax compatible (`from __future__ import annotations`).
- Plain PyTorch idioms. No metaclasses, no magic registries, no global mutable state except verbosity.
- Small files. One concept per file as laid out in SPEC §1.
- Never mutate user objects silently. Checks that train must deep-copy or save/restore state.
- Heavy optional deps imported inside functions or via `_optional.require`.
- No `print` outside `_console.py`.
- Format with `ruff format`, lint with `ruff check`. Line length 100.

## Torch compatibility (non-negotiable)

- Users pass their own `nn.Module`, optimizer, loss, `Dataset`, `DataLoader`. We return torch objects or plain dataclasses/dicts.
- Everything usable without `Trainer`.
- Must run on CPU-only machines. CUDA/MPS paths guarded.
- `torch>=2.1`. Use `torch.amp.autocast(device_type=...)` and `torch.amp.GradScaler`.

## Documentation

- `docs/` holds one markdown file per area: `training.md`, `checks.md`, `inspection.md`, `data.md`, `losses.md`, `activations.md`, `visualization.md`, `utilities.md`, `faq.md`.
- Each public function gets: signature, what it does (2–4 sentences), parameters table, returns, a short example, and "common warnings and what they mean".
- `losses.md`: formula, input/target shapes, when to use, paper reference per loss.
- `inspection.md`: how to read each number (healthy ranges, heuristics, caveats).
- Keep `README.md` in sync with what ships.

## Project setup

- `pyproject.toml` (hatchling), package `torchmine`, version `0.1.0`.
- Core deps: `torch>=2.1`, `numpy`, `tqdm`.
- Extras: `rich`, `tb = [tensorboard]`, `plots = [matplotlib]`, `vision = [torchvision, pillow]`, `gpu = [nvidia-ml-py]`, `all = [...]`, `dev = [pytest, ruff, ...all]`.
- `tests/` with pytest. Tests must pass on CPU in < 2 minutes total. Use tiny models (2-layer MLP, tiny CNN) and synthetic data (`TensorDataset`, temp image folders created with PIL in `tmp_path`).
- `examples/`: `mnist_like_synthetic.py`, `image_folder.py`, `text_classification.py`, `plain_loop_with_tracker.py`, `segmentation_losses.py`. Each runs on CPU in < 1 minute with synthetic data.

## Milestones

### M1 — Foundations
`_optional`, `_console`, `utils/` (batch, device, seed, params, run_dir), `train/metrics.py`, `check/summary.py`.
Tests: `unpack`/`to_device` on nested structures, dict batches, summary on MLP/CNN/embedding model, tuple outputs.

### M2 — Trainer core
`Trainer.fit/evaluate/test/predict`, AMP, grad accumulation, clipping, schedulers + `plot_lr`, checkpoint save/load/resume, Ctrl+C handling, csv logger, tqdm dashboard, `History`, `Tracker`, callbacks + EarlyStopping.
Tests: loss decreases on synthetic data; resume yields identical next-step loss as uninterrupted run (CPU, deterministic); grad_accum=2 with bs=8 matches bs=16 grads within tolerance; `trainer.model is model`.

### M3 — Checks
smoke_test (with error translation), overfit_one_batch, grad_check, check_init, loader_speed, find_batch_size (CUDA path + CPU heuristic), check_leakage, doctor.
Tests: deliberately broken models (detached layer, wrong target dtype, wrong output size, NaN-producing layer) each produce the right fail + fix text; model state unchanged after every check.

### M4 — Rich dashboard, TensorBoard, NaN guard, EMA, SWA, LR finder, notifications
Tests: dashboard falls back without rich / non-TTY; NaN guard rollback halves lr and continues; lr_find restores state.

### M5 — Data
ImageFolder (nested, class_depth, split_dirs, corrupt files), split, describe (image/text/tensor), suggest_transforms (code string must `exec` into equivalent objects), imbalance helpers, suggest_loss, text datasets, SimpleTokenizer, text_loader.
Tests: temp folder trees with nested dirs and a corrupt file; stratified split proportions; `exec(result.code)` reproduces transforms.

### M6 — nn
All losses and activations per SPEC §6 with the equivalence tests in §6.3.

### M7 — Inspection
weight_stats, update ratio summary, dead_neurons, spectral, overfit_report, calibration (+ temperature), gradcam, embeddings, evaluate, `inspect()`.
Tests: dead neurons detected on a model with a forced-negative bias; weight change ~0 for frozen layer; ECE 0 for a perfectly calibrated synthetic case.

### M8 — Plots, HTML report, compare
All plot functions, `report.html` self-contained (open it, no network requests), `compare`.
Tests: report builds from a finished run folder; HTML has no external `src=`/`href=` URLs.

### M9 — Polish
Lazy imports, import time check, docs complete, examples run, README synced, `ruff` clean.

## Definition of done (each milestone)
- `pytest -q` green on CPU.
- `ruff check` clean.
- Docs for every new public function in `docs/`.
- An example or test exercising it end-to-end.
