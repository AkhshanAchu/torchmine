# Data

`tm.data` holds image and text datasets, splitting, statistics, transform suggestions and imbalance helpers. Every dataset here is a normal `torch.utils.data.Dataset` that returns `(x, y)`.

---

## ImageFolder

```python
tm.data.ImageFolder(root, transform=None, target_transform=None, recursive=True, class_depth=-1,
                    extensions=IMG_EXTS, split_dirs=False, verify="fast", loader="pil",
                    mode="RGB", classes=None, verbose=True)
```

Walks nested folders. The class is the folder directly above the image (`class_depth=-1`), or the k-th folder under `root` (`class_depth=1` means `root/cat/indoor/x.jpg` → `cat`).

| Parameter | Meaning |
|---|---|
| `split_dirs` | Detects top-level `train`/`val`/`valid`/`validation`/`dev`/`test` folders and exposes `.splits = {"train": ..., "val": ...}`. All splits share one class mapping. |
| `verify` | `"fast"` (PIL header check), `"full"` (full decode) or `"none"`. Unreadable files are skipped and listed in `.skipped` as `(path, reason)`. |
| `mode` | PIL mode to convert to (`"RGB"` by default, so batches stack). `None` keeps each file's own mode. |
| `classes` | Force a class list/order. |

Attributes: `classes`, `class_to_idx`, `samples` (`(path, idx)`), `targets`, `skipped`, `splits`.

Without a transform, items are **uint8 CHW tensors** (`torchvision.transforms.v2.functional.to_image`). Add `v2.ToDtype(torch.float32, scale=True)` yourself, or use `suggest_transforms`, which does it for you. `ds.describe()` is an alias for `tm.data.describe(ds)`.

**Common warnings:** *"ImageFolder skipped N unreadable files"*. Check `.skipped`; these are usually truncated downloads or non-image files with image extensions.

## split

```python
train_ds, val_ds, test_ds = tm.data.split(ds, (0.8, 0.1, 0.1), stratify=True, seed=0)
```

Returns `torch.utils.data.Subset`s. With stratification, each class is divided by the fractions using largest-remainder rounding, so class proportions match across splits. Labels come from `ds.targets` (through nested Subsets), the second tensor of a `TensorDataset`, or by iterating the dataset once. Fractions may sum to less than 1.

To give splits different transforms, point `subset.dataset` at a second ImageFolder over the same root with another transform (see `examples/image_folder.py`).

## describe

```python
stats = tm.data.describe(ds, max_samples=5000, plots=True, save=None)
```

Returns a `DataStats` dataclass and prints a table.

- **Classification:** counts per class, imbalance ratio (max/min) and `balance`, the normalized entropy of the class distribution (1 = perfectly balanced).
- **Images** (file-backed datasets): width/height/aspect/short-side percentiles, PIL mode counts, grayscale and RGBA counts, per-channel mean/std in [0, 1] (streamed with Welford over up to 1000 images), exact duplicate count and file-size percentiles.
- **Text:** char and whitespace-token length percentiles (p50/p90/p95/p99/max), vocab size, top tokens, empty rows and duplicate rows.
- **Generic tensors:** shape, dtype, per-feature (or per-channel) mean/std/min/max, NaN/Inf count, and target stats for regression.

`save=run_dir` writes `data_stats.json`, which `tm.report` picks up. `plots=True` stores a class-count bar chart in `stats.figures`.

## suggest_transforms

```python
res = tm.data.suggest_transforms(ds, task="classification", image_size="auto",
                                 strength="medium", pretrained=False, no_flip=False,
                                 channels=None, stats=None)
res.train, res.val      # real torchvision.transforms.v2.Compose objects
print(res.code)         # copy-pasteable Python that rebuilds exactly these
```

The rules, each printed as a comment next to its line:

- **Size**: the median short side snapped to {64, 96, 128, 160, 224, 256, 320, 384, 512}. Small datasets (< 1k) or tiny images (< 64 px) keep their native size, using Resize plus a padded RandomCrop. `pretrained=True` uses 224.
- **Train**: `RandomResizedCrop(size, scale=(0.8, 1))` (0.6 with `strength="strong"`), `RandomHorizontalFlip` unless `no_flip`, light `ColorJitter` for RGB, `TrivialAugmentWide` when strong and n ≥ 5k, and `RandomErasing` when strong.
- **Val**: `Resize(size / 0.875)` then `CenterCrop(size)`.
- **Grayscale majority**: `Grayscale(1)`, or `Grayscale(3)` with `channels=3`.
- **Both** end with `ToImage`, `ToDtype(float32, scale=True)` and `Normalize` using the dataset's own mean/std (or ImageNet stats with `pretrained=True`).

`res.code` is what actually builds the objects (it is `exec`'d), so the printed code always matches. Pass `no_flip=True` for digits, text or anything orientation-sensitive.

## Imbalance

| Function | Returns |
|---|---|
| `class_weights(ds, method="inverse" \| "sqrt_inverse" \| "effective", beta=0.999)` | A per-class weight tensor normalized to mean 1 (absent classes get 0). Pass it to `CrossEntropyLoss(weight=...)`. `"effective"` uses Cui et al.'s (1−β)/(1−βⁿ). |
| `balanced_sampler(ds, replacement=True)` | A `WeightedRandomSampler` with per-sample weight 1/count[class]. Use `DataLoader(ds, sampler=...)` and don't also set `shuffle`. |
| `tm.suggest_loss(ds_or_stats, task="auto")` | An instantiated loss plus a printed rationale. |

`suggest_loss` rules: imbalance ratio < 3 → `CrossEntropyLoss`. 3–20 → `FocalLoss(gamma=2)` (CE with class weights also works). > 20 → `ClassBalancedLoss` (focal base); also consider `balanced_sampler` or `LDAMLoss`. `task="multilabel"` → `AsymmetricLoss`. `"segmentation"` → `DiceCELoss`. Regression targets → `MSELoss`.

## Text

```python
ds = tm.data.TextFolder("texts/")                     # <class>/*.txt, one sample per file
ds = tm.data.TextFolder("texts/", lines=True)         # one sample per non-empty line
ds = tm.data.TextCSV("data.csv", text="review", label="sentiment", sep=",")
```

`TextCSV` uses the stdlib `csv` module. Labels are mapped to ints, and the sorted label strings are in `.classes`. Without `label`, items are `(text, -1)`. Both datasets expose `.texts` and `.targets`.

### SimpleTokenizer

```python
tok = tm.data.SimpleTokenizer.fit(ds_or_texts, max_vocab=30000, min_freq=2, lower=True,
                                  level="word")   # or level="char"
tok.encode("a great movie")        # list[int]; add_special=True wraps with <bos>/<eos>
tok.decode(ids); len(tok); tok.save("tok.json"); SimpleTokenizer.load("tok.json")
```

Special tokens: `<pad>=0`, `<unk>=1`, `<bos>=2`, `<eos>=3`. Words are matched with `\w+|[^\w\s]` (punctuation becomes separate tokens).

### text_loader

```python
dl = tm.data.text_loader(ds, tokenizer, max_len="p95", batch_size=32, shuffle=True,
                         return_dict=None, **dataloader_kwargs)
```

Each batch is padded to its longest sequence, capped at `max_len`. `max_len="p95"` (any `"pXX"`) is the XX-th percentile of tokenized lengths, measured on a sample of up to 2000 texts. Output format:

- **SimpleTokenizer** (default): `(ids, labels, lengths)`. With the Trainer, `lengths` lands in `extra` and the model gets `ids`.
- **HF tokenizers** (anything callable that returns `input_ids`): `{"input_ids", "attention_mask", "labels"}`, which the Trainer passes as `model(input_ids=..., attention_mask=...)`.

`return_dict=True` forces the dict format for SimpleTokenizer too (the mask is `ids != 0`).
