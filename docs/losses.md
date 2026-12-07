# Losses

Every loss is an `nn.Module` in `tm.nn`, with a pure function in `tm.nn.functional`. All of them compute in float32 internally, so they're safe under AMP autocast. Unless noted otherwise, `reduction` is `"mean"`, `"sum"` or `"none"`, and `ignore_index` (default −100) drops targets from both the loss and the mean.

Notation: `p_t` is the predicted probability of the true class, `C` the number of classes.

---

## Class imbalance and hard examples

### FocalLoss

`FocalLoss(gamma=2.0, alpha=None, reduction="mean", ignore_index=-100, task="multiclass")`

- **Formula:** `FL = −α_t (1 − p_t)^γ log p_t`.
- **Shapes:** multiclass takes logits `(N, C, *)` and long targets `(N, *)`. `task="binary"` or `"multilabel"` takes logits and float `{0,1}` targets of the same shape, with sigmoid probabilities.
- **alpha:** a per-class tensor (multiclass) or a float weight for positives (binary/multilabel).
- **When:** class imbalance and many easy examples (dense detection, long tail). `gamma=0` is exactly cross-entropy.
- **Paper:** Lin et al., *Focal Loss for Dense Object Detection*, ICCV 2017.

### ClassBalancedLoss

`ClassBalancedLoss(samples_per_class, beta=0.999, base="focal"|"ce"|"bce", gamma=2.0)`

- **Formula:** each class is weighted by `(1 − β) / (1 − β^{n_c})` (the "effective number" of samples), with weights normalized to sum to C, then applied to focal, CE or BCE.
- **Shapes:** as for FocalLoss. `"bce"` accepts `(N,)` class indices, which are one-hot encoded internally.
- **When:** long-tailed classification. β → 1 approaches inverse-frequency weighting; β = 0 means no reweighting.
- **Paper:** Cui et al., *Class-Balanced Loss Based on Effective Number of Samples*, CVPR 2019.

### LDAMLoss

`LDAMLoss(samples_per_class, max_m=0.5, s=30, weight=None)`

- **Formula:** subtracts a margin `Δ_c ∝ n_c^{−1/4}` (largest margin = `max_m`) from the true-class logit, then computes `CE(s · logits)`.
- **Shapes:** `(N, C)` logits, `(N,)` long targets. Works best with cosine-normalized logits, e.g. normalized features and weights in the last layer.
- **When:** long tail. Pairs well with deferred re-weighting (switch `weight=` to class weights after some epochs).
- **Paper:** Cao et al., *Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss*, NeurIPS 2019.

### PolyLoss

`PolyLoss(epsilon=1.0, label_smoothing=0.0)`

- **Formula:** Poly-1, `CE + ε (1 − p_t)`. `epsilon=0` is CE.
- **Shapes:** `(N, C, *)` logits, `(N, *)` long targets.
- **When:** a drop-in replacement for CE. Try `epsilon ∈ {−1, 1, 2}`.
- **Paper:** Leng et al., *PolyLoss: A Polynomial Expansion Perspective of Classification Loss Functions*, ICLR 2022.

### AsymmetricLoss

`AsymmetricLoss(gamma_neg=4, gamma_pos=0, clip=0.05)`

- **Formula:** `L+ = (1−p)^{γ+} log p` and `L− = p_m^{γ−} log(1 − p_m)`, where `p_m = max(p − clip, 0)` shifts easy negatives to zero. `"mean"` averages over all N×C elements.
- **Shapes:** `(N, C)` logits, `(N, C)` `{0,1}` targets.
- **When:** multi-label problems with many negatives per sample.
- **Paper:** Ridnik et al., *Asymmetric Loss For Multi-Label Classification*, ICCV 2021.

## Segmentation

The input is logits `(N, C, H, W)` with long targets `(N, H, W)` (softmax), or binary logits `(N, 1, H, W)` with float targets `(N, H, W)` or `(N, 1, H, W)` (sigmoid). Statistics are pooled over the batch and spatial dims, giving one score per class. `reduction` then applies across classes. `ignore_index=None` by default. `from_logits=False` lets you pass probabilities instead.

### DiceLoss

`DiceLoss(smooth=1.0, multiclass=True, ignore_index=None, from_logits=True)`

- **Formula:** `1 − (2|P∩T| + s) / (|P| + |T| + s)` per class.
- **When:** foreground/background imbalance and small structures.
- **Paper:** Milletari et al., *V-Net*, 3DV 2016.

### TverskyLoss

`TverskyLoss(alpha=0.5, beta=0.5, smooth=1.0)`

- **Formula:** `1 − (TP + s) / (TP + α FP + β FN + s)`. With α = β = 0.5 and `smooth=0` it equals Dice.
- **When:** you care more about misses (raise β) or false alarms (raise α).
- **Paper:** Salehi et al., *Tversky loss function for image segmentation*, MLMI 2017.

### FocalTverskyLoss

`FocalTverskyLoss(alpha=0.7, beta=0.3, gamma=0.75)`

- **Formula:** `(1 − TI)^γ`.
- **When:** small lesions or structures; γ < 1 boosts hard examples.
- **Paper:** Abraham & Khan, *A Novel Focal Tversky loss function*, ISBI 2019.

### LovaszSoftmaxLoss

`LovaszSoftmaxLoss(classes="present", ignore_index=None)`

- **Formula:** the Lovász extension of the Jaccard loss over pixel errors sorted per class. `classes="present"` averages only over classes that appear in the targets.
- **When:** you want to optimize IoU directly, typically as a fine-tuning loss after CE.
- **Paper:** Berman et al., *The Lovász-Softmax loss*, CVPR 2018.

### DiceCELoss

`DiceCELoss(dice_weight=0.5, smooth=1.0, ignore_index=None)`

- **Formula:** `w · Dice + (1 − w) · CE` (BCE for a single channel).
- **When:** the default segmentation choice. CE keeps gradients smooth early; Dice handles imbalance.

## Noisy labels

### SymmetricCELoss

`SymmetricCELoss(alpha=0.1, beta=1.0)`

- **Formula:** `α CE + β RCE`, where `RCE = −Σ p_k log q_k` with log 0 clipped to log 1e-4.
- **Shapes:** `(N, C, *)` logits, `(N, *)` targets.
- **When:** noisy or crowd-sourced labels.
- **Paper:** Wang et al., *Symmetric Cross Entropy for Robust Learning with Noisy Labels*, ICCV 2019.

### GeneralizedCELoss

`GeneralizedCELoss(q=0.7)`

- **Formula:** `(1 − p_t^q) / q`. q → 0 approaches CE; q = 1 is MAE.
- **When:** noisy labels. It is more robust than CE but trains more slowly.
- **Paper:** Zhang & Sabuncu, *Generalized Cross Entropy Loss*, NeurIPS 2018.

## Contrastive and metric learning

### SupConLoss

`SupConLoss(temperature=0.07)`; call as `loss(features, labels=None)`.

- **Formula:** for each anchor, `−mean_{positives} log softmax(sim / τ)`, where self-similarity is excluded and features are L2-normalized.
- **Shapes:** features `(N, views, D)`, labels `(N,)`. `labels=None` gives SimCLR (the other views of the same sample are the positives).
- **Paper:** Khosla et al., *Supervised Contrastive Learning*, NeurIPS 2020.

### InfoNCELoss

`InfoNCELoss(temperature=0.07, symmetric=True)`; call as `loss(a, b)`.

- **Formula:** `CE(a·bᵀ/τ, arange(N))`, averaged over both directions when `symmetric=True` (CLIP-style).
- **Shapes:** `a, b` are `(N, D)`; row `i` of `a` is paired with row `i` of `b`.
- **Paper:** van den Oord et al., *CPC*, 2018; Radford et al., *CLIP*, 2021.

### SigmoidContrastiveLoss

`SigmoidContrastiveLoss(t_init=log 10, b_init=−10)`; call as `loss(a, b)`.

- **Formula:** `−(1/N) Σ_ij log σ(z_ij (e^t a_i·b_j + b))`, with `z = +1` on the diagonal and `−1` elsewhere. `t` and `b` are learnable, so include the loss's parameters in your optimizer.
- **Paper:** Zhai et al., *Sigmoid Loss for Language Image Pre-Training (SigLIP)*, ICCV 2023.

### ArcFace / CosFace

These are **heads** that return logits; train them with `nn.CrossEntropyLoss`.

```python
head = tm.nn.ArcFace(in_features=512, num_classes=1000, s=64.0, m=0.5)
logits = head(embeddings, labels)            # training: margin applied to target class
loss = F.cross_entropy(logits, labels)
logits = head(embeddings)                    # inference: s · cos θ
```

- **ArcFace:** `s · cos(θ + m)` on the target class. Past θ = π − m it falls back to `cos θ − m·sin m` to stay monotonic. Deng et al., CVPR 2019.
- **CosFace:** `s · (cos θ − m)`. Wang et al., CVPR 2018.
- **When:** face/re-identification and other embedding tasks where cosine distance is used at test time.

## Verifying

`tests/test_m6_nn.py` checks: Focal with γ = 0 equals CE (including `ignore_index`), Poly with ε = 0 equals CE, Tversky with α = β = 0.5 equals Dice, perfect predictions give zero Dice/Lovász, reference formulas on small tensors, finite gradients, every reduction mode, a `torch.compile` smoke test, and AMP (fp16 on CUDA, bf16 on CPU).
