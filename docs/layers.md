# Layers

Research layers as plain `nn.Module` building blocks, importable from `tm.nn` (also `tm.nn.layers`). They are pure PyTorch: no compiled extensions, they run on CPU, and they work with `torch.autocast` (FFT layers compute in float32 internally). You drop them into your own model; nothing here needs the `Trainer`.

**Conventions**

- Vision layers take `(N, C, H, W)`. Token layers take `(N, L, D)`. Graph layers take node features `(num_nodes, F)` plus a long `edge_index` of shape `(2, E)` holding `[source, target]` rows.
- `kernel_size` must be odd, and padding is always "same" (`dilation · (k // 2)`), so stride 1 keeps the spatial size and stride 2 gives `ceil(H / 2)`.
- Every constructor validates its arguments and every forward checks the input rank and channel count. Mistakes raise a `ValueError` that names the layer, the expected shape and the shape you passed, instead of a deep torch error.
- Layers never modify their input in place.

```python
import torch, torchmine as tm

block = torch.nn.Sequential(
    tm.nn.RepVGGBlock(3, 32),
    tm.nn.CoordAttention(32),
    tm.nn.DepthwiseSeparableConv2d(32, 64, stride=2),
    tm.nn.SplineActivation(64),
)
y = block(torch.randn(8, 3, 32, 32))       # (8, 64, 16, 16)
```

---

## Kolmogorov–Arnold networks (KAN)

KAN layers replace the fixed activation plus weight matrix of an MLP with a learnable 1-D function on every input→output edge.

### KANLinear

`KANLinear(in_features, out_features, grid_size=5, spline_order=3, grid_range=(-1, 1), base_activation=nn.SiLU, scale_noise=0.1, scale_base=1.0, scale_spline=1.0)`

Computes `y_o = Σ_i [ w_b · silu(x_i) + w_s · spline_oi(x_i) ]`, where each `spline_oi` is a B-spline of order `spline_order` on `grid_size` uniform intervals over `grid_range`. It is the efficient "basis-matmul" formulation, so the cost is one `(N, in·(G+k)) × (in·(G+k), out)` matmul plus the base path. It accepts any `(..., in_features)` input.

| Parameter | Meaning |
|---|---|
| `grid_size` | number of spline intervals. More gives finer functions and more parameters (`in·out·(G+k)`) |
| `spline_order` | B-spline degree (3 = cubic) |
| `grid_range` | where the splines live. Outside it only the base path is active |
| `base_activation` | factory for the residual path, e.g. `nn.SiLU`, `nn.Identity` |
| `scale_noise` | std of the initial spline coefficients, divided by `grid_size` |

**Returns:** `(..., out_features)`.

**Methods:** `regularization_loss(l1=1.0, entropy=1.0)` is the sparsity penalty from the KAN paper (L1 plus entropy of mean |coefficient| per edge). Add `λ · layer.regularization_loss()` to your loss to prune edges.

```python
kan = tm.nn.KANLinear(16, 8)
y = kan(torch.tanh(x))                    # keep inputs inside grid_range
loss = task_loss + 1e-4 * kan.regularization_loss()
```

**Common warnings:** inputs far outside `grid_range` get no spline contribution, and the layer degrades to `Linear(silu(x))`. Normalize first (LayerNorm, tanh, BatchNorm) or widen `grid_range`. Memory is about `(G+k)×` that of a linear layer's input, so large `in_features × grid_size` is expensive.

**Paper:** Liu et al., *KAN: Kolmogorov–Arnold Networks*, 2024.

### KAN

`KAN(widths, **kan_kwargs)` is an `nn.Sequential` of `KANLinear` layers: `KAN([2, 8, 1])` maps 2 → 8 → 1. Its `regularization_loss()` sums the per-layer penalties. The kwargs go to every layer.

```python
model = tm.nn.KAN([2, 5, 1], grid_size=8)
```

### ChebyKANLinear, LegendreKANLinear

`ChebyKANLinear(in_features, out_features, degree=4)`, `LegendreKANLinear(in_features, out_features, degree=4)`

These are polynomial KAN layers. Inputs are squashed with `tanh` into `[-1, 1]`, expanded in Chebyshev `T_0..T_d` or Legendre `P_0..P_d` polynomials, and mixed with learnable coefficients `(in, out, d+1)`. They have fewer parameters than spline KAN and no grid to tune.

**Returns:** `(..., out_features)`. `layer.basis(x)` returns the list of polynomial terms.

**Common warnings:** high degrees (> 8) oscillate. Since inputs pass through `tanh`, very large activations saturate, so put a norm layer before them.

**Paper:** SS et al., *Chebyshev Polynomial-Based Kolmogorov–Arnold Networks*, 2024.

### WavKANLinear

`WavKANLinear(in_features, out_features, wavelet="mexican_hat"|"morlet"|"dog")`

Each edge is `w · ψ((x − t) / s)` with learnable scale `s` and translation `t`, plus a SiLU base path. Wavelets are localized in both space and frequency, which helps with signals that have sharp features. Memory is `(N, out, in)`.

**Paper:** Bozorgasl & Chen, *Wav-KAN: Wavelet Kolmogorov–Arnold Networks*, 2024.

---

## Efficient and structured convolutions

### DepthwiseSeparableConv2d

`DepthwiseSeparableConv2d(in_channels, out_channels, kernel_size=3, stride=1, dilation=1, bias=True)`

A depthwise `k×k` conv followed by a pointwise `1×1` conv. It costs about `1/out + 1/k²` of a full conv's FLOPs and parameters. **Returns** `(N, out, H/stride, W/stride)`. **When:** mobile backbones and any place a full conv is too heavy. Chollet, *Xception*, CVPR 2017.

### WSConv2d

`WSConv2d(*conv2d_args, eps=1e-5, **conv2d_kwargs)` is an `nn.Conv2d` subclass, so it takes the same arguments. Each filter's weight is standardized to zero mean and unit variance on every forward pass. `standardized_weight()` returns the weight actually used. **When:** with GroupNorm and small batches, or in normalizer-free nets. Qiao et al., *Micro-Batch Training with Batch-Channel Normalization and Weight Standardization*, 2019.

**Common warnings:** because the weight is renormalized, weight decay no longer shrinks the function. Pair it with GroupNorm/LayerNorm, not BatchNorm, if you want the full benefit.

### MixConv2d

`MixConv2d(channels, kernel_sizes=(3, 5, 7), stride=1)`

A depthwise conv with channels split evenly across kernel sizes (the first split gets the remainder), so one layer sees several receptive fields. It keeps the channel count. Tan & Le, *MixConv*, BMVC 2019.

### LargeKernelConv2d

`LargeKernelConv2d(channels, kernel_size=21, dilation=3, attention=True)`

Approximates a `kernel_size × kernel_size` depthwise conv with a `(2d−1)` depthwise conv, a dilated depthwise conv and a `1×1` conv. With `attention=True` it returns `x · LKA(x)` (VAN's Large Kernel Attention); otherwise it returns the conv output. Guo et al., *Visual Attention Network*, 2022.

### GhostConv2d

`GhostConv2d(in_channels, out_channels, kernel_size=1, ratio=2, dw_size=3, stride=1, relu=True)`

A primary conv produces `ceil(out / ratio)` maps, and cheap depthwise convs generate the rest ("ghost" features). Each part has BN, plus ReLU when `relu=True`. Han et al., *GhostNet*, CVPR 2020.

### PartialConv2d

`PartialConv2d(channels, n_div=4, kernel_size=3)`

Convolves only the first `channels // n_div` channels and passes the rest through unchanged. It is FasterNet's PConv, cutting FLOPs and memory access; follow it with a pointwise conv to mix channels. Chen et al., *Run, Don't Walk*, CVPR 2023.

**Common warnings:** this is not the inpainting "partial convolution" (Liu et al., 2018), which renormalizes by a mask.

### OctaveConv2d

`OctaveConv2d(in_channels, out_channels, kernel_size=3, alpha_in=0.5, alpha_out=0.5, stride=1, bias=False)`

Splits features into a high-frequency group at full resolution and a low-frequency group at half resolution, with four cross paths (h→h, h→l, l→h, l→l). Use `alpha_in=0` on the first layer (it takes a tensor) and `alpha_out=0` on the last (it returns a tensor). Middle layers take and return a `(high, low)` tuple. With `alpha_in=alpha_out=0` it is exactly a plain conv. Chen et al., *Drop an Octave*, ICCV 2019.

```python
first = tm.nn.OctaveConv2d(3, 32, alpha_in=0.0)
mid = tm.nn.OctaveConv2d(32, 32)
last = tm.nn.OctaveConv2d(32, 64, alpha_out=0.0)
y = last(mid(first(x)))
```

**Common warnings:** "expects a (high, low) tuple" means you passed a tensor to a layer with `alpha_in > 0`. Inputs need `H, W >= 2` (4 with stride 2).

---

## Difference convolutions

These compute gradient-like features (central, angular, radial pixel differences). Each one is mathematically a plain conv with a transformed kernel, so `effective_weight()` returns that kernel and `to_conv2d()` returns an equivalent `nn.Conv2d` for deployment.

### CDConv2d

`CDConv2d(in_channels, out_channels, kernel_size=3, stride=1, dilation=1, groups=1, bias=False, theta=0.7)`

Central difference conv: `θ · Σ w·(x_p − x_center) + (1−θ) · Σ w·x_p`. `theta=0` is a plain conv and `theta=1` is a pure difference. It captures fine texture and is robust to illumination. Yu et al., *Searching Central Difference Convolutional Networks for Face Anti-Spoofing*, CVPR 2020.

### PixelDifferenceConv2d

`PixelDifferenceConv2d(in_channels, out_channels, mode="cd", stride=1, dilation=1, groups=1, bias=False)`

A 3×3 pixel difference conv from PiDiNet. `mode="cv"` is vanilla, `"cd"` central difference, `"ad"` angular difference (each pixel minus its clockwise neighbor) and `"rd"` radial difference (outer 5×5 ring minus inner ring; the effective kernel is 5×5). **When:** edge and contour detection, lightweight texture features. Su et al., *Pixel Difference Networks for Efficient Edge Detection*, ICCV 2021.

---

## Reparameterizable blocks

### RepVGGBlock

`RepVGGBlock(in_channels, out_channels, stride=1, groups=1, act=True)`

Sums a 3×3 conv+BN, a 1×1 conv+BN and an identity BN branch (identity only when `in == out` and `stride == 1`), then applies ReLU. After training, `block.reparameterize()` fuses everything into a single 3×3 conv in place and returns the block. In eval mode the output is identical (tested to 1e-5) and inference is faster. `fused_kernel()` returns the fused `(weight, bias)` without changing the block, and `deployed` says whether it has been fused.

```python
model.eval()
for m in model.modules():
    if isinstance(m, tm.nn.RepVGGBlock):
        m.reparameterize()
```

**Common warnings:** fuse only in eval mode; the result uses BN running statistics. A fused block's `state_dict` has different keys (`fused.*`), so save the training checkpoint before fusing. Ding et al., *RepVGG*, CVPR 2021.

---

## Dynamic convolutions

### CondConv2d

`CondConv2d(in_channels, out_channels, kernel_size=3, num_experts=4, stride=1, dilation=1, groups=1, bias=True, dropout=0.0)`

Each sample gets its own kernel `Σ_e r_e · W_e`, where `r = sigmoid(Linear(GAP(x)))`. Capacity grows with `num_experts` at roughly constant FLOPs. `routing(x)` returns `r` with shape `(N, E)`. Yang et al., *CondConv*, NeurIPS 2019.

### DynamicConv2d

`DynamicConv2d(..., num_experts=4, reduction=4, temperature=30.0)`

Like CondConv but with a softmax over experts, so the weights sum to 1. The temperature starts high (30), giving near-uniform mixing early in training. Chen et al., *Dynamic Convolution*, CVPR 2020.

### ODConv2d

`ODConv2d(in_channels, out_channels, kernel_size=3, num_experts=4, stride=1, dilation=1, groups=1, reduction=0.0625, min_hidden=16, temperature=1.0)`

Omni-dimensional dynamic conv: four attentions (spatial `k×k`, input channel, output channel, expert) multiply the kernel per sample. `attentions(x)` returns them as a dict. Li et al., *Omni-Dimensional Dynamic Convolution*, ICLR 2022.

**Common warnings (all three):** per-sample kernels are implemented as one grouped conv over the batch, so memory scales with `N · out · in · k²`. Large batches with wide layers can be heavy.

### Involution2d

`Involution2d(channels, kernel_size=7, stride=1, group_channels=16, reduction=4)`

The inverse of convolution: a `k×k` kernel is generated from each pixel's own features and shared across the `group_channels` channels of a group. It is location-specific and channel-agnostic. The channel count is preserved. Li et al., *Involution*, CVPR 2021.

### DeformConv2d, deform_conv2d

`DeformConv2d(in_channels, out_channels, kernel_size=3, stride=1, dilation=1, groups=1, offset_groups=1, modulated=True, bias=True)`

A conv whose `k×k` sampling grid is shifted per pixel by learned offsets, predicted by a zero-initialized conv so training starts as a plain conv. `modulated=True` (DCNv2) also learns a sigmoid mask per tap, initialized to 0.5. It is implemented with bilinear `grid_sample`, needs no compiled ops, and matches `torchvision.ops.deform_conv2d` (tested).

`deform_conv2d(x, offset, weight, bias=None, stride=1, padding=0, dilation=1, mask=None)` is the functional form, with torchvision's offset layout `(N, 2·G·kh·kw, Ho, Wo)` as `(dy, dx)` pairs.

**Common warnings:** memory is `k²×` the input (all samples are materialized). On CUDA, torchvision's kernel is faster when it is available. Dai et al., *Deformable Convolutional Networks*, ICCV 2017; Zhu et al., *Deformable ConvNets v2*, CVPR 2019.

---

## Channel and spatial attention gates

All of these keep the input shape and return `x` reweighted.

| Layer | Signature | What it gates | Paper |
|---|---|---|---|
| `SEBlock` | `(channels, reduction=16, min_hidden=8)` | channels, from global average pool → MLP → sigmoid. Also accepts 3-D/5-D inputs | Hu et al., *Squeeze-and-Excitation Networks*, CVPR 2018 |
| `ECA` | `(channels, kernel_size=None, gamma=2, b=1)` | channels, via a 1-D conv over pooled channels; `k` chosen from `C` when `None` | Wang et al., *ECA-Net*, CVPR 2020 |
| `GlobalContextBlock` | `(channels, reduction=16)` | adds an attention-pooled global context vector to every position | Cao et al., *GCNet*, ICCVW 2019 |
| `SimAM` | `(e_lambda=1e-4)` | every element, parameter-free, from an energy function | Yang et al., *SimAM*, ICML 2021 |
| `CoordAttention` | `(channels, reduction=32, min_hidden=8)` | channels × position, from H- and W-pooled descriptors | Hou et al., *Coordinate Attention*, CVPR 2021 |
| `TripletAttention` | `(kernel_size=7, spatial=True)` | the (C,W), (H,C) and (H,W) planes via rotations, averaged | Misra et al., *Rotate to Attend*, WACV 2021 |
| `PolarizedSelfAttention` | `(channels, mode="parallel"\|"sequential")` | channel-only and spatial-only branches; `channel_gate`/`spatial_gate` exposed | Liu et al., *Polarized Self-Attention*, 2021 |

```python
feat = tm.nn.SEBlock(256)(feat)
```

**Common warnings:** gates multiply features by values in (0, 1). Stacking many of them without residual connections shrinks activations; use them inside residual blocks.

---

## Attention and token mixing

### CrissCrossAttention

`CrissCrossAttention(channels, reduction=8)`

Each pixel attends to all pixels in its row and column, costing `O(HW(H+W))` instead of `O((HW)²)`. Apply it twice to reach every pixel. The output is `γ · attention + x` with `γ` initialized to 0, so the block starts as the identity. Huang et al., *CCNet*, ICCV 2019.

### AxialAttention2d

`AxialAttention2d(channels, heads=4, dropout=0.0)`

Multi-head self-attention along H, then along W (two `nn.MultiheadAttention`). It gives a global receptive field at `O(HW(H+W))` and has no residual inside. Ho et al., *Axial Attention in Multidimensional Transformers*, 2019.

### NeighborhoodAttention2d

`NeighborhoodAttention2d(channels, heads=4, kernel_size=7, qkv_bias=True)`

Each pixel attends to its `k×k` nearest neighbors. Windows are clamped at borders, so every query sees exactly `k²` keys, and there is a learnable relative position bias. With `kernel_size` equal to the image size it is exactly global attention (tested).

**Common warnings:** needs `H, W >= kernel_size`. This pure-torch version gathers neighbors explicitly; memory is `N·H·W·k²·d`, fine for small maps but use NATTEN for large ones. Hassani et al., *Neighborhood Attention Transformer*, CVPR 2023.

### ExternalAttention

`ExternalAttention(dim, memory=64)` on `(N, L, D)`. Attention against two small learnable memory matrices shared across the dataset, with double normalization (softmax over tokens, then L1 over memory slots). Linear in `L`. Guo et al., *Beyond Self-Attention: External Attention*, 2021.

### FocalModulation

`FocalModulation(channels, focal_level=2, focal_window=3, focal_factor=2, dropout=0.0)` on `(N, C, H, W)`. Replaces self-attention with gated aggregation of multi-scale depthwise contexts plus a global context, which modulates a query projection. Yang et al., *Focal Modulation Networks*, NeurIPS 2022.

### CrossCovarianceAttention

`CrossCovarianceAttention(dim, heads=8, qkv_bias=False)` on `(N, L, D)`. Attention between feature channels (`d×d` per head, on L2-normalized q/k with a learnable temperature) instead of between tokens. Linear in sequence length and equivariant to token permutations. El-Nouby et al., *XCiT*, NeurIPS 2021.

### MultiHeadLatentAttention

`MultiHeadLatentAttention(dim, heads=8, kv_latent_dim=dim//4, q_latent_dim=None, causal=False, dropout=0.0)` on `(N, L, D)`.

Keys and values are up-projected from one small shared latent `c = LayerNorm(W_down · x)`, so an inference cache stores only `kv_latent_dim` numbers per token instead of `2·dim`. `q_latent_dim` optionally low-ranks the query too.

- `forward(x, attn_mask=None, latent_cache=None)`. `attn_mask` follows `F.scaled_dot_product_attention`. Pass `latent_cache=layer.latent(prefix)` to attend over earlier tokens; with `causal=True` the mask is offset correctly (tested against the full sequence).
- `latent(x)` returns the `(N, L, kv_latent_dim)` latent.

**Common warnings:** this is MLA without DeepSeek's decoupled RoPE key; add positional information yourself (e.g. apply RoPE to the input or use learned positions). DeepSeek-AI, *DeepSeek-V2*, 2024.

### MixerBlock

`MixerBlock(num_tokens, dim, token_hidden=num_tokens//2, channel_hidden=4·dim, dropout=0.0)` on `(N, L, D)`. A pre-norm residual token-mixing MLP (across L), then a channel-mixing MLP (across D). `L` must equal `num_tokens`. Tolstikhin et al., *MLP-Mixer*, NeurIPS 2021.

### SpatialGatingUnit, GMLPBlock

`SpatialGatingUnit(dim, num_tokens, causal=False)` splits channels in half and multiplies one half by a linear projection across tokens of the other. The weight is initialized near 0 and the bias to 1, so it starts as a near-identity gate. Output is `(N, L, dim/2)`. `causal=True` masks future tokens.

`GMLPBlock(dim, num_tokens, hidden=6·dim, causal=False)` is the full pre-norm residual gMLP block. Liu et al., *Pay Attention to MLPs*, NeurIPS 2021.

### MixtureOfExperts

`MixtureOfExperts(dim, num_experts=8, top_k=2, hidden=4·dim, expert=None, noise_std=0.0)` on `(..., dim)`.

A softmax router picks the `top_k` experts per token; their outputs are combined with renormalized gate weights. After every forward:

- `moe.aux_loss` holds the Switch-Transformer load-balancing loss `E · Σ f_e · P_e` (1.0 when perfectly balanced). Add `coef * moe.aux_loss` (typically 1e-2) to your loss.
- `moe.last_load` holds the fraction of routing slots each expert received.

`expert=lambda dim, hidden: nn.Module` swaps in your own expert. `noise_std` adds router noise during training. `route(tokens)` returns `(probs, weights, indices)`.

```python
moe = tm.nn.MixtureOfExperts(512, num_experts=8, top_k=2)
y = moe(x)
loss = task_loss + 0.01 * moe.aux_loss
```

**Common warnings:** without the aux loss, routing usually collapses onto a few experts; watch `last_load`. Experts run as a Python loop over experts (no capacity dropping), which is fine up to tens of experts. Shazeer et al., *Outrageously Large Neural Networks*, ICLR 2017; Fedus et al., *Switch Transformers*, JMLR 2022.

---

## Fourier and spectral layers

All FFTs run in float32 and cast back, so these work under bf16/fp16 autocast. Complex weights are stored as real tensors with a trailing dim of 2, so every optimizer, `weight_stats` and checkpointing works unchanged.

### SpectralConv1d, SpectralConv2d

`SpectralConv1d(in_channels, out_channels, modes)`, `SpectralConv2d(in_channels, out_channels, modes1, modes2)`

The Fourier Neural Operator layer: an FFT, a learned complex channel mixing on the lowest `modes` frequencies (both positive and negative row frequencies in 2-D), with the higher frequencies zeroed, then an inverse FFT. Because the weights live in frequency space, the same layer runs at any input resolution (it is trained at one and evaluated at another).

Weights use a variance-preserving init (`std = 1/sqrt(2·in)` per real/imaginary part); the reference FNO code's `1/(in·out)` makes outputs vanish for wide layers, which `tm.check_init` flags.

**Common warnings:** it is a low-pass layer by design, and frequencies above `modes` are discarded. Pair it with a pointwise path (`FNOBlock2d`) so high-frequency information can still flow. Li et al., *Fourier Neural Operator for Parametric PDEs*, ICLR 2021.

### FNOBlock2d

`FNOBlock2d(channels, modes1, modes2, activation=nn.GELU)` computes `act(SpectralConv2d(x) + Conv1×1(x))`, one FNO layer. Stack 4 of them between a lifting and a projection conv for a full FNO.

### AFNO2d

`AFNO2d(channels, num_blocks=8, sparsity_threshold=0.01, hard_thresholding_fraction=1.0, hidden_factor=1)` on `(N, C, H, W)`. A token mixer that applies a block-diagonal two-layer complex MLP in Fourier space with soft-shrinkage for sparsity. `hard_thresholding_fraction < 1` keeps only the lowest fraction of width frequencies. As in the paper, the input is added back (residual inside). Guibas et al., *Adaptive Fourier Neural Operators*, ICLR 2022.

### GlobalFilter2d

`GlobalFilter2d(channels, height, width)` multiplies the 2-D spectrum elementwise by a learnable complex filter, a global depthwise conv in `O(HW log HW)`. The input size is fixed at construction. Rao et al., *Global Filter Networks*, NeurIPS 2021.

### FourierUnit, FFC2d

`FourierUnit(in_channels, out_channels)` applies 1×1 conv + BN + ReLU on the stacked real and imaginary parts of the spectrum: a global receptive field in one layer.

`FFC2d(in_channels, out_channels, kernel_size=3, ratio_in=0.5, ratio_out=0.5, stride=1, bias=False)` is Fast Fourier Convolution. A local branch (ordinary convs) and a global branch (spectral transform built on `FourierUnit`) exchange information. Like `OctaveConv2d`, it takes a tensor when `ratio_in=0`, returns a tensor when `ratio_out=0`, and uses `(local, global)` tuples in between. Chi et al., *Fast Fourier Convolution*, NeurIPS 2020.

---

## Graph layers

Pure torch, no PyG required. `edge_index[0]` is the source and `edge_index[1]` the target; messages flow source → target. The layers validate that `edge_index` is `(2, E)`, an integer type, and in range.

### GCNConv

`GCNConv(in_features, out_features, self_loops=True, bias=True)`. Computes `D^-½ (A + I) D^-½ X W`; `forward(x, edge_index, edge_weight=None)`. Matches the dense formula (tested). Kipf & Welling, *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR 2017.

### GATConv

`GATConv(in_features, out_features, heads=1, concat=True, negative_slope=0.2, dropout=0.0, self_loops=True, bias=True)`. Attention over incoming edges, `softmax_j LeakyReLU(aᵀ[Wh_i ‖ Wh_j])`. Heads are concatenated (`heads·out`) or averaged (`out`). `forward(x, edge_index, return_attention=False)`; with `True` it also returns the per-edge attention `(E', heads)` including self loops. Veličković et al., *Graph Attention Networks*, ICLR 2018.

### EdgeConv

`EdgeConv(in_channels, out_channels, k=20)` on point features `(B, C, N)`. A dynamic graph conv: the kNN graph is rebuilt from the current features at every layer, and each point takes the max over neighbors of `MLP([x_i, x_j − x_i])`. Equivariant to point permutations. Wang et al., *Dynamic Graph CNN for Learning on Point Clouds*, TOG 2019.

**Common warnings:** kNN builds an `N×N` distance matrix per sample, so use it for clouds up to a few thousand points.

Helpers in `tm.nn.layers.graph`: `add_self_loops(edge_index, num_nodes)`, `scatter_softmax(scores, index, num_nodes)`, `knn(x, k)`.

---

## Recurrent and iterative layers

### ConvLSTMCell, ConvLSTM

`ConvLSTMCell(in_channels, hidden_channels, kernel_size=3, bias=True)`: `cell(x, state=None) -> (h, c)` for one `(N, C, H, W)` step.

`ConvLSTM(in_channels, hidden_channels, kernel_size=3, num_layers=1, batch_first=True)`. Input `(N, T, C, H, W)` (or `(T, N, …)` with `batch_first=False`). Returns `(outputs, (h_n, c_n))` like `nn.LSTM`: outputs `(N, T, hidden, H, W)` from the last layer, and `h_n`, `c_n` of shape `(num_layers, N, hidden, H, W)`. Pass the state back to continue a sequence (tested equal to one long run). Shi et al., *Convolutional LSTM Network*, NeurIPS 2015.

### ConvGRUCell, ConvGRU

The GRU version with the same API; `ConvGRU` returns `(outputs, h_n)`. Ballas et al., *Delving Deeper into Convolutional Networks for Learning Video Representations*, ICLR 2016.

### RecurrentConv2d, RecurrentResidualBlock

`RecurrentConv2d(channels, kernel_size=3, steps=2)` unrolls `y ← conv(x + y)` `steps` times with one shared conv+BN+ReLU, giving a growing receptive field with constant parameters (Liang & Hu, CVPR 2015). `RecurrentResidualBlock(in_channels, out_channels, steps=2)` is the R2U-Net block: a 1×1 projection, two recurrent convs and a residual add (Alom et al., 2018).

---

## Picking a layer

| Goal | Try |
|---|---|
| Fewer FLOPs | `DepthwiseSeparableConv2d`, `GhostConv2d`, `PartialConv2d`, `OctaveConv2d` |
| Faster inference after training | `RepVGGBlock.reparameterize()`, `CDConv2d.to_conv2d()` |
| More capacity at the same FLOPs | `CondConv2d`, `DynamicConv2d`, `ODConv2d`, `MixtureOfExperts` |
| Large or global receptive field | `LargeKernelConv2d`, `FFC2d`, `GlobalFilter2d`, `AxialAttention2d`, `CrissCrossAttention` |
| Cheap attention add-on | `ECA`, `SEBlock`, `SimAM`, `CoordAttention` |
| Geometric deformation | `DeformConv2d` |
| Edges and texture | `PixelDifferenceConv2d`, `CDConv2d` |
| PDEs and physical fields | `SpectralConv2d`, `FNOBlock2d`, `AFNO2d` |
| Interpretable small models, function fitting | `KAN`, `KANLinear`, `ChebyKANLinear` |
| Video and spatio-temporal data | `ConvLSTM`, `ConvGRU` |
| Graphs and point clouds | `GCNConv`, `GATConv`, `EdgeConv` |
| Long sequences, KV cache memory | `MultiHeadLatentAttention`, `CrossCovarianceAttention`, `ExternalAttention` |
