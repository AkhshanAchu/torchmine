# Layers

Research layers as plain `nn.Module` building blocks. Import them from `tm.nn` (they also live in `tm.nn.layers`). They are pure PyTorch: no compiled extensions, they run on CPU, and they work under `torch.autocast`.

**Shapes used on this page**

| Kind | Input shape |
|---|---|
| Vision layers | `(N, C, H, W)` |
| Token layers | `(N, L, D)` |
| Graph layers | node features `(num_nodes, F)` plus `edge_index` `(2, E)` long, rows `[source, target]` |

**Rules shared by every layer**

- `kernel_size` must be odd. Padding is always "same", so stride 1 keeps `H, W` and stride 2 gives `ceil(H/2), ceil(W/2)`.
- Bad arguments or a wrong input shape raise a `ValueError` naming the layer, the expected shape and what you passed.
- No layer modifies its input in place.
- Layers are device-agnostic: move them with `.to("cuda")` / `.to("mps")` like any module. Tensors created inside `forward` take the input's device, and half-precision-sensitive math (FFTs, the rational activation) runs in float32 internally. The test suite compares every layer's GPU output against its CPU output whenever a GPU is present.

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

KAN layers replace "weight matrix + fixed activation" with a learnable 1-D function on every input→output edge.

### KANLinear

```python
tm.nn.KANLinear(in_features, out_features, grid_size=5, spline_order=3, grid_range=(-1, 1),
                base_activation=nn.SiLU, scale_noise=0.1, scale_base=1.0, scale_spline=1.0)
```

Each output is `Σ_i [ w_b · silu(x_i) + w_s · spline(x_i) ]`, where every edge has its own B-spline. It uses the efficient formulation: one matmul over the spline bases plus the base path.

| Parameter | Meaning |
|---|---|
| `grid_size` | Number of spline intervals. More gives finer functions and more parameters (`in · out · (grid_size + spline_order)`). |
| `spline_order` | B-spline degree. 3 = cubic. |
| `grid_range` | Where the splines live. Outside it only the base path is active. |
| `base_activation` | Factory for the residual path, e.g. `nn.SiLU` or `nn.Identity`. |
| `scale_noise` | Std of the initial spline coefficients (divided by `grid_size`). |

**Input → output:** `(..., in_features)` → `(..., out_features)`.

**Extra method:** `regularization_loss(l1=1.0, entropy=1.0)` returns the KAN-paper sparsity penalty. Add a small multiple of it to your loss to prune edges.

```python
kan = tm.nn.KANLinear(16, 8)
y = kan(torch.tanh(x))                    # keep inputs inside grid_range
loss = task_loss + 1e-4 * kan.regularization_loss()
```

**Watch out:** inputs far outside `grid_range` get no spline contribution, so normalize them first (LayerNorm, tanh) or widen the range. Memory is about `(grid_size + spline_order)×` that of a Linear layer's input.

**Paper:** Liu et al., *KAN: Kolmogorov–Arnold Networks*, 2024.

### KAN

```python
tm.nn.KAN(widths, **kan_kwargs)
```

A stack of `KANLinear` layers: `KAN([2, 8, 1])` maps 2 → 8 → 1. The keyword arguments go to every layer.

**Input → output:** `(..., widths[0])` → `(..., widths[-1])`.

**Extra method:** `regularization_loss()` sums the penalty over all layers.

```python
model = tm.nn.KAN([2, 5, 1], grid_size=8)
```

### ChebyKANLinear and LegendreKANLinear

```python
tm.nn.ChebyKANLinear(in_features, out_features, degree=4)
tm.nn.LegendreKANLinear(in_features, out_features, degree=4)
```

Polynomial KAN layers. Inputs are squashed with `tanh` into [-1, 1], expanded into Chebyshev or Legendre polynomials up to `degree`, and mixed with learnable coefficients. They have fewer parameters than the spline version and no grid to tune.

| Parameter | Meaning |
|---|---|
| `degree` | Highest polynomial degree. 3–6 is typical. |

**Input → output:** `(..., in_features)` → `(..., out_features)`.

**Watch out:** high degrees (> 8) oscillate. Very large inputs saturate in `tanh`, so put a norm layer before these.

**Paper:** SS et al., *Chebyshev Polynomial-Based Kolmogorov–Arnold Networks*, 2024.

### WavKANLinear

```python
tm.nn.WavKANLinear(in_features, out_features, wavelet="mexican_hat")
```

Each edge is a wavelet with a learnable scale and shift, plus a SiLU base path. Wavelets are good at sharp, localized features.

| Parameter | Meaning |
|---|---|
| `wavelet` | `"mexican_hat"`, `"morlet"` or `"dog"`. |

**Input → output:** `(..., in_features)` → `(..., out_features)`.

**Watch out:** memory is `N × out × in`, so keep layers narrow.

**Paper:** Bozorgasl & Chen, *Wav-KAN: Wavelet Kolmogorov–Arnold Networks*, 2024.

---

## Efficient convolutions

### DepthwiseSeparableConv2d

```python
tm.nn.DepthwiseSeparableConv2d(in_channels, out_channels, kernel_size=3, stride=1, dilation=1,
                               bias=True)
```

A depthwise `k×k` conv followed by a pointwise `1×1` conv. It costs a fraction of a full conv (about `1/out + 1/k²`).

**Input → output:** `(N, in, H, W)` → `(N, out, H/stride, W/stride)`.

```python
conv = tm.nn.DepthwiseSeparableConv2d(32, 64, stride=2)
```

**Paper:** Chollet, *Xception*, CVPR 2017.

### GhostConv2d

```python
tm.nn.GhostConv2d(in_channels, out_channels, kernel_size=1, ratio=2, dw_size=3, stride=1,
                  relu=True)
```

A normal conv makes a few feature maps, and cheap depthwise convs generate the rest ("ghost" maps). Each part has BatchNorm, plus ReLU when `relu=True`.

| Parameter | Meaning |
|---|---|
| `ratio` | `out_channels / ratio` maps come from the normal conv; the rest are cheap. Must be ≥ 2. |
| `dw_size` | Kernel size of the cheap depthwise conv. |

**Input → output:** `(N, in, H, W)` → `(N, out, H/stride, W/stride)`.

**Paper:** Han et al., *GhostNet*, CVPR 2020.

### PartialConv2d

```python
tm.nn.PartialConv2d(channels, n_div=4, kernel_size=3)
```

Convolves only the first `channels // n_div` channels; the rest pass through unchanged. Follow it with a 1×1 conv to mix channels.

**Input → output:** `(N, C, H, W)` → `(N, C, H, W)`.

**Watch out:** this is FasterNet's PConv, not the inpainting "partial convolution" that uses masks.

**Paper:** Chen et al., *Run, Don't Walk*, CVPR 2023.

### MixConv2d

```python
tm.nn.MixConv2d(channels, kernel_sizes=(3, 5, 7), stride=1)
```

A depthwise conv with channels split across several kernel sizes, so one layer sees several receptive fields.

**Input → output:** `(N, C, H, W)` → `(N, C, H/stride, W/stride)`.

**Paper:** Tan & Le, *MixConv*, BMVC 2019.

### LargeKernelConv2d

```python
tm.nn.LargeKernelConv2d(channels, kernel_size=21, dilation=3, attention=True)
```

Approximates a huge depthwise kernel cheaply: a small depthwise conv, then a dilated depthwise conv, then a 1×1 conv.

| Parameter | Meaning |
|---|---|
| `kernel_size` | Effective kernel size to approximate. |
| `attention` | `True` returns `x · result` (VAN's Large Kernel Attention); `False` returns the conv output. |

**Input → output:** `(N, C, H, W)` → `(N, C, H, W)`.

**Paper:** Guo et al., *Visual Attention Network*, 2022.

### OctaveConv2d

```python
tm.nn.OctaveConv2d(in_channels, out_channels, kernel_size=3, alpha_in=0.5, alpha_out=0.5,
                   stride=1, bias=False)
```

Splits features into a high-frequency part at full resolution and a low-frequency part at half resolution, with paths between them.

| Parameter | Meaning |
|---|---|
| `alpha_in` | Fraction of input channels that are low-frequency. Use `0` for the first layer. |
| `alpha_out` | Fraction of output channels that are low-frequency. Use `0` for the last layer. |

**Input → output:** a tensor when `alpha_in=0`, otherwise a `(high, low)` tuple. Returns a tensor when `alpha_out=0`, otherwise a tuple.

```python
first = tm.nn.OctaveConv2d(3, 32, alpha_in=0.0)
mid = tm.nn.OctaveConv2d(32, 32)
last = tm.nn.OctaveConv2d(32, 64, alpha_out=0.0)
y = last(mid(first(x)))
```

**Watch out:** "expects a (high, low) tuple" means you passed a tensor to a layer with `alpha_in > 0`. Inputs need `H, W ≥ 2`.

**Paper:** Chen et al., *Drop an Octave*, ICCV 2019.

### WSConv2d

```python
tm.nn.WSConv2d(in_channels, out_channels, kernel_size, ..., eps=1e-5)
```

An `nn.Conv2d` (same arguments) whose weights are standardized to zero mean and unit variance per filter on every forward. `standardized_weight()` returns the weight actually used.

**Input → output:** same as `nn.Conv2d`.

**Watch out:** pair it with GroupNorm or LayerNorm, not BatchNorm.

**Paper:** Qiao et al., *Weight Standardization*, 2019.

---

## Difference and reparameterizable convolutions

These are mathematically a plain conv with a transformed kernel. `effective_weight()` returns that kernel, and `to_conv2d()` returns an equivalent `nn.Conv2d` for deployment.

### CDConv2d

```python
tm.nn.CDConv2d(in_channels, out_channels, kernel_size=3, stride=1, dilation=1, groups=1,
               bias=False, theta=0.7)
```

Central difference conv: it mixes a normal conv with "each pixel minus the center pixel", which captures fine texture and is robust to lighting changes.

| Parameter | Meaning |
|---|---|
| `theta` | 0 = plain conv, 1 = pure difference. 0.7 is the paper default. |

**Input → output:** `(N, in, H, W)` → `(N, out, H/stride, W/stride)`.

```python
conv = tm.nn.CDConv2d(3, 16)
deploy = conv.to_conv2d()                 # identical plain nn.Conv2d
```

**Paper:** Yu et al., *Central Difference Convolutional Networks*, CVPR 2020.

### PixelDifferenceConv2d

```python
tm.nn.PixelDifferenceConv2d(in_channels, out_channels, mode="cd", stride=1, dilation=1,
                            groups=1, bias=False)
```

A 3×3 conv over pixel differences, used for edge detection.

| `mode` | Meaning |
|---|---|
| `"cv"` | Vanilla conv. |
| `"cd"` | Central difference (each pixel minus the center). |
| `"ad"` | Angular difference (each pixel minus its clockwise neighbor). |
| `"rd"` | Radial difference (outer ring minus inner ring; effective kernel is 5×5). |

**Input → output:** `(N, in, H, W)` → `(N, out, H/stride, W/stride)`.

**Paper:** Su et al., *Pixel Difference Networks*, ICCV 2021.

### RepVGGBlock

```python
tm.nn.RepVGGBlock(in_channels, out_channels, stride=1, groups=1, act=True)
```

Trains as three branches (3×3 conv+BN, 1×1 conv+BN, identity BN), summed and then passed through ReLU. After training, `reparameterize()` merges them into one 3×3 conv, which gives the same output and runs faster.

| Parameter | Meaning |
|---|---|
| `act` | Apply ReLU after the sum. |

**Input → output:** `(N, in, H, W)` → `(N, out, H/stride, W/stride)`.

**Extra methods:** `reparameterize()` fuses in place and returns the block. `fused_kernel()` returns the fused `(weight, bias)`. `deployed` is `True` once fused.

```python
model.eval()
for m in model.modules():
    if isinstance(m, tm.nn.RepVGGBlock):
        m.reparameterize()
```

**Watch out:** fuse only in eval mode. A fused block has different `state_dict` keys, so save your training checkpoint first.

**Paper:** Ding et al., *RepVGG*, CVPR 2021.

---

## Dynamic convolutions

### DeformConv2d

```python
tm.nn.DeformConv2d(in_channels, out_channels, kernel_size=3, stride=1, dilation=1, groups=1,
                   offset_groups=1, modulated=True, bias=True)
```

A conv whose sampling points move per pixel by learned offsets, so it can follow object shapes. Training starts as a plain conv (the offsets start at zero). It needs no compiled ops, and its output matches `torchvision.ops.deform_conv2d`.

| Parameter | Meaning |
|---|---|
| `modulated` | `True` = DCNv2: also learns a 0–1 weight per sampling point. `False` = DCNv1. |
| `offset_groups` | Channel groups that get separate offsets. |

**Input → output:** `(N, in, H, W)` → `(N, out, H/stride, W/stride)`.

**Functional form:** `tm.nn.deform_conv2d(x, offset, weight, bias=None, stride=1, padding=0, dilation=1, mask=None)`, with torchvision's offset layout.

**Watch out:** memory is `k²×` the input. On CUDA, torchvision's kernel is faster.

**Paper:** Dai et al., *Deformable ConvNets*, ICCV 2017; Zhu et al., *DCNv2*, CVPR 2019.

### DynamicSnakeConv2d

```python
tm.nn.DynamicSnakeConv2d(in_channels, out_channels, kernel_size=9, morph="x", extend_scope=1.0,
                         bias=True)
```

A 1-D kernel whose taps form a chain that can bend, so it can follow thin, curvy structures like vessels, roads, cracks and cell boundaries. Each tap's sideways shift is the running sum of the learned offsets from the center outward, so the kernel stays one connected "snake" instead of scattering like a deformable conv. Offsets start at zero, so training begins as a plain straight kernel.

| Parameter | Meaning |
|---|---|
| `kernel_size` | Number of taps in the snake (odd, ≥ 3). The paper uses 9. |
| `morph` | `"x"`: the chain runs horizontally and bends up and down. `"y"`: it runs vertically and bends left and right. |
| `extend_scope` | Maximum shift per tap in pixels (offsets pass through `tanh`, then are scaled by this). |

**Input → output:** `(N, in, H, W)` → `(N, out, H, W)`.

**Extra method:** `offsets(x)` returns the cumulative per-tap shifts `(N, kernel_size, H, W)`, useful for visualizing how the snake bends.

```python
seg = torch.nn.Sequential(
    tm.nn.DynamicSnakeConv2d(1, 16, morph="x"),
    torch.nn.GroupNorm(4, 16),
    torch.nn.ReLU(),
)
```

**Watch out:** memory is `kernel_size×` the input (all taps are sampled), and the layer has no norm or activation inside, so add your own. With zero offsets it equals a plain `1×K` (`"x"`) or `K×1` (`"y"`) conv; this is tested, along with an exact check of the bending.

**Paper:** Qi et al., *Dynamic Snake Convolution based on Topological Geometric Constraints for Tubular Structure Segmentation*, ICCV 2023.

### DynamicSnakeBlock

```python
tm.nn.DynamicSnakeBlock(in_channels, out_channels, kernel_size=9, extend_scope=1.0)
```

The DSCNet building block: a standard 3×3 conv, a horizontal snake and a vertical snake run in parallel. Their outputs are concatenated, then fused by a 1×1 conv, GroupNorm and ReLU. Use it as a drop-in replacement for the double-conv blocks in a U-Net when segmenting tubular structures.

**Input → output:** `(N, in, H, W)` → `(N, out, H, W)`.

```python
encoder_stage = tm.nn.DynamicSnakeBlock(32, 64)
```

### CondConv2d

```python
tm.nn.CondConv2d(in_channels, out_channels, kernel_size=3, num_experts=4, stride=1,
                 dilation=1, groups=1, bias=True, dropout=0.0)
```

Each sample gets its own kernel: a mix of `num_experts` kernels, weighted by sigmoid scores computed from the input. This adds capacity at nearly the same compute.

**Input → output:** `(N, in, H, W)` → `(N, out, H/stride, W/stride)`.

**Extra method:** `routing(x)` returns the expert weights `(N, num_experts)`.

**Paper:** Yang et al., *CondConv*, NeurIPS 2019.

### DynamicConv2d

```python
tm.nn.DynamicConv2d(in_channels, out_channels, kernel_size=3, num_experts=4, stride=1,
                    dilation=1, groups=1, bias=True, reduction=4, temperature=30.0)
```

Like CondConv, but the expert weights come from a softmax and sum to 1. The high starting temperature mixes the experts evenly early in training.

**Input → output:** `(N, in, H, W)` → `(N, out, H/stride, W/stride)`.

**Paper:** Chen et al., *Dynamic Convolution*, CVPR 2020.

### ODConv2d

```python
tm.nn.ODConv2d(in_channels, out_channels, kernel_size=3, num_experts=4, stride=1, dilation=1,
               groups=1, reduction=0.0625, min_hidden=16, temperature=1.0)
```

The most flexible dynamic conv: four attentions (spatial, input channel, output channel and expert) reshape the kernel per sample.

**Input → output:** `(N, in, H, W)` → `(N, out, H/stride, W/stride)`.

**Extra method:** `attentions(x)` returns the four attention tensors as a dict.

**Watch out (all three):** memory grows with `batch × out × in × k²`.

**Paper:** Li et al., *Omni-Dimensional Dynamic Convolution*, ICLR 2022.

### Involution2d

```python
tm.nn.Involution2d(channels, kernel_size=7, stride=1, group_channels=16, reduction=4)
```

The opposite of convolution: each pixel generates its own kernel from its features, and that kernel is shared across a group of channels.

| Parameter | Meaning |
|---|---|
| `group_channels` | Channels sharing one generated kernel. Must divide `channels`. |

**Input → output:** `(N, C, H, W)` → `(N, C, ceil(H/stride), ceil(W/stride))`.

**Paper:** Li et al., *Involution*, CVPR 2021.

---

## Attention gates

These keep the input shape and reweight it. They are cheap to drop after any conv block.

### SEBlock

```python
tm.nn.SEBlock(channels, reduction=16, min_hidden=8)
```

Squeeze-and-excitation: global average pool → small MLP → sigmoid → scale each channel.

**Input → output:** `(N, C, ...)` → same shape. It works on 3-D, 4-D and 5-D inputs.

```python
feat = tm.nn.SEBlock(256)(feat)
```

**Paper:** Hu et al., *Squeeze-and-Excitation Networks*, CVPR 2018.

### ECA

```python
tm.nn.ECA(channels, kernel_size=None, gamma=2, b=1)
```

Efficient channel attention: a 1-D conv across pooled channels instead of an MLP, with only a handful of parameters. `kernel_size=None` picks it from the channel count.

**Input → output:** `(N, C, ...)` → same shape.

**Paper:** Wang et al., *ECA-Net*, CVPR 2020.

### CoordAttention

```python
tm.nn.CoordAttention(channels, reduction=32, min_hidden=8)
```

Pools along height and along width separately, so the gate knows *where* features are as well as *which* channels matter.

**Input → output:** `(N, C, H, W)` → same shape.

**Paper:** Hou et al., *Coordinate Attention*, CVPR 2021.

### SimAM

```python
tm.nn.SimAM(e_lambda=1e-4)
```

A parameter-free gate on every element, derived from an energy function.

**Input → output:** `(N, C, H, W)` → same shape.

**Paper:** Yang et al., *SimAM*, ICML 2021.

### TripletAttention

```python
tm.nn.TripletAttention(kernel_size=7, spatial=True)
```

Gates the (C, W), (H, C) and (H, W) planes by rotating the tensor, then averages the three results.

**Input → output:** `(N, C, H, W)` → same shape.

**Paper:** Misra et al., *Rotate to Attend*, WACV 2021.

### PolarizedSelfAttention

```python
tm.nn.PolarizedSelfAttention(channels, mode="parallel")
```

A channel-only branch and a spatial-only branch, combined in `"parallel"` or `"sequential"` mode. `channel_gate(x)` and `spatial_gate(x)` are available separately.

**Input → output:** `(N, C, H, W)` → same shape.

**Paper:** Liu et al., *Polarized Self-Attention*, 2021.

### GlobalContextBlock

```python
tm.nn.GlobalContextBlock(channels, reduction=16)
```

Pools one global context vector with attention and adds it to every position.

**Input → output:** `(N, C, H, W)` → same shape.

**Watch out (all gates):** stacking many gates without residual connections shrinks activations.

**Paper:** Cao et al., *GCNet*, ICCVW 2019.

---

## Attention and token mixing

### NeighborhoodAttention2d

```python
tm.nn.NeighborhoodAttention2d(channels, heads=4, kernel_size=7, qkv_bias=True)
```

Each pixel attends to its `k×k` nearest neighbors, with a learnable relative position bias. Windows shift at borders, so every pixel sees exactly `k²` neighbors.

**Input → output:** `(N, C, H, W)` → same shape.

**Watch out:** needs `H, W ≥ kernel_size`. Memory is `N·H·W·k²·d`; for large maps use NATTEN.

**Paper:** Hassani et al., *Neighborhood Attention Transformer*, CVPR 2023.

### AxialAttention2d

```python
tm.nn.AxialAttention2d(channels, heads=4, dropout=0.0)
```

Self-attention along the height, then along the width: a global receptive field at a fraction of the cost.

**Input → output:** `(N, C, H, W)` → same shape. There is no residual inside.

**Paper:** Ho et al., *Axial Attention*, 2019.

### CrissCrossAttention

```python
tm.nn.CrissCrossAttention(channels, reduction=8)
```

Each pixel attends to its whole row and column. Apply it twice to connect every pixel. A learnable scale starts at 0, so the block starts as the identity.

**Input → output:** `(N, C, H, W)` → same shape.

**Paper:** Huang et al., *CCNet*, ICCV 2019.

### FocalModulation

```python
tm.nn.FocalModulation(channels, focal_level=2, focal_window=3, focal_factor=2, dropout=0.0)
```

Replaces self-attention: it gathers context at several scales with depthwise convs and uses it to modulate each pixel.

**Input → output:** `(N, C, H, W)` → same shape.

**Paper:** Yang et al., *Focal Modulation Networks*, NeurIPS 2022.

### CrossCovarianceAttention

```python
tm.nn.CrossCovarianceAttention(dim, heads=8, qkv_bias=False)
```

Attention between feature channels instead of between tokens, so the cost grows linearly with sequence length.

**Input → output:** `(N, L, D)` → same shape.

**Paper:** El-Nouby et al., *XCiT*, NeurIPS 2021.

### ExternalAttention

```python
tm.nn.ExternalAttention(dim, memory=64)
```

Attention against two small learnable memory matrices shared across the dataset. Linear in sequence length.

**Input → output:** `(N, L, D)` → same shape.

**Paper:** Guo et al., *External Attention*, 2021.

### MultiHeadLatentAttention

```python
tm.nn.MultiHeadLatentAttention(dim, heads=8, kv_latent_dim=None, q_latent_dim=None,
                               causal=False, dropout=0.0)
```

Keys and values are rebuilt from one small shared latent vector per token, so an inference cache stores far less (DeepSeek-V2's MLA).

| Parameter | Meaning |
|---|---|
| `kv_latent_dim` | Size of the cached latent. Default `dim // 4`. |
| `q_latent_dim` | Optionally low-rank the query too. |
| `causal` | Mask future tokens. |

**Input → output:** `(N, L, D)` → same shape. Call it as `forward(x, attn_mask=None, latent_cache=None)`.

**Extra method:** `latent(x)` returns the latent to cache.

```python
mla = tm.nn.MultiHeadLatentAttention(256, heads=8, causal=True)
cache = mla.latent(prefix)
next_out = mla(new_tokens, latent_cache=cache)
```

**Watch out:** there is no built-in RoPE, so add positional information yourself.

**Paper:** DeepSeek-AI, *DeepSeek-V2*, 2024.

### MixerBlock

```python
tm.nn.MixerBlock(num_tokens, dim, token_hidden=None, channel_hidden=None, dropout=0.0)
```

An MLP across tokens, then an MLP across channels, each with pre-norm and a residual.

**Input → output:** `(N, L, D)` → same shape. `L` must equal `num_tokens`.

**Paper:** Tolstikhin et al., *MLP-Mixer*, NeurIPS 2021.

### GMLPBlock and SpatialGatingUnit

```python
tm.nn.GMLPBlock(dim, num_tokens, hidden=None, causal=False)
tm.nn.SpatialGatingUnit(dim, num_tokens, causal=False)
```

gMLP: half the channels gate the other half through a linear map across tokens. `GMLPBlock` is the full residual block; `SpatialGatingUnit` is the gate alone.

**Input → output:** `GMLPBlock`: `(N, L, D)` → same shape. `SpatialGatingUnit`: `(N, L, dim)` → `(N, L, dim/2)`.

**Paper:** Liu et al., *Pay Attention to MLPs*, NeurIPS 2021.

### MixtureOfExperts

```python
tm.nn.MixtureOfExperts(dim, num_experts=8, top_k=2, hidden=None, expert=None, noise_std=0.0)
```

A router sends each token to its `top_k` best experts and combines their outputs.

| Parameter | Meaning |
|---|---|
| `top_k` | Experts used per token. |
| `hidden` | Expert MLP width. Default `4 · dim`. |
| `expert` | `lambda dim, hidden: nn.Module` to use your own expert. |
| `noise_std` | Router noise during training (helps exploration). |

**Input → output:** `(..., dim)` → same shape.

**After every forward:** `moe.aux_loss` holds the load-balancing loss (1.0 when balanced), and `moe.last_load` holds each expert's share of tokens.

```python
moe = tm.nn.MixtureOfExperts(512, num_experts=8, top_k=2)
y = moe(x)
loss = task_loss + 0.01 * moe.aux_loss
```

**Watch out:** without `aux_loss`, routing usually collapses onto a few experts.

**Paper:** Shazeer et al., 2017; Fedus et al., *Switch Transformers*, 2022.

---

## Fourier layers

FFTs run in float32 internally, so these work under autocast. Complex weights are stored as real tensors, so any optimizer and checkpointing works unchanged.

### SpectralConv1d and SpectralConv2d

```python
tm.nn.SpectralConv1d(in_channels, out_channels, modes)
tm.nn.SpectralConv2d(in_channels, out_channels, modes1, modes2)
```

The Fourier Neural Operator layer: an FFT, a learned channel mix on the lowest frequencies, then an inverse FFT. The same layer works at any input resolution.

| Parameter | Meaning |
|---|---|
| `modes` / `modes1, modes2` | How many low frequencies to keep. Higher frequencies are dropped. |

**Input → output:** `(N, in, L)` → `(N, out, L)`, or `(N, in, H, W)` → `(N, out, H, W)`.

**Watch out:** it is a low-pass layer, so pair it with a pointwise path (see `FNOBlock2d`).

**Paper:** Li et al., *Fourier Neural Operator*, ICLR 2021.

### FNOBlock2d

```python
tm.nn.FNOBlock2d(channels, modes1, modes2, activation=nn.GELU)
```

One full FNO layer: `activation(SpectralConv2d(x) + Conv1x1(x))`. Stack about 4 of them for a complete FNO.

**Input → output:** `(N, C, H, W)` → same shape.

### AFNO2d

```python
tm.nn.AFNO2d(channels, num_blocks=8, sparsity_threshold=0.01, hard_thresholding_fraction=1.0,
             hidden_factor=1)
```

A token mixer that runs a small block-diagonal MLP in Fourier space. The input is added back inside the layer.

**Input → output:** `(N, C, H, W)` → same shape.

**Paper:** Guibas et al., *Adaptive Fourier Neural Operators*, ICLR 2022.

### GlobalFilter2d

```python
tm.nn.GlobalFilter2d(channels, height, width)
```

Multiplies the image spectrum by a learnable filter: a global conv in `O(HW log HW)`.

**Input → output:** `(N, C, height, width)` → same shape. The size is fixed at construction.

**Paper:** Rao et al., *Global Filter Networks*, NeurIPS 2021.

### FFC2d and FourierUnit

```python
tm.nn.FFC2d(in_channels, out_channels, kernel_size=3, ratio_in=0.5, ratio_out=0.5, stride=1,
            bias=False)
tm.nn.FourierUnit(in_channels, out_channels)
```

Fast Fourier Convolution: a local conv branch and a global Fourier branch that exchange information. `FourierUnit` is the global part alone.

| Parameter | Meaning |
|---|---|
| `ratio_in` / `ratio_out` | Fraction of channels in the global branch. |

**Input → output:** like `OctaveConv2d`: a tensor when `ratio_in=0`, otherwise a `(local, global)` tuple; returns a tensor when `ratio_out=0`.

**Paper:** Chi et al., *Fast Fourier Convolution*, NeurIPS 2020.

---

## Graph layers

Pure torch, no PyTorch Geometric needed. Messages flow from `edge_index[0]` (source) to `edge_index[1]` (target).

### GCNConv

```python
tm.nn.GCNConv(in_features, out_features, self_loops=True, bias=True)
```

The classic graph convolution with symmetric degree normalization.

**Input → output:** `forward(x, edge_index, edge_weight=None)`: `(num_nodes, in)` → `(num_nodes, out)`.

```python
gcn = tm.nn.GCNConv(16, 32)
h = gcn(x, edge_index)
```

**Paper:** Kipf & Welling, *GCN*, ICLR 2017.

### GATConv

```python
tm.nn.GATConv(in_features, out_features, heads=1, concat=True, negative_slope=0.2,
              dropout=0.0, self_loops=True, bias=True)
```

Each node takes an attention-weighted sum over its neighbors.

| Parameter | Meaning |
|---|---|
| `heads` | Number of attention heads. |
| `concat` | `True` concatenates heads (`heads · out`); `False` averages them (`out`). |

**Input → output:** `forward(x, edge_index, return_attention=False)`: `(num_nodes, in)` → `(num_nodes, heads·out)` or `(num_nodes, out)`. With `return_attention=True` it also returns the per-edge attention.

**Paper:** Veličković et al., *GAT*, ICLR 2018.

### EdgeConv

```python
tm.nn.EdgeConv(in_channels, out_channels, k=20)
```

For point clouds. It rebuilds a k-nearest-neighbor graph from the current features in every layer and takes the max over neighbors.

**Input → output:** `(B, C, N)` points → `(B, out, N)`.

**Watch out:** it builds an `N×N` distance matrix, so use it for up to a few thousand points.

**Paper:** Wang et al., *Dynamic Graph CNN*, TOG 2019.

---

## Recurrent layers

### ConvLSTM

```python
tm.nn.ConvLSTM(in_channels, hidden_channels, kernel_size=3, num_layers=1, batch_first=True)
```

An LSTM whose gates are convolutions, for video and spatio-temporal data. It mirrors `nn.LSTM`.

| Parameter | Meaning |
|---|---|
| `num_layers` | Stacked layers. |
| `batch_first` | `True`: input `(N, T, C, H, W)`. `False`: `(T, N, C, H, W)`. |

**Input → output:** returns `(outputs, (h_n, c_n))`.

| Return | Shape |
|---|---|
| `outputs` | `(N, T, hidden, H, W)`, from the last layer |
| `h_n`, `c_n` | `(num_layers, N, hidden, H, W)` |

```python
rnn = tm.nn.ConvLSTM(3, 16, num_layers=2)
out, (h, c) = rnn(video)                  # video: (N, T, 3, H, W)
out2, state = rnn(next_clip, (h, c))      # continue the sequence
```

**Paper:** Shi et al., *Convolutional LSTM Network*, NeurIPS 2015.

### ConvLSTMCell

```python
tm.nn.ConvLSTMCell(in_channels, hidden_channels, kernel_size=3, bias=True)
```

One time step. Call it as `cell(x, state=None) -> (h, c)`.

**Input → output:** `(N, in, H, W)` → `h, c` each `(N, hidden, H, W)`.

### ConvGRU and ConvGRUCell

```python
tm.nn.ConvGRU(in_channels, hidden_channels, kernel_size=3, num_layers=1, batch_first=True)
tm.nn.ConvGRUCell(in_channels, hidden_channels, kernel_size=3, bias=True)
```

The GRU version, with the same API as ConvLSTM.

**Input → output:** `ConvGRU` returns `(outputs, h_n)`. The cell returns the new `h`.

**Paper:** Ballas et al., ICLR 2016.

### RecurrentConv2d

```python
tm.nn.RecurrentConv2d(channels, kernel_size=3, steps=2)
```

Applies one shared conv+BN+ReLU repeatedly (`y = conv(x + y)`, `steps` times): a bigger receptive field with no extra parameters.

**Input → output:** `(N, C, H, W)` → same shape.

**Paper:** Liang & Hu, CVPR 2015.

### RecurrentResidualBlock

```python
tm.nn.RecurrentResidualBlock(in_channels, out_channels, steps=2)
```

The R2U-Net block: a 1×1 projection, two `RecurrentConv2d` layers and a residual add.

**Input → output:** `(N, in, H, W)` → `(N, out, H, W)`.

**Paper:** Alom et al., *R2U-Net*, 2018.

---

## Picking a layer

| Goal | Try |
|---|---|
| Fewer FLOPs | `DepthwiseSeparableConv2d`, `GhostConv2d`, `PartialConv2d`, `OctaveConv2d` |
| Faster inference after training | `RepVGGBlock.reparameterize()`, `CDConv2d.to_conv2d()` |
| More capacity, same compute | `CondConv2d`, `DynamicConv2d`, `ODConv2d`, `MixtureOfExperts` |
| Large or global receptive field | `LargeKernelConv2d`, `FFC2d`, `GlobalFilter2d`, `AxialAttention2d` |
| Cheap attention add-on | `ECA`, `SEBlock`, `SimAM`, `CoordAttention` |
| Shapes that bend or deform | `DeformConv2d` |
| Thin curvy structures (vessels, roads, cracks) | `DynamicSnakeConv2d`, `DynamicSnakeBlock` |
| Edges and texture | `PixelDifferenceConv2d`, `CDConv2d` |
| PDEs and physical fields | `SpectralConv2d`, `FNOBlock2d`, `AFNO2d` |
| Small interpretable models | `KAN`, `KANLinear`, `ChebyKANLinear` |
| Video | `ConvLSTM`, `ConvGRU` |
| Graphs and point clouds | `GCNConv`, `GATConv`, `EdgeConv` |
| Long sequences, small KV cache | `MultiHeadLatentAttention`, `CrossCovarianceAttention` |
