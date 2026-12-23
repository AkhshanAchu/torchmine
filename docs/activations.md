# Activations

These activations are in `tm.nn`, with pure functions in `tm.nn.functional`. Activations torch already provides (GELU, SiLU, Mish, ...) are not duplicated. For full layers (KAN, attention, dynamic convs, ...) see [layers](layers.md).

## Gated FFN blocks: SwiGLU, GeGLU, ReGLU

```python
tm.nn.SwiGLU(dim_in, dim_hidden, dim_out=None, bias=False)
```

These are full feed-forward blocks: `W3( act(x W1) ⊙ (x W2) )`. `W1` and `W2` are fused into one `Linear(dim_in, 2·dim_hidden)`. `dim_out` defaults to `dim_in`. They work on any `(..., dim_in)` input.

| Block | Gate activation |
|---|---|
| `SwiGLU` | SiLU |
| `GeGLU` | GELU |
| `ReGLU` | ReLU |

**When:** transformer MLPs. To keep the parameter count of a standard `4·d` MLP, use `dim_hidden ≈ 8/3 · d`. Shazeer, *GLU Variants Improve Transformer*, 2020.

```python
ffn = tm.nn.SwiGLU(512, 1365)
y = ffn(torch.randn(8, 128, 512))   # (8, 128, 512)
```

Functional gates: `tm.nn.functional.swiglu(a, b)`, `geglu(a, b)`, `reglu(a, b)`.

## SquaredReLU

`relu(x)²`. Used in Primer (So et al., 2021); it trains faster than GELU in some transformer settings.

## StarReLU

`StarReLU(scale=0.8944, bias=-0.4472, learnable=True)` computes `s · relu(x)² + b`. The defaults normalize the output to roughly unit variance for standard-normal inputs. With `learnable=False`, `s` and `b` are buffers instead of parameters. From MetaFormer baselines (Yu et al., 2022).

## Snake

`Snake(channels, alpha=1.0, learnable=True)` computes `x + sin²(αx)/α` with a per-channel α, on inputs shaped `(N, C, ...)`. It is periodic, which suits audio and time series (e.g. the BigVGAN vocoder). Liu et al., *Neural Networks Fail to Learn Periodic Functions and How to Fix It*, NeurIPS 2020.

**Common pitfalls:** Snake expects the channel dim at position 1. For `(N, T, C)` sequences, transpose first.

## Learnable activations

These activations have trainable shape parameters, so the network learns its own nonlinearity. Both start out equal to (or fitted to) a standard activation, so swapping one in does not change the network at initialization.

### SplineActivation

```python
tm.nn.SplineActivation(channels=None, grid_size=8, degree=3, x_range=(-3.0, 3.0), init="silu")
```

Computes `f(x) = base(x) + Σ_j c_j · B_j(x)`: a fixed base function plus a learnable B-spline of degree `degree` on `grid_size` uniform intervals over `x_range`. The coefficients start at zero, so at initialization the layer is *exactly* `base`. Training bends the curve inside `x_range`; outside it (plus `degree` knots of support) the spline vanishes and `f` is the base function again, so extrapolation stays well behaved.

| Parameter | Meaning |
|---|---|
| `channels` | `None` = one curve shared by every element. An int = one curve per channel along dim 1 (`(N, C, ...)` input) |
| `grid_size` | spline intervals. More gives finer shapes (`grid_size + degree` parameters per curve) |
| `degree` | 1 = piecewise linear, 3 = cubic (smooth) |
| `x_range` | where the curve is learnable. Pick it to cover the typical pre-activation range |
| `init` | base function: `"silu"`, `"gelu"`, `"relu"`, `"tanh"`, `"identity"` or `"zero"` (pure spline) |

**Returns:** a tensor with the input's shape and dtype.

```python
act = tm.nn.SplineActivation(64)                  # per-channel, starts as SiLU
y = act(torch.randn(8, 64, 16, 16))
```

**Common warnings:** "built for C channels at dim 1" means the input's dim 1 doesn't match `channels`; for `(N, L, C)` tokens use the shared version (`channels=None`) or transpose. Memory is about `(grid_size + degree)×` the input during the forward pass, so prefer the shared curve or a small grid on large feature maps.

Functional form: `tm.nn.functional.spline_activation(x, coeffs, grid, order, base=None)`.

Related: KAN (`tm.nn.KANLinear`, see [layers](layers.md)) puts a spline like this on every edge instead of every neuron. Bohra et al., *Learning Activation Functions in Deep (Spline) Neural Networks*, 2020.

### RationalActivation

```python
tm.nn.RationalActivation(init="leaky_relu", degrees=(5, 4), channels=None)
```

The safe Padé Activation Unit: `f(x) = (a_0 + a_1 x + … + a_m x^m) / (1 + |b_1||x| + … + |b_n||x|^n)`. The denominator is always ≥ 1, so there are no poles and gradients stay finite. All `a`, `b` are learnable.

| Parameter | Meaning |
|---|---|
| `init` | starting shape. `"relu"`, `"leaky_relu"`, `"gelu"`, `"silu"`, `"tanh"`, `"sigmoid"` use coefficients fitted on [-3, 3] (max error ≈ 3e-3, ≈ 3e-2 for the ReLU kink). `"identity"` works with any `degrees` |
| `degrees` | `(m, n)` numerator/denominator degrees. Fitted inits exist for `(5, 4)` only |
| `channels` | `None` = shared coefficients. An int = per-channel along dim 1 |

**Returns:** a tensor with the input's shape.

```python
act = tm.nn.RationalActivation("gelu")
```

**Common warnings:** outside roughly [-3, 3] the fitted inits behave like a low-degree polynomial ratio rather than the exact target (e.g. ReLU init gives ≈ −0.7 at x = −6). With normalized pre-activations this rarely matters, and training adjusts it. Use a lower learning rate (or a separate param group) for the coefficients if training becomes unstable.

Functional form: `tm.nn.functional.rational(x, numerator, denominator)`. Molina et al., *Padé Activation Units*, ICLR 2020.
