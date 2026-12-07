# Activations

These activations are in `tm.nn`, with pure functions in `tm.nn.functional`. Activations torch already provides (GELU, SiLU, Mish, ...) are not duplicated.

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
