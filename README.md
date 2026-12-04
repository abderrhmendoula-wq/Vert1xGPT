# Vert1xGPT

A minimal, modern, educational GPT implementation in **pure NumPy** with **Numba acceleration**. Built for learning, research, and rapid prototyping — no PyTorch, no TensorFlow, just NumPy.

## Features

- **Pure NumPy Autograd** — Dynamic computation graph with topological sort and manual backward passes
- **Numba JIT Acceleration** — `@njit` and `@prange` for matrix ops, activations, and attention kernels
- **Modern Transformer Architecture** — Pre-norm, RMSNorm, SwiGLU, RoPE, Grouped Query Attention (GQA)
- **Weight Tying** — Shared input/output embeddings (GPT-style)
- **Residual Weight Scaling** — (2 × n_layers)^(-0.5) for stable deep training
- **KV Cache** — Efficient autoregressive generation
- **Numerically Stable** — Float64 internal precision for gradient checking, adaptive epsilon
- **100% Test Coverage** — 58 tests passing (tensor, attention, layers, transformer)

## Architecture

```
Vert1xGPT
├── Tensor (autograd engine)
├── MultiHeadAttention (GQA + RoPE + KV cache)
├── TransformerBlock (Pre-LN + RMSNorm + SwiGLU)
└── Vert1xGPT (embeddings → blocks → norm → output)
```

## Installation

```bash
pip install -e .
# Or with dev dependencies:
pip install -e .[dev]
# With tokenizer support:
pip install -e .[tokenizer]
```

## Quick Start

```python
import numpy as np
from vert1xgpt import Vert1xGPT, Vert1xGPTConfig, get_preset_config

# Use a preset config
config = get_preset_config("tiny")
config.vocab_size = 10000

# Create model
model = config.create_model()

# Forward pass
input_ids = np.random.randint(0, config.vocab_size, (2, 16)).astype(np.int32)
logits = model(input_ids)  # (batch, seq, vocab)

# With targets (returns loss)
targets = np.random.randint(0, config.vocab_size, (2, 16)).astype(np.int32)
logits, loss = model(input_ids, targets)

# Generate text
model.train_mode = False
prompt = np.array([[1, 2, 3, 4, 5]], dtype=np.int32)
generated = model.generate(prompt, max_new_tokens=50, temperature=0.8, top_k=50)
```

## Preset Configurations

| Preset | Layers | Dim | Heads | Params |
|--------|--------|-----|-------|--------|
| `tiny` | 2 | 128 | 4 | ~1M |
| `small` | 6 | 256 | 8 | ~10M |
| `medium` | 12 | 512 | 8 | ~50M |
| `large` | 24 | 1024 | 16 | ~200M |
| `llama-1b` | 22 | 2048 | 32 | ~1B |
| `llama-3b` | 32 | 3072 | 32 | ~3B |

```python
config = get_preset_config("small")
model = config.create_model()
```

## Core Modules

### `vert1xgpt.Tensor`
Autograd tensor with:
- `__add__`, `__mul__`, `__sub__`, `__truediv__`, `__matmul__`
- `relu()`, `gelu()`, `softmax()`, `log_softmax()`
- `sum()`, `mean()`, `reshape()`, `transpose()`
- `backward()`, `detach()`, `no_grad()` context manager

### `vert1xgpt.MultiHeadAttention`
- Grouped Query Attention (GQA)
- Rotary Positional Embeddings (RoPE)
- KV cache for fast generation
- Dropout support (attn + residual)

### `vert1xgpt.RMSNorm` / `vert1xgpt.SwiGLU` / `vert1xgpt.RoPE`
Modern normalization, activation, and positional encoding layers.

### `vert1xgpt.TransformerBlock`
Pre-norm transformer block with residual scaling.

### `vert1xgpt.Vert1xGPT` / `Vert1xGPTConfig`
Full model with config-driven creation, weight tying, save/load.

## Testing

```bash
pytest tests/ -v
# 58 tests passing in ~10s
```

## Gradient Checking

```python
from vert1xgpt import numerical_gradient, check_gradient

def my_loss(x):
    return (x ** 2).sum()

x = Tensor(np.random.randn(3, 4), requires_grad=True)
y = my_loss(x)
y.backward()

num_grad = numerical_gradient(lambda x: float(np.sum(x**2)), x._data)
check_gradient(x.grad, num_grad)  # Returns True if close
```

## Design Principles

1. **Educational First** — Every component is readable, minimal, and well-tested
2. **No Black Boxes** — All ops implemented from scratch (matmul, softmax, RoPE, etc.)
3. **Numba-Compatible** — Manual loops instead of `np.matmul`/`@` for JIT compilation
4. **Numerically Sound** — Float64 gradients, stable softmax, proper epsilon handling
5. **Modern Defaults** — Pre-norm, RMSNorm, SwiGLU, RoPE, GQA out of the box

## License

MIT License — see [LICENSE](LICENSE) for details.

## Citation

```bibtex
@software{vert1xgpt,
  title = {Vert1xGPT: Pure NumPy GPT Implementation},
  author = {Vert1x},
  year = {2026},
  url = {https://github.com/abderrhmendoula-wq/Vert1xGPT}
}
```