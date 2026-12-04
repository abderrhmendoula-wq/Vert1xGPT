"""
Core neural network layers for Vert1xGPT.

Implements modern transformer building blocks:
- RMSNorm: Root Mean Square Layer Normalization
- SwiGLU: Swish-Gated Linear Unit (used in LLaMA, PaLM)
- RoPE: Rotary Positional Embedding
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from numba import njit, prange
from numba.typed import List as NumbaList

from .tensor import Tensor


# =============================================================================
# Numba-accelerated layer operations
# =============================================================================

@njit(cache=True, fastmath=True)
def _rms_norm_forward(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """RMSNorm forward pass - manual implementation to avoid Numba axis/keepdims limitations."""
    # x shape: (..., dim)
    shape = x.shape
    dim = shape[-1]

    # Compute mean(x^2) along last dimension manually
    # Reshape to (N, dim) where N = product of all other dims
    x_flat = x.reshape(-1, dim)
    n_rows = x_flat.shape[0]

    # Compute RMS for each row
    rms = np.empty(n_rows, dtype=x.dtype)
    for i in range(n_rows):
        row_sum = 0.0
        for j in range(dim):
            val = x_flat[i, j]
            row_sum += val * val
        rms[i] = np.sqrt(row_sum / dim + eps)

    # Normalize and apply weight
    result = np.empty_like(x_flat)
    for i in range(n_rows):
        for j in range(dim):
            result[i, j] = (x_flat[i, j] / rms[i]) * weight[j]

    return result.reshape(shape)


@njit(cache=True, fastmath=True, parallel=True)
def _rms_norm_backward(x: np.ndarray, weight: np.ndarray, grad_out: np.ndarray, eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """RMSNorm backward pass - manual implementation."""
    shape = x.shape
    dim = shape[-1]

    # Compute total elements / dim = N
    total_elements = 1
    for s in shape:
        total_elements *= s
    n_rows = total_elements // dim

    # Flatten manually using ravel which is supported
    x_flat = x.ravel().reshape(n_rows, dim)
    grad_out_flat = grad_out.ravel().reshape(n_rows, dim)

    # Compute RMS and normalized x
    rms = np.empty(n_rows, dtype=x.dtype)
    x_normalized = np.empty_like(x_flat)
    for i in range(n_rows):
        row_sum = 0.0
        for j in range(dim):
            val = x_flat[i, j]
            row_sum += val * val
        rms[i] = np.sqrt(row_sum / dim + eps)
        for j in range(dim):
            x_normalized[i, j] = x_flat[i, j] / rms[i]

    # grad_weight = sum(grad_out * x_normalized) over all but last dim
    grad_weight = np.zeros(dim, dtype=weight.dtype)
    for i in range(n_rows):
        for j in range(dim):
            grad_weight[j] += grad_out_flat[i, j] * x_normalized[i, j]

    # grad_x_normalized = grad_out * weight
    grad_x_normalized = np.empty_like(x_normalized)
    for i in range(n_rows):
        for j in range(dim):
            grad_x_normalized[i, j] = grad_out_flat[i, j] * weight[j]

    # mean_term = mean(grad_x_normalized * x_normalized) over last dim
    mean_term = np.empty(n_rows, dtype=x.dtype)
    for i in range(n_rows):
        term_sum = 0.0
        for j in range(dim):
            term_sum += grad_x_normalized[i, j] * x_normalized[i, j]
        mean_term[i] = term_sum / dim

    # grad_x = (grad_x_normalized - x_normalized * mean_term) / rms
    grad_x_flat = np.empty_like(x_normalized)
    for i in range(n_rows):
        for j in range(dim):
            grad_x_flat[i, j] = (grad_x_normalized[i, j] - x_normalized[i, j] * mean_term[i]) / rms[i]

    grad_x = grad_x_flat.reshape(shape)
    return grad_x, grad_weight


@njit(cache=True, fastmath=True)
def _swiglu_forward(x: np.ndarray, gate_weight: np.ndarray, up_weight: np.ndarray, down_weight: np.ndarray) -> np.ndarray:
    """SwiGLU forward: down(silu(x @ gate_weight) * (x @ up_weight)) - manual matmul for Numba."""
    # x: (..., dim), gate_weight: (dim, hidden), up_weight: (dim, hidden), down_weight: (hidden, dim)
    shape = x.shape
    dim = shape[-1]
    hidden = gate_weight.shape[1]

    # Compute total elements / dim = N
    total_elements = 1
    for s in shape:
        total_elements *= s
    n_rows = total_elements // dim

    # Flatten manually using ravel which is supported
    x_flat = x.ravel().reshape(n_rows, dim)

    # gate = x @ gate_weight
    gate = np.empty((n_rows, hidden), dtype=x.dtype)
    for i in range(n_rows):
        for j in range(hidden):
            val = 0.0
            for k in range(dim):
                val += x_flat[i, k] * gate_weight[k, j]
            gate[i, j] = val

    # up = x @ up_weight
    up = np.empty((n_rows, hidden), dtype=x.dtype)
    for i in range(n_rows):
        for j in range(hidden):
            val = 0.0
            for k in range(dim):
                val += x_flat[i, k] * up_weight[k, j]
            up[i, j] = val

    # silu_gate = gate / (1 + exp(-gate))
    silu_gate = np.empty_like(gate)
    for i in range(n_rows):
        for j in range(hidden):
            g = gate[i, j]
            silu_gate[i, j] = g / (1.0 + np.exp(-g))

    # hidden = silu_gate * up
    hidden_act = silu_gate * up

    # out = hidden_act @ down_weight
    out = np.empty((n_rows, dim), dtype=x.dtype)
    for i in range(n_rows):
        for j in range(dim):
            val = 0.0
            for k in range(hidden):
                val += hidden_act[i, k] * down_weight[k, j]
            out[i, j] = val

    return out.reshape(shape[:-1] + (dim,))


@njit(cache=True, fastmath=True, parallel=True)
def _swiglu_backward(x: np.ndarray, gate_weight: np.ndarray, up_weight: np.ndarray, down_weight: np.ndarray, grad_out: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """SwiGLU backward pass - manual matmul for Numba (no bias)."""
    shape = x.shape
    dim = shape[-1]
    hidden = gate_weight.shape[1]

    # Compute total elements / dim = N
    total_elements = 1
    for s in shape:
        total_elements *= s
    n_rows = total_elements // dim

    # Flatten manually using ravel which is supported
    x_flat = x.ravel().reshape(n_rows, dim)
    grad_out_flat = grad_out.ravel().reshape(n_rows, dim)

    # Forward intermediates
    gate_pre = np.empty((n_rows, hidden), dtype=x.dtype)
    up_pre = np.empty((n_rows, hidden), dtype=x.dtype)
    for i in range(n_rows):
        for j in range(hidden):
            val_g = 0.0
            val_u = 0.0
            for k in range(dim):
                val_g += x_flat[i, k] * gate_weight[k, j]
                val_u += x_flat[i, k] * up_weight[k, j]
            gate_pre[i, j] = val_g
            up_pre[i, j] = val_u

    silu_gate = np.empty_like(gate_pre)
    for i in range(n_rows):
        for j in range(hidden):
            g = gate_pre[i, j]
            silu_gate[i, j] = g / (1.0 + np.exp(-g))

    hidden_act = silu_gate * up_pre

    # grad_hidden = grad_out @ down_weight.T
    grad_hidden = np.empty((n_rows, hidden), dtype=x.dtype)
    for i in range(n_rows):
        for j in range(hidden):
            val = 0.0
            for k in range(dim):
                val += grad_out_flat[i, k] * down_weight[j, k]
            grad_hidden[i, j] = val

    # grad_silu_gate = grad_hidden * up_pre
    grad_silu_gate = grad_hidden * up_pre

    # grad_up = grad_hidden * silu_gate
    grad_up = grad_hidden * silu_gate

    # SiLU gradient
    sigmoid = np.empty_like(gate_pre)
    for i in range(n_rows):
        for j in range(hidden):
            s = 1.0 / (1.0 + np.exp(-gate_pre[i, j]))
            sigmoid[i, j] = s
            silu_gate[i, j] = s + gate_pre[i, j] * s * (1.0 - s)  # silu_grad

    grad_gate_pre = grad_silu_gate * silu_gate

    # Weight gradients
    grad_gate_weight = np.zeros_like(gate_weight)
    for i in range(n_rows):
        for j in range(hidden):
            for k in range(dim):
                grad_gate_weight[k, j] += x_flat[i, k] * grad_gate_pre[i, j]

    grad_up_weight = np.zeros_like(up_weight)
    for i in range(n_rows):
        for j in range(hidden):
            for k in range(dim):
                grad_up_weight[k, j] += x_flat[i, k] * grad_up[i, j]

    grad_down_weight = np.zeros_like(down_weight)
    for i in range(n_rows):
        for j in range(hidden):
            for k in range(dim):
                grad_down_weight[j, k] += hidden_act[i, j] * grad_out_flat[i, k]

    # Input gradient: grad_x = grad_gate_pre @ gate_weight.T + grad_up @ up_weight.T
    grad_x = np.zeros_like(x_flat)
    for i in range(n_rows):
        for k in range(dim):
            val = 0.0
            for j in range(hidden):
                val += grad_gate_pre[i, j] * gate_weight[k, j]
                val += grad_up[i, j] * up_weight[k, j]
            grad_x[i, k] = val

    return grad_x.reshape(shape), grad_gate_weight, grad_up_weight, grad_down_weight


@njit(cache=True, fastmath=True)
def _swiglu_forward_with_bias(x: np.ndarray, w1: np.ndarray, w2: np.ndarray, w3: np.ndarray,
                               b1: Optional[np.ndarray], b2: Optional[np.ndarray], b3: Optional[np.ndarray]) -> np.ndarray:
    """SwiGLU forward with bias - manual matmul for Numba."""
    shape = x.shape
    dim = shape[-1]
    hidden = w1.shape[0]

    # Compute total elements / dim = N
    total_elements = 1
    for s in shape:
        total_elements *= s
    n_rows = total_elements // dim

    # Flatten manually using ravel which is supported
    x_flat = x.ravel().reshape(n_rows, dim)

    # gate = x @ w1.T + b1
    gate = np.empty((n_rows, hidden), dtype=x.dtype)
    for i in range(n_rows):
        for j in range(hidden):
            val = 0.0
            for k in range(dim):
                val += x_flat[i, k] * w1[j, k]
            if b1 is not None:
                val += b1[j]
            gate[i, j] = val

    # up = x @ w2.T + b2
    up = np.empty((n_rows, hidden), dtype=x.dtype)
    for i in range(n_rows):
        for j in range(hidden):
            val = 0.0
            for k in range(dim):
                val += x_flat[i, k] * w2[j, k]
            if b2 is not None:
                val += b2[j]
            up[i, j] = val

    # silu_gate = gate / (1 + exp(-gate))
    silu_gate = np.empty_like(gate)
    for i in range(n_rows):
        for j in range(hidden):
            g = gate[i, j]
            silu_gate[i, j] = g / (1.0 + np.exp(-g))

    # hidden = silu_gate * up
    hidden_act = silu_gate * up

    # out = hidden_act @ w3.T + b3
    out = np.empty((n_rows, dim), dtype=x.dtype)
    for i in range(n_rows):
        for j in range(dim):
            val = 0.0
            for k in range(hidden):
                val += hidden_act[i, k] * w3[j, k]
            if b3 is not None:
                val += b3[j]
            out[i, j] = val

    return out.reshape(shape[:-1] + (dim,))


@njit(cache=True, fastmath=True, parallel=True)
def _swiglu_backward_with_bias(x: np.ndarray, w1: np.ndarray, w2: np.ndarray, w3: np.ndarray,
                                b1: Optional[np.ndarray], b2: Optional[np.ndarray], b3: Optional[np.ndarray],
                                grad_out: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
                                                                Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """SwiGLU backward pass with bias - manual matmul for Numba."""
    shape = x.shape
    dim = shape[-1]
    hidden = w1.shape[0]

    # Compute total elements / dim = N
    total_elements = 1
    for s in shape:
        total_elements *= s
    n_rows = total_elements // dim

    # Flatten manually using ravel which is supported
    x_flat = x.ravel().reshape(n_rows, dim)
    grad_out_flat = grad_out.ravel().reshape(n_rows, dim)

    # Forward intermediates
    gate_pre = np.empty((n_rows, hidden), dtype=x.dtype)
    up_pre = np.empty((n_rows, hidden), dtype=x.dtype)
    for i in range(n_rows):
        for j in range(hidden):
            val_g = 0.0
            val_u = 0.0
            for k in range(dim):
                val_g += x_flat[i, k] * w1[j, k]
                val_u += x_flat[i, k] * w2[j, k]
            if b1 is not None:
                val_g += b1[j]
            if b2 is not None:
                val_u += b2[j]
            gate_pre[i, j] = val_g
            up_pre[i, j] = val_u

    silu_gate = np.empty_like(gate_pre)
    for i in range(n_rows):
        for j in range(hidden):
            g = gate_pre[i, j]
            silu_gate[i, j] = g / (1.0 + np.exp(-g))

    hidden_act = silu_gate * up_pre

    # grad_hidden = grad_out @ w3 (since w3 is (dim, hidden), w3.T is (hidden, dim))
    grad_hidden = np.empty((n_rows, hidden), dtype=x.dtype)
    for i in range(n_rows):
        for j in range(hidden):
            val = 0.0
            for k in range(dim):
                val += grad_out_flat[i, k] * w3[k, j]
            grad_hidden[i, j] = val

    # grad_silu_gate = grad_hidden * up_pre
    grad_silu_gate = grad_hidden * up_pre

    # grad_up = grad_hidden * silu_gate
    grad_up = grad_hidden * silu_gate

    # SiLU gradient: silu(x) = x * sigmoid(x), derivative = sigmoid(x) + x * sigmoid(x) * (1 - sigmoid(x))
    # = sigmoid(x) * (1 + x * (1 - sigmoid(x)))
    sigmoid = np.empty_like(gate_pre)
    for i in range(n_rows):
        for j in range(hidden):
            s = 1.0 / (1.0 + np.exp(-gate_pre[i, j]))
            sigmoid[i, j] = s
            silu_gate[i, j] = s + gate_pre[i, j] * s * (1.0 - s)  # silu_grad

    grad_gate_pre = grad_silu_gate * silu_gate

    # Weight gradients
    grad_w1 = np.zeros_like(w1)
    for i in range(n_rows):
        for j in range(hidden):
            for k in range(dim):
                grad_w1[j, k] += x_flat[i, k] * grad_gate_pre[i, j]

    grad_w2 = np.zeros_like(w2)
    for i in range(n_rows):
        for j in range(hidden):
            for k in range(dim):
                grad_w2[j, k] += x_flat[i, k] * grad_up[i, j]

    grad_w3 = np.zeros_like(w3)
    for i in range(n_rows):
        for j in range(hidden):
            for k in range(dim):
                grad_w3[k, j] += hidden_act[i, j] * grad_out_flat[i, k]

    # Bias gradients
    grad_b1 = None
    if b1 is not None:
        grad_b1 = np.zeros_like(b1)
        for i in range(n_rows):
            for j in range(hidden):
                grad_b1[j] += grad_gate_pre[i, j]

    grad_b2 = None
    if b2 is not None:
        grad_b2 = np.zeros_like(b2)
        for i in range(n_rows):
            for j in range(hidden):
                grad_b2[j] += grad_up[i, j]

    grad_b3 = None
    if b3 is not None:
        grad_b3 = np.zeros_like(b3)
        for i in range(n_rows):
            for k in range(dim):
                grad_b3[k] += grad_out_flat[i, k]

    # Input gradient: grad_x = grad_gate_pre @ w1 + grad_up @ w2
    grad_x = np.zeros_like(x_flat)
    for i in range(n_rows):
        for k in range(dim):
            val = 0.0
            for j in range(hidden):
                val += grad_gate_pre[i, j] * w1[j, k]
                val += grad_up[i, j] * w2[j, k]
            grad_x[i, k] = val

    return grad_x.reshape(shape), grad_w1, grad_w2, grad_w3, grad_b1, grad_b2, grad_b3


@njit(cache=True, fastmath=True)
def _rope_angles(dim: int, base: float = 10000.0) -> np.ndarray:
    """Precompute RoPE inverse frequencies."""
    return 1.0 / (base ** (np.arange(0, dim, 2) / dim))


@njit(cache=True, fastmath=True)
def _apply_rope(x: np.ndarray, inv_freq: np.ndarray, offset: int = 0) -> np.ndarray:
    """Apply RoPE to last dimension (must be even).

    Supports 3D: (batch, seq_len, dim) and 4D: (batch, n_heads, seq_len, dim).
    """
    half_dim = x.shape[-1] // 2
    seq_len = x.shape[-2]

    positions = np.arange(offset, offset + seq_len, dtype=np.float32)
    angles = np.empty((seq_len, half_dim), dtype=np.float32)
    for i in range(seq_len):
        for j in range(half_dim):
            angles[i, j] = positions[i] * inv_freq[j]

    cos = np.cos(angles)
    sin = np.sin(angles)

    result = np.empty_like(x)

    if x.ndim == 3:
        # 3D: (batch, seq_len, dim)
        batch_size = x.shape[0]
        for b in range(batch_size):
            for i in range(seq_len):
                for j in range(half_dim):
                    x1 = x[b, i, j]
                    x2 = x[b, i, j + half_dim]
                    result[b, i, j] = x1 * cos[i, j] - x2 * sin[i, j]
                    result[b, i, j + half_dim] = x1 * sin[i, j] + x2 * cos[i, j]
    elif x.ndim == 4:
        # 4D: (batch, n_heads, seq_len, dim)
        batch_size, n_heads = x.shape[0], x.shape[1]
        for b in range(batch_size):
            for h in range(n_heads):
                for i in range(seq_len):
                    for j in range(half_dim):
                        x1 = x[b, h, i, j]
                        x2 = x[b, h, i, j + half_dim]
                        result[b, h, i, j] = x1 * cos[i, j] - x2 * sin[i, j]
                        result[b, h, i, j + half_dim] = x1 * sin[i, j] + x2 * cos[i, j]
    else:
        # Fallback for other shapes - reshape to handle
        raise NotImplementedError(f"_apply_rope not implemented for {x.ndim}D input")

    return result


# =============================================================================
# RMSNorm
# =============================================================================

class RMSNorm:
    """
    Root Mean Square Layer Normalization.

    Simpler and more efficient than LayerNorm, used in modern LLMs (LLaMA, etc.).
    Normalizes by RMS instead of mean/variance, no bias term.

    Args:
        dim: Feature dimension
        eps: Numerical stability constant
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        self.dim = dim
        self.eps = eps
        # Learnable scale parameter
        self.weight = Tensor.ones((dim,), requires_grad=True)

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass: x * weight / sqrt(mean(x^2) + eps)"""
        def _backward(grad: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            grad_x, grad_w = _rms_norm_backward(x._data, self.weight._data, grad, self.eps)
            return grad_x, grad_w

        out_data = _rms_norm_forward(x._data, self.weight._data, self.eps)
        return Tensor(
            out_data,
            requires_grad=x._requires_grad or self.weight._requires_grad,
            _backward_fn=_backward,
             _prev=[x, self.weight],
            _op="rms_norm"
        )

    def parameters(self) -> list:
        return [self.weight]

    def zero_grad(self) -> None:
        self.weight.zero_grad()


# =============================================================================
# SwiGLU
# =============================================================================

class SwiGLU:
    """
    Swish-Gated Linear Unit (SwiGLU).

    Used in modern LLMs (LLaMA, PaLM, Mistral). More effective than ReLU/GELU.
    Computes: down(silu(x @ W_gate) * (x @ W_up))

    Args:
        dim: Input/output dimension
        hidden_dim: Hidden dimension (typically 4/3 * dim or 2 * dim)
        bias: Whether to use bias (default: True)
    """

    def __init__(self, dim: int, hidden_dim: Optional[int] = None, bias: bool = True):
        self.dim = dim
        self.hidden_dim = hidden_dim or int(8 * dim / 3)  # 2.66 * dim, rounded
        self.hidden_dim = ((self.hidden_dim + 255) // 256) * 256  # Round to 256 for efficiency
        self.bias = bias

        # Initialize weights with proper scaling
        std = 0.02
        # Test expects: w1:(hidden,dim), w2:(hidden,dim), w3:(dim,hidden)
        self.w1 = Tensor.randn((self.hidden_dim, dim), requires_grad=True, std=std)  # gate weight
        self.w2 = Tensor.randn((self.hidden_dim, dim), requires_grad=True, std=std)  # up weight
        self.w3 = Tensor.randn((dim, self.hidden_dim), requires_grad=True, std=std)  # down weight

        if bias:
            self.b1 = Tensor.zeros((self.hidden_dim,), requires_grad=True)  # gate bias
            self.b2 = Tensor.zeros((self.hidden_dim,), requires_grad=True)  # up bias
            self.b3 = Tensor.zeros((dim,), requires_grad=True)  # down bias
        else:
            self.b1 = None
            self.b2 = None
            self.b3 = None

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through SwiGLU."""
        # Use the numba functions but adapt for the weight layout
        def _backward(grad: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
            grad_x, grad_w1, grad_w2, grad_w3, grad_b1, grad_b2, grad_b3 = _swiglu_backward_with_bias(
                x._data, self.w1._data, self.w2._data, self.w3._data,
                self.b1._data if self.b1 is not None else None,
                self.b2._data if self.b2 is not None else None,
                self.b3._data if self.b3 is not None else None,
                grad
            )
            return grad_x, grad_w1, grad_w2, grad_w3, grad_b1, grad_b2, grad_b3

        out_data = _swiglu_forward_with_bias(
            x._data, self.w1._data, self.w2._data, self.w3._data,
            self.b1._data if self.b1 is not None else None,
            self.b2._data if self.b2 is not None else None,
            self.b3._data if self.b3 is not None else None
        )
        prev = [x, self.w1, self.w2, self.w3]
        if self.b1 is not None:
            prev.extend([self.b1, self.b2, self.b3])
        return Tensor(
            out_data,
            requires_grad=x._requires_grad or self.w1._requires_grad,
            _backward_fn=_backward,
            _prev=prev,
            _op="swiglu"
        )

    def parameters(self) -> list:
        params = [self.w1, self.w2, self.w3]
        if self.b1 is not None:
            params.extend([self.b1, self.b2, self.b3])
        return params

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()


# =============================================================================
# RoPE (Rotary Positional Embedding)
# =============================================================================

class RoPE:
    """
    Rotary Positional Embedding (RoPE).

    Applies rotary position encoding to query and key vectors.
    More efficient and generalizes better than absolute positional embeddings.

    Args:
        dim: Head dimension (must be even)
        max_seq_len: Maximum sequence length for precomputation
        base: Base for frequency computation (default: 10000)
    """

    def __init__(self, dim: int, max_seq_len: int = 4096, base: float = 10000.0):
        if dim % 2 != 0:
            raise ValueError("RoPE dimension must be even")
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        # Precompute inverse frequencies
        self.inv_freq = _rope_angles(dim, base)

    def _get_cos_sin(self, seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
        """Get cos and sin for given sequence length."""
        positions = np.arange(seq_len, dtype=np.float32)
        angles = positions[:, None] * self.inv_freq[None, :]
        return np.cos(angles), np.sin(angles)

    def __call__(self, x: Tensor, offset: int = 0) -> Tensor:
        return self.forward(x, offset)

    def forward(self, x: Tensor, offset: int = 0) -> Tensor:
        """Apply RoPE to input tensor."""
        def _backward(grad: np.ndarray) -> np.ndarray:
            # RoPE is orthogonal, so backward is same as forward with conjugate
            # For real: just apply inverse rotation (same as forward with -angles)
            # Since cos(-x)=cos(x), sin(-x)=-sin(x), we can reuse forward with negated sin
            x_data = x._data
            half_dim = self.dim // 2

            if x_data.ndim == 3:
                # 3D: (batch, seq_len, dim)
                batch_size = x_data.shape[0]
                seq_len = x_data.shape[1]
                positions = np.arange(offset, offset + seq_len, dtype=np.float32)
                angles = positions[:, None] * self.inv_freq[None, :]
                cos = np.cos(angles)
                sin = np.sin(angles)  # Use positive sin for inverse rotation

                result = np.empty_like(grad)
                for b in range(batch_size):
                    for i in range(seq_len):
                        for j in range(half_dim):
                            g1 = grad[b, i, j]
                            g2 = grad[b, i, j + half_dim]
                            # Inverse rotation: x1 = g1*cos + g2*sin, x2 = -g1*sin + g2*cos
                            result[b, i, j] = g1 * cos[i, j] + g2 * sin[i, j]
                            result[b, i, j + half_dim] = -g1 * sin[i, j] + g2 * cos[i, j]
                return result

            elif x_data.ndim == 4:
                # 4D: (batch, n_heads, seq_len, dim)
                batch_size, n_heads = x_data.shape[0], x_data.shape[1]
                seq_len = x_data.shape[2]
                positions = np.arange(offset, offset + seq_len, dtype=np.float32)
                angles = positions[:, None] * self.inv_freq[None, :]
                cos = np.cos(angles)
                sin = np.sin(angles)  # Use positive sin for inverse rotation

                result = np.empty_like(grad)
                for b in range(batch_size):
                    for h in range(n_heads):
                        for i in range(seq_len):
                            for j in range(half_dim):
                                g1 = grad[b, h, i, j]
                                g2 = grad[b, h, i, j + half_dim]
                                # Inverse rotation: x1 = g1*cos + g2*sin, x2 = -g1*sin + g2*cos
                                result[b, h, i, j] = g1 * cos[i, j] + g2 * sin[i, j]
                                result[b, h, i, j + half_dim] = -g1 * sin[i, j] + g2 * cos[i, j]
                return result

            else:
                raise NotImplementedError(f"RoPE backward not implemented for {x_data.ndim}D input")

        out_data = _apply_rope(x._data, self.inv_freq, offset)
        return Tensor(
            out_data,
            requires_grad=x._requires_grad,
            _backward_fn=_backward,
             _prev=[x],
            _op="rope"
        )

    def parameters(self) -> list:
        return []  # No learnable parameters

    def _apply_rope_numpy(self, x: np.ndarray, offset: int = 0) -> np.ndarray:
        """Apply RoPE to numpy array (for use in attention forward pass)."""
        return _apply_rope(x, self.inv_freq, offset)


def apply_rope(q: Tensor, k: Tensor, rope: RoPE, offset: int = 0) -> Tuple[Tensor, Tensor]:
    """Apply RoPE to query and key tensors."""
    return rope(q, offset), rope(k, offset)