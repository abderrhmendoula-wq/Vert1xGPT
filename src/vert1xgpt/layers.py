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

from .tensor import Tensor


# =============================================================================
# Numba-accelerated layer operations
# =============================================================================

@njit(cache=True, fastmath=True)
def _rms_norm_forward(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """RMSNorm forward pass."""
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * weight


@njit(cache=True, fastmath=True, parallel=True)
def _rms_norm_backward(x: np.ndarray, weight: np.ndarray, grad_out: np.ndarray, eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """RMSNorm backward pass."""
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    x_normalized = x / rms

    grad_weight = np.sum(grad_out * x_normalized, axis=tuple(range(grad_out.ndim - 1)))

    grad_x_normalized = grad_out * weight
    mean_term = np.mean(grad_x_normalized * x_normalized, axis=-1, keepdims=True)
    grad_x = (grad_x_normalized - x_normalized * mean_term) / rms

    return grad_x, grad_weight


@njit(cache=True, fastmath=True)
def _swiglu_forward(x: np.ndarray, gate_weight: np.ndarray, up_weight: np.ndarray, down_weight: np.ndarray) -> np.ndarray:
    """SwiGLU forward: down(silu(x @ gate_weight) * (x @ up_weight))"""
    gate = x @ gate_weight
    up = x @ up_weight
    silu_gate = gate / (1 + np.exp(-gate))
    return (silu_gate * up) @ down_weight


@njit(cache=True, fastmath=True, parallel=True)
def _swiglu_backward(x: np.ndarray, gate_weight: np.ndarray, up_weight: np.ndarray, down_weight: np.ndarray, grad_out: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """SwiGLU backward pass."""
    # Forward intermediates
    gate_pre = x @ gate_weight
    up_pre = x @ up_weight
    silu_gate = gate_pre / (1 + np.exp(-gate_pre))
    hidden = silu_gate * up_pre

    # Gradients
    grad_hidden = grad_out @ down_weight.T

    # grad_silu_gate = grad_hidden * up_pre
    grad_silu_gate = grad_hidden * up_pre

    # grad_up = grad_hidden * silu_gate
    grad_up = grad_hidden * silu_gate

    # SiLU gradient: sigmoid + x * sigmoid * (1 - sigmoid)
    sigmoid = 1 / (1 + np.exp(-gate_pre))
    silu_grad = sigmoid + gate_pre * sigmoid * (1 - sigmoid)
    grad_gate_pre = grad_silu_gate * silu_grad

    # Weight gradients
    grad_gate_weight = x.T @ grad_gate_pre
    grad_up_weight = x.T @ grad_up
    grad_down_weight = hidden.T @ grad_out

    # Input gradient
    grad_x = grad_gate_pre @ gate_weight.T + grad_up @ up_weight.T

    return grad_x, grad_gate_weight, grad_up_weight, grad_down_weight


@njit(cache=True, fastmath=True)
def _rope_angles(dim: int, base: float = 10000.0) -> np.ndarray:
    """Precompute RoPE inverse frequencies."""
    return 1.0 / (base ** (np.arange(0, dim, 2) / dim))


@njit(cache=True, fastmath=True)
def _apply_rope(x: np.ndarray, inv_freq: np.ndarray, offset: int = 0) -> np.ndarray:
    """Apply RoPE to last dimension (must be even)."""
    seq_len, dim = x.shape[-2], x.shape[-1]
    half_dim = dim // 2

    positions = np.arange(offset, offset + seq_len, dtype=np.float32)
    angles = positions[:, None] * inv_freq[None, :]

    cos = np.cos(angles)
    sin = np.sin(angles)

    x1 = x[..., :half_dim]
    x2 = x[..., half_dim:]

    x_rotated_1 = x1 * cos - x2 * sin
    x_rotated_2 = x1 * sin + x2 * cos

    result = np.empty_like(x)
    result[..., :half_dim] = x_rotated_1
    result[..., half_dim:] = x_rotated_2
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
        bias: Whether to use bias (default: False, following LLaMA)
    """

    def __init__(self, dim: int, hidden_dim: Optional[int] = None, bias: bool = False):
        self.dim = dim
        self.hidden_dim = hidden_dim or int(8 * dim / 3)  # 2.66 * dim, rounded
        self.hidden_dim = ((self.hidden_dim + 255) // 256) * 256  # Round to 256 for efficiency
        self.bias = bias

        # Initialize weights with proper scaling
        std = 0.02
        self.gate_weight = Tensor.randn((dim, self.hidden_dim), requires_grad=True, std=std)
        self.up_weight = Tensor.randn((dim, self.hidden_dim), requires_grad=True, std=std)
        self.down_weight = Tensor.randn((self.hidden_dim, dim), requires_grad=True, std=std)

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through SwiGLU."""
        def _backward(grad: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            grad_x, grad_gw, grad_uw, grad_dw = _swiglu_backward(
                x._data, self.gate_weight._data, self.up_weight._data, self.down_weight._data, grad
            )
            return grad_x, grad_gw, grad_uw, grad_dw

        out_data = _swiglu_forward(x._data, self.gate_weight._data, self.up_weight._data, self.down_weight._data)
        return Tensor(
            out_data,
            requires_grad=x._requires_grad or self.gate_weight._requires_grad,
            _backward_fn=_backward,
             _prev=[x, self.gate_weight, self.up_weight, self.down_weight],
            _op="swiglu"
        )

    def parameters(self) -> list:
        return [self.gate_weight, self.up_weight, self.down_weight]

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
        base: Base for frequency computation (default: 10000)
        max_seq_len: Maximum sequence length for precomputation
    """

    def __init__(self, dim: int, base: float = 10000.0, max_seq_len: int = 4096):
        if dim % 2 != 0:
            raise ValueError("RoPE dimension must be even")
        self.dim = dim
        self.base = base
        self.max_seq_len = max_seq_len

        # Precompute inverse frequencies
        self.inv_freq = _rope_angles(dim, base)

    def __call__(self, x: Tensor, offset: int = 0) -> Tensor:
        return self.forward(x, offset)

    def forward(self, x: Tensor, offset: int = 0) -> Tensor:
        """Apply RoPE to input tensor."""
        def _backward(grad: np.ndarray) -> np.ndarray:
            # RoPE is orthogonal, so backward is same as forward with conjugate
            # For real: just apply inverse rotation (same as forward with -angles)
            # Since cos(-x)=cos(x), sin(-x)=-sin(x), we can reuse forward with negated sin
            seq_len = x._data.shape[-2]
            half_dim = self.dim // 2
            positions = np.arange(offset, offset + seq_len, dtype=np.float32)
            angles = positions[:, None] * self.inv_freq[None, :]
            cos = np.cos(angles)
            sin = -np.sin(angles)  # Negate sin for inverse

            g1 = grad[..., :half_dim]
            g2 = grad[..., half_dim:]

            grad_1 = g1 * cos - g2 * sin
            grad_2 = g1 * sin + g2 * cos

            result = np.empty_like(grad)
            result[..., :half_dim] = grad_1
            result[..., half_dim:] = grad_2
            return result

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


def apply_rope(q: Tensor, k: Tensor, rope: RoPE, offset: int = 0) -> Tuple[Tensor, Tensor]:
    """Apply RoPE to query and key tensors."""
    return rope(q, offset), rope(k, offset)