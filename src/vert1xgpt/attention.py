"""
Multi-Head Attention with RoPE and Grouped Query Attention (GQA) support.

Implements modern attention mechanisms used in LLaMA, Mistral, and other
state-of-the-art models.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from numba import njit, prange

from .tensor import Tensor
from .layers import RoPE, apply_rope


# =============================================================================
# Numba-accelerated attention operations
# =============================================================================

@njit(cache=True, fastmath=True)
def _scaled_dot_product_attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray,
    mask: Optional[np.ndarray] = None,
    dropout_p: float = 0.0,
    training: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Scaled dot-product attention.

    Args:
        q: (batch, n_heads, seq_len, head_dim)
        k: (batch, n_kv_heads, seq_len, head_dim) - can be fewer for GQA
        v: (batch, n_kv_heads, seq_len, head_dim)
        mask: (seq_len, seq_len) or (batch, 1, seq_len, seq_len)
        dropout_p: Dropout probability
        training: Whether in training mode

    Returns:
        output: (batch, n_heads, seq_len, head_dim)
        attn_weights: (batch, n_heads, seq_len, seq_len)
    """
    batch, n_heads, seq_len, head_dim = q.shape
    _, n_kv_heads, _, _ = k.shape

    # Handle GQA: repeat k, v for each query head group
    if n_kv_heads != n_heads:
        # n_heads must be divisible by n_kv_heads
        group_size = n_heads // n_kv_heads
        k = np.repeat(k, group_size, axis=1)
        v = np.repeat(v, group_size, axis=1)

    # Scale
    scale = 1.0 / np.sqrt(head_dim)
    scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale

    # Apply mask
    if mask is not None:
        scores += mask

    # Softmax
    max_scores = np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(scores - max_scores)
    attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)

    # Dropout (inference only - no actual dropout during training in this impl)
    # Actual dropout would need random state management

    # Output
    output = np.matmul(attn_weights, v)

    return output, attn_weights


@njit(cache=True, fastmath=True, parallel=True)
def _attention_backward(
    q: np.ndarray, k: np.ndarray, v: np.ndarray,
    attn_weights: np.ndarray,
    grad_out: np.ndarray,
    mask: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Backward pass for scaled dot-product attention.

    Returns gradients for q, k, v.
    """
    batch, n_heads, seq_len, head_dim = q.shape
    _, n_kv_heads, _, _ = k.shape

    # Handle GQA
    if n_kv_heads != n_heads:
        group_size = n_heads // n_kv_heads
        k_repeated = np.repeat(k, group_size, axis=1)
        v_repeated = np.repeat(v, group_size, axis=1)
    else:
        k_repeated = k
        v_repeated = v

    scale = 1.0 / np.sqrt(head_dim)

    # grad_v = attn_weights^T @ grad_out
    grad_v = np.matmul(np.swapaxes(attn_weights, -1, -2), grad_out)

    # grad_scores = grad_out @ v^T
    grad_scores = np.matmul(grad_out, np.swapaxes(v_repeated, -1, -2)) * scale

    # Softmax backward: grad_attn = grad_scores * attn_weights - attn_weights * sum(grad_scores * attn_weights)
    grad_attn = grad_scores * attn_weights
    sum_term = np.sum(grad_attn, axis=-1, keepdims=True)
    grad_attn = grad_attn - attn_weights * sum_term

    # grad_q = grad_attn @ k
    grad_q = np.matmul(grad_attn, k_repeated)

    # grad_k = grad_attn^T @ q
    grad_k = np.matmul(np.swapaxes(grad_attn, -1, -2), q)

    # Handle GQA: sum gradients over repeated groups
    if n_kv_heads != n_heads:
        grad_k = grad_k.reshape(batch, n_kv_heads, group_size, seq_len, head_dim).sum(axis=2)
        grad_v = grad_v.reshape(batch, n_kv_heads, group_size, seq_len, head_dim).sum(axis=2)

    return grad_q, grad_k, grad_v


@njit(cache=True, fastmath=True)
def _causal_mask(seq_len: int) -> np.ndarray:
    """Create causal (lower triangular) attention mask."""
    mask = np.triu(np.ones((seq_len, seq_len), dtype=np.float32), k=1)
    return np.where(mask == 1, -1e9, 0.0)


# =============================================================================
# Multi-Head Attention
# =============================================================================

class MultiHeadAttention:
    """
    Multi-Head Attention with RoPE and GQA support.

    Features:
    - RoPE (Rotary Positional Embedding) for position encoding
    - GQA (Grouped Query Attention) for efficiency
    - Optional causal masking
    - Separate Q, K, V, O projections
    - Attention dropout support

    Args:
        dim: Model dimension (d_model)
        n_heads: Number of query heads
        n_kv_heads: Number of key/value heads (for GQA, default=n_heads)
        head_dim: Dimension per head (default=dim // n_heads)
        dropout: Attention dropout probability
        bias: Whether to use bias in projections
        rope_base: RoPE base frequency
        rope_max_seq_len: Maximum sequence length for RoPE
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        head_dim: Optional[int] = None,
        dropout: float = 0.0,
        bias: bool = False,
        rope_base: float = 10000.0,
        rope_max_seq_len: int = 4096
    ):
        self.dim = dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        self.head_dim = head_dim or (dim // n_heads)
        self.dropout = dropout
        self.bias = bias

        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
        if self.head_dim * self.n_heads != dim:
            raise ValueError(f"head_dim * n_heads ({self.head_dim * self.n_heads}) must equal dim ({dim})")

        # Projections
        std = 0.02
        self.q_proj = Tensor.randn((dim, n_heads * self.head_dim), requires_grad=True, std=std)
        self.k_proj = Tensor.randn((dim, self.n_kv_heads * self.head_dim), requires_grad=True, std=std)
        self.v_proj = Tensor.randn((dim, self.n_kv_heads * self.head_dim), requires_grad=True, std=std)
        self.o_proj = Tensor.randn((n_heads * self.head_dim, dim), requires_grad=True, std=std)

        if bias:
            self.q_bias = Tensor.zeros((n_heads * self.head_dim,), requires_grad=True)
            self.k_bias = Tensor.zeros((self.n_kv_heads * self.head_dim,), requires_grad=True)
            self.v_bias = Tensor.zeros((self.n_kv_heads * self.head_dim,), requires_grad=True)
            self.o_bias = Tensor.zeros((dim,), requires_grad=True)
        else:
            self.q_bias = self.k_bias = self.v_bias = self.o_bias = None

        # RoPE
        self.rope = RoPE(self.head_dim, base=rope_base, max_seq_len=rope_max_seq_len)

        # Cache for backward pass
        self._cache = {}

    def __call__(self, x: Tensor, mask: Optional[np.ndarray] = None, offset: int = 0) -> Tensor:
        return self.forward(x, mask, offset)

    def forward(self, x: Tensor, mask: Optional[np.ndarray] = None, offset: int = 0) -> Tensor:
        """
        Forward pass.

        Args:
            x: (batch, seq_len, dim)
            mask: Optional attention mask (seq_len, seq_len) or (batch, 1, seq_len, seq_len)
            offset: Position offset for RoPE (for KV cache)

        Returns:
            output: (batch, seq_len, dim)
        """
        batch, seq_len, _ = x._data.shape

        # Project to Q, K, V
        q = x._data @ self.q_proj._data
        k = x._data @ self.k_proj._data
        v = x._data @ self.v_proj._data

        if self.bias:
            q += self.q_bias._data
            k += self.k_bias._data
            v += self.v_bias._data

        # Reshape for multi-head: (batch, seq_len, n_heads, head_dim) -> (batch, n_heads, seq_len, head_dim)
        q = q.reshape(batch, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        # Apply RoPE
        q = self.rope._apply_rope_numpy(q, offset)
        k = self.rope._apply_rope_numpy(k, offset)

        # Attention
        attn_out, attn_weights = _scaled_dot_product_attention(q, k, v, mask, self.dropout, False)

        # Reshape back: (batch, n_heads, seq_len, head_dim) -> (batch, seq_len, dim)
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(batch, seq_len, self.n_heads * self.head_dim)

        # Output projection
        out = attn_out @ self.o_proj._data
        if self.bias:
            out += self.o_bias._data

        # Cache for backward
        self._cache = {
            'x': x._data,
            'q': q, 'k': k, 'v': v,
            'attn_out': attn_out,
            'attn_weights': attn_weights,
            'mask': mask,
            'offset': offset,
        }

        def _backward(grad: np.ndarray) -> tuple:
            return self._backward(grad)

        return Tensor(
            out,
            requires_grad=x._requires_grad or any(p._requires_grad for p in self.parameters()),
            _backward_fn=_backward,
             _prev=[x, *self.parameters()],
            _op="mha"
        )

    def _apply_rope_numpy(self, x: np.ndarray, offset: int) -> np.ndarray:
        """Apply RoPE using numpy (for forward pass)."""
        seq_len, dim = x.shape[-2], x.shape[-1]
        half_dim = dim // 2

        positions = np.arange(offset, offset + seq_len, dtype=np.float32)
        angles = positions[:, None] * self.rope.inv_freq[None, :]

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

    def _backward(self, grad: np.ndarray) -> tuple:
        """Backward pass for MultiHeadAttention."""
        cache = self._cache
        x = cache['x']
        q = cache['q']
        k = cache['k']
        v = cache['v']
        attn_out = cache['attn_out']
        attn_weights = cache['attn_weights']
        mask = cache['mask']

        batch, seq_len, _ = x.shape

        # Gradient through output projection
        grad_attn_out = grad @ self.o_proj._data.T
        grad_o_proj = attn_out.reshape(-1, self.n_heads * self.head_dim).T @ grad.reshape(-1, self.dim)

        if self.bias:
            grad_o_bias = grad.sum(axis=(0, 1))
        else:
            grad_o_bias = None

        # Reshape grad_attn_out: (batch, seq_len, dim) -> (batch, n_heads, seq_len, head_dim)
        grad_attn_out = grad_attn_out.reshape(batch, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

        # Attention backward
        grad_q, grad_k, grad_v = _attention_backward(q, k, v, attn_weights, grad_attn_out, mask)

        # RoPE backward (inverse rotation)
        grad_q = self._rope_backward_numpy(grad_q, cache['offset'])
        grad_k = self._rope_backward_numpy(grad_k, cache['offset'])

        # Reshape back: (batch, n_heads, seq_len, head_dim) -> (batch, seq_len, dim)
        grad_q = grad_q.transpose(0, 2, 1, 3).reshape(batch, seq_len, self.n_heads * self.head_dim)
        grad_k = grad_k.transpose(0, 2, 1, 3).reshape(batch, seq_len, self.n_kv_heads * self.head_dim)
        grad_v = grad_v.transpose(0, 2, 1, 3).reshape(batch, seq_len, self.n_kv_heads * self.head_dim)

        # Input projection gradients
        grad_x = grad_q @ self.q_proj._data.T + grad_k @ self.k_proj._data.T + grad_v @ self.v_proj._data.T

        grad_q_proj = x.reshape(-1, self.dim).T @ grad_q.reshape(-1, self.n_heads * self.head_dim)
        grad_k_proj = x.reshape(-1, self.dim).T @ grad_k.reshape(-1, self.n_kv_heads * self.head_dim)
        grad_v_proj = x.reshape(-1, self.dim).T @ grad_v.reshape(-1, self.n_kv_heads * self.head_dim)

        if self.bias:
            grad_q_bias = grad_q.sum(axis=(0, 1))
            grad_k_bias = grad_k.sum(axis=(0, 1))
            grad_v_bias = grad_v.sum(axis=(0, 1))
        else:
            grad_q_bias = grad_k_bias = grad_v_bias = None

        # Return gradients in order of parameters
        params = self.parameters()
        grads = [grad_x]

        param_grads = [
            (self.q_proj, grad_q_proj), (self.k_proj, grad_k_proj), (self.v_proj, grad_v_proj), (self.o_proj, grad_o_proj)
        ]

        if self.bias:
            param_grads.extend([
                (self.q_bias, grad_q_bias), (self.k_bias, grad_k_bias),
                (self.v_bias, grad_v_bias), (self.o_bias, grad_o_bias)
            ])

        for param, g in param_grads:
            if param is not None:
                grads.append(g)

        return tuple(grads)

    def _rope_backward_numpy(self, grad: np.ndarray, offset: int) -> np.ndarray:
        """Inverse RoPE for backward pass."""
        seq_len, dim = grad.shape[-2], grad.shape[-1]
        half_dim = dim // 2

        positions = np.arange(offset, offset + seq_len, dtype=np.float32)
        angles = positions[:, None] * self.rope.inv_freq[None, :]

        cos = np.cos(angles)
        sin = -np.sin(angles)  # Negate for inverse

        g1 = grad[..., :half_dim]
        g2 = grad[..., half_dim:]

        grad_1 = g1 * cos - g2 * sin
        grad_2 = g1 * sin + g2 * cos

        result = np.empty_like(grad)
        result[..., :half_dim] = grad_1
        result[..., half_dim:] = grad_2
        return result

    def parameters(self) -> list:
        params = [self.q_proj, self.k_proj, self.v_proj, self.o_proj]
        if self.bias:
            params.extend([self.q_bias, self.k_bias, self.v_bias, self.o_bias])
        return params

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()


# =============================================================================
# Helper: Create causal mask
# =============================================================================

def create_causal_mask(seq_len: int) -> np.ndarray:
    """Create causal attention mask for autoregressive generation."""
    return _causal_mask(seq_len)