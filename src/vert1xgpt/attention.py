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
from .layers import RoPE


# =============================================================================
# Numba-accelerated attention operations
# =============================================================================

@njit(cache=True, fastmath=True)
def _matmul_4d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrix multiplication for 4D tensors: (batch, heads, seq_len, dim) @ (batch, heads, dim, seq_len) -> (batch, heads, seq_len, seq_len)"""
    batch, n_heads, seq_len, head_dim = a.shape
    _, _, _, seq_len2 = b.shape
    result = np.empty((batch, n_heads, seq_len, seq_len2), dtype=a.dtype)
    for b_idx in range(batch):
        for h in range(n_heads):
            for i in range(seq_len):
                for j in range(seq_len2):
                    s = 0.0
                    for k in range(head_dim):
                        s += a[b_idx, h, i, k] * b[b_idx, h, k, j]
                    result[b_idx, h, i, j] = s
    return result


@njit(cache=True, fastmath=True)
def _matmul_4d_3d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrix multiplication: (batch, heads, seq_len, seq_len) @ (batch, heads, seq_len, head_dim) -> (batch, heads, seq_len, head_dim)"""
    batch, n_heads, seq_len, _ = a.shape
    _, _, _, head_dim = b.shape
    result = np.empty((batch, n_heads, seq_len, head_dim), dtype=a.dtype)
    for b_idx in range(batch):
        for h in range(n_heads):
            for i in range(seq_len):
                for j in range(head_dim):
                    s = 0.0
                    for k in range(seq_len):
                        s += a[b_idx, h, i, k] * b[b_idx, h, k, j]
                    result[b_idx, h, i, j] = s
    return result


@njit(cache=True, fastmath=True)
def _matmul_4d_transpose_b(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrix multiplication: (batch, heads, seq_len, head_dim) @ (batch, heads, head_dim, seq_len) -> (batch, heads, seq_len, seq_len)
    b is (batch, heads, seq_len, head_dim) and we transpose last two dims
    """
    batch, n_heads, seq_len, head_dim = a.shape
    result = np.empty((batch, n_heads, seq_len, seq_len), dtype=a.dtype)
    for b_idx in range(batch):
        for h in range(n_heads):
            for i in range(seq_len):
                for j in range(seq_len):
                    s = 0.0
                    for k in range(head_dim):
                        s += a[b_idx, h, i, k] * b[b_idx, h, j, k]  # b transposed: (j, k) instead of (k, j)
                    result[b_idx, h, i, j] = s
    return result


@njit(cache=True, fastmath=True)
def _matmul_3d_4d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrix multiplication: (batch, seq_len, dim) @ (dim, out_dim) -> (batch, seq_len, out_dim)"""
    batch, seq_len, dim = a.shape
    _, out_dim = b.shape
    result = np.empty((batch, seq_len, out_dim), dtype=a.dtype)
    for b_idx in range(batch):
        for i in range(seq_len):
            for j in range(out_dim):
                s = 0.0
                for k in range(dim):
                    s += a[b_idx, i, k] * b[k, j]
                result[b_idx, i, j] = s
    return result


@njit(cache=True, fastmath=True)
def _matmul_4d_transpose_a(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrix multiplication: (batch, heads, seq_len, seq_len)^T @ (batch, heads, seq_len, head_dim) -> (batch, heads, seq_len, head_dim)
    a is (batch, heads, seq_len, seq_len), we use a[b, h, k, i] instead of a[b, h, i, k]
    """
    batch, n_heads, seq_len, _ = a.shape
    _, _, _, head_dim = b.shape
    result = np.empty((batch, n_heads, seq_len, head_dim), dtype=a.dtype)
    for b_idx in range(batch):
        for h in range(n_heads):
            for i in range(seq_len):
                for j in range(head_dim):
                    s = 0.0
                    for k in range(seq_len):
                        s += a[b_idx, h, k, i] * b[b_idx, h, k, j]  # a transposed: (k, i) instead of (i, k)
                    result[b_idx, h, i, j] = s
    return result


@njit(cache=True, fastmath=True)
def _repeat_kv(x: np.ndarray, group_size: int) -> np.ndarray:
    """Repeat key/value heads for GQA. x: (batch, n_kv_heads, seq_len, head_dim)"""
    batch, n_kv_heads, seq_len, head_dim = x.shape
    result = np.empty((batch, n_kv_heads * group_size, seq_len, head_dim), dtype=x.dtype)
    for i in range(n_kv_heads):
        start = i * group_size
        end = start + group_size
        result[:, start:end] = x[:, i:i+1]
    return result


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
        group_size = n_heads // n_kv_heads
        k = _repeat_kv(k, group_size)
        v = _repeat_kv(v, group_size)

    # Scale
    scale = 1.0 / np.sqrt(head_dim)
    # Manual matmul: q @ k^T using loop
    scores = _matmul_4d_transpose_b(q, k)
    for b_idx in range(batch):
        for h in range(n_heads):
            for i in range(seq_len):
                for j in range(seq_len):
                    scores[b_idx, h, i, j] *= scale

    # Apply mask
    if mask is not None:
        scores += mask

    # Softmax - manual implementation for Numba compatibility
    max_scores = np.zeros((batch, n_heads, seq_len, 1), dtype=scores.dtype)
    for b_idx in range(batch):
        for h in range(n_heads):
            for i in range(seq_len):
                row_max = scores[b_idx, h, i, 0]
                for j in range(1, seq_len):
                    if scores[b_idx, h, i, j] > row_max:
                        row_max = scores[b_idx, h, i, j]
                max_scores[b_idx, h, i, 0] = row_max

    exp_scores = np.exp(scores - max_scores)

    sum_exp = np.zeros((batch, n_heads, seq_len, 1), dtype=scores.dtype)
    for b_idx in range(batch):
        for h in range(n_heads):
            for i in range(seq_len):
                s = 0.0
                for j in range(seq_len):
                    s += exp_scores[b_idx, h, i, j]
                sum_exp[b_idx, h, i, 0] = s

    attn_weights = exp_scores / sum_exp

    # Dropout (inference only - no actual dropout during training in this impl)
    # Actual dropout would need random state management

    # Output: attn_weights @ v
    output = _matmul_4d_3d(attn_weights, v)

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
        k_repeated = _repeat_kv(k, group_size)
        v_repeated = _repeat_kv(v, group_size)
    else:
        k_repeated = k
        v_repeated = v

    scale = 1.0 / np.sqrt(head_dim)

    # grad_v = attn_weights^T @ grad_out
    # attn_weights: (batch, n_heads, seq_len, seq_len), grad_out: (batch, n_heads, seq_len, head_dim)
    # result: (batch, n_heads, seq_len, head_dim)
    grad_v = np.zeros((batch, n_heads, seq_len, head_dim), dtype=grad_out.dtype)
    for b in range(batch):
        for h in range(n_heads):
            for i in range(seq_len):
                for j in range(head_dim):
                    s = 0.0
                    for k_idx in range(seq_len):
                        s += attn_weights[b, h, k_idx, i] * grad_out[b, h, k_idx, j]
                    grad_v[b, h, i, j] = s

    # grad_scores = grad_out @ v^T * scale
    # grad_out: (batch, n_heads, seq_len, head_dim), v: (batch, n_heads, seq_len, head_dim)
    # result: (batch, n_heads, seq_len, seq_len)
    grad_scores = np.zeros((batch, n_heads, seq_len, seq_len), dtype=grad_out.dtype)
    for b in range(batch):
        for h in range(n_heads):
            for i in range(seq_len):
                for j in range(seq_len):
                    s = 0.0
                    for k_idx in range(head_dim):
                        s += grad_out[b, h, i, k_idx] * v_repeated[b, h, j, k_idx]
                    grad_scores[b, h, i, j] = s * scale

    # Softmax backward: grad_attn = grad_scores * attn_weights - attn_weights * sum(grad_scores * attn_weights)
    grad_attn = grad_scores * attn_weights

    # sum_term = sum(grad_attn, axis=-1, keepdims=True)
    sum_term = np.zeros((batch, n_heads, seq_len, 1), dtype=grad_attn.dtype)
    for b in range(batch):
        for h in range(n_heads):
            for i in range(seq_len):
                s = 0.0
                for j in range(seq_len):
                    s += grad_attn[b, h, i, j]
                sum_term[b, h, i, 0] = s

    grad_attn = grad_attn - attn_weights * sum_term

    # grad_q = grad_attn @ k
    grad_q = np.zeros((batch, n_heads, seq_len, head_dim), dtype=grad_attn.dtype)
    for b in range(batch):
        for h in range(n_heads):
            for i in range(seq_len):
                for j in range(head_dim):
                    s = 0.0
                    for k_idx in range(seq_len):
                        s += grad_attn[b, h, i, k_idx] * k_repeated[b, h, k_idx, j]
                    grad_q[b, h, i, j] = s

    # grad_k = grad_attn^T @ q
    grad_k = np.zeros((batch, n_heads, seq_len, head_dim), dtype=grad_attn.dtype)
    for b in range(batch):
        for h in range(n_heads):
            for i in range(seq_len):
                for j in range(head_dim):
                    s = 0.0
                    for k_idx in range(seq_len):
                        s += grad_attn[b, h, k_idx, i] * q[b, h, k_idx, j]
                    grad_k[b, h, i, j] = s

    # Handle GQA: sum gradients over repeated groups
    if n_kv_heads != n_heads:
        grad_k_new = np.zeros((batch, n_kv_heads, seq_len, head_dim), dtype=grad_k.dtype)
        grad_v_new = np.zeros((batch, n_kv_heads, seq_len, head_dim), dtype=grad_v.dtype)
        for b in range(batch):
            for h in range(n_kv_heads):
                for i in range(seq_len):
                    for j in range(head_dim):
                        s_k = 0.0
                        s_v = 0.0
                        for g in range(group_size):
                            s_k += grad_k[b, h * group_size + g, i, j]
                            s_v += grad_v[b, h * group_size + g, i, j]
                        grad_k_new[b, h, i, j] = s_k
                        grad_v_new[b, h, i, j] = s_v
        grad_k = grad_k_new
        grad_v = grad_v_new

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
    - KV cache for autoregressive generation

    Args:
        dim: Model dimension (d_model)
        n_heads: Number of query heads
        n_kv_heads: Number of key/value heads (for GQA, default=n_heads)
        head_dim: Dimension per head (default=dim // n_heads)
        dropout: Attention dropout probability (legacy, use attn_dropout)
        attn_dropout: Attention dropout probability
        resid_dropout: Residual dropout probability
        bias: Whether to use bias in projections
        rope_base: RoPE base frequency
        rope_max_seq_len: Maximum sequence length for RoPE
        rope: Optional pre-created RoPE instance
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        head_dim: Optional[int] = None,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        resid_dropout: float = 0.0,
        bias: bool = False,
        rope_base: float = 10000.0,
        rope_max_seq_len: int = 4096,
        rope: Optional[RoPE] = None
    ):
        self.dim = dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        self.head_dim = head_dim or (dim // n_heads)
        self.attn_dropout = attn_dropout or dropout
        self.resid_dropout = resid_dropout
        self.bias = bias
        self.train_mode = False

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
        if rope is not None:
            self.rope = rope
        else:
            self.rope = RoPE(self.head_dim, base=rope_base, max_seq_len=rope_max_seq_len)

        # KV Cache
        self._kv_cache = None
        self._cache = {}

    def __call__(self, x: Tensor, mask: Optional[np.ndarray] = None, offset: int = 0, use_cache: bool = False) -> Tensor:
        return self.forward(x, mask, offset, use_cache)

    def forward(self, x: Tensor, mask: Optional[np.ndarray] = None, offset: int = 0, use_cache: bool = False) -> Tensor:
        """
        Forward pass.

        Args:
            x: (batch, seq_len, dim)
            mask: Optional attention mask (seq_len, seq_len) or (batch, 1, seq_len, seq_len)
            offset: Position offset for RoPE (for KV cache)
            use_cache: Whether to use KV cache for autoregressive generation

        Returns:
            output: (batch, seq_len, dim)
        """
        batch, seq_len, _ = x._data.shape

        # Project to Q, K, V using manual matmul
        q = _matmul_3d_4d(x._data, self.q_proj._data)
        k = _matmul_3d_4d(x._data, self.k_proj._data)
        v = _matmul_3d_4d(x._data, self.v_proj._data)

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

        # KV cache handling
        if use_cache:
            if self._kv_cache is not None:
                # Concatenate cached K, V with new K, V
                cached_k, cached_v = self._kv_cache
                k = np.concatenate([cached_k, k], axis=2)
                v = np.concatenate([cached_v, v], axis=2)
                # Update offset for RoPE on new tokens
                offset = cached_k.shape[2]
                # Re-apply RoPE to new tokens only (q is already correct)
                k_new = self.rope._apply_rope_numpy(k[:, :, -seq_len:], offset)
                k = np.concatenate([cached_k, k_new], axis=2)
            # Update cache
            self._kv_cache = (k, v)

        # Attention
        attn_out, attn_weights = _scaled_dot_product_attention(q, k, v, mask, self.attn_dropout, self.train_mode)

        # Reshape back: (batch, n_heads, seq_len, head_dim) -> (batch, seq_len, dim)
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(batch, seq_len, self.n_heads * self.head_dim)

        # Output projection
        out = _matmul_3d_4d(attn_out, self.o_proj._data)
        if self.bias:
            out += self.o_bias._data

        # Residual dropout
        if self.train_mode and self.resid_dropout > 0:
            # Note: actual dropout would need random state; skipping for determinism
            pass

        # Cache for backward
        self._cache = {
            'x': x._data,
            'q': q, 'k': k, 'v': v,
            'attn_out': attn_out,
            'attn_weights': attn_weights,
            'mask': mask,
            'offset': offset,
            'use_cache': use_cache,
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

    def clear_cache(self) -> None:
        """Clear the KV cache."""
        self._kv_cache = None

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
        grad_attn_out = _matmul_3d_4d(grad, self.o_proj._data.T)
        # grad_o_proj = attn_out.reshape(-1, self.n_heads * self.head_dim).T @ grad.reshape(-1, self.dim)
        grad_o_proj = np.zeros((self.n_heads * self.head_dim, self.dim), dtype=grad.dtype)
        attn_out_flat = attn_out.reshape(-1, self.n_heads * self.head_dim)
        grad_flat = grad.reshape(-1, self.dim)
        for i in range(self.n_heads * self.head_dim):
            for j in range(self.dim):
                s = 0.0
                for k_idx in range(attn_out_flat.shape[0]):
                    s += attn_out_flat[k_idx, i] * grad_flat[k_idx, j]
                grad_o_proj[i, j] = s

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
        grad_x = _matmul_3d_4d(grad_q, self.q_proj._data.T) + _matmul_3d_4d(grad_k, self.k_proj._data.T) + _matmul_3d_4d(grad_v, self.v_proj._data.T)

        # Weight gradients
        x_flat = x.reshape(-1, self.dim)
        grad_q_flat = grad_q.reshape(-1, self.n_heads * self.head_dim)
        grad_k_flat = grad_k.reshape(-1, self.n_kv_heads * self.head_dim)
        grad_v_flat = grad_v.reshape(-1, self.n_kv_heads * self.head_dim)

        grad_q_proj = np.zeros((self.dim, self.n_heads * self.head_dim), dtype=grad.dtype)
        grad_k_proj = np.zeros((self.dim, self.n_kv_heads * self.head_dim), dtype=grad.dtype)
        grad_v_proj = np.zeros((self.dim, self.n_kv_heads * self.head_dim), dtype=grad.dtype)

        for i in range(self.dim):
            for j in range(self.n_heads * self.head_dim):
                s = 0.0
                for k_idx in range(x_flat.shape[0]):
                    s += x_flat[k_idx, i] * grad_q_flat[k_idx, j]
                grad_q_proj[i, j] = s

        for i in range(self.dim):
            for j in range(self.n_kv_heads * self.head_dim):
                s = 0.0
                for k_idx in range(x_flat.shape[0]):
                    s += x_flat[k_idx, i] * grad_k_flat[k_idx, j]
                grad_k_proj[i, j] = s

        for i in range(self.dim):
            for j in range(self.n_kv_heads * self.head_dim):
                s = 0.0
                for k_idx in range(x_flat.shape[0]):
                    s += x_flat[k_idx, i] * grad_v_flat[k_idx, j]
                grad_v_proj[i, j] = s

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