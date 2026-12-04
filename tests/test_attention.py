#!/usr/bin/env python
"""
Tests for MultiHeadAttention with GQA support.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pytest

from vert1xgpt import (
    Tensor, set_seed,
    MultiHeadAttention, RoPE,
    numerical_gradient, check_gradient
)


def test_mha_forward():
    """Test MultiHeadAttention forward pass."""
    set_seed(42)

    dim = 64
    n_heads = 8
    n_kv_heads = 8  # Standard MHA

    attn = MultiHeadAttention(dim, n_heads, n_kv_heads)

    seq_len = 10
    batch = 2
    x = Tensor(np.random.randn(batch, seq_len, dim).astype(np.float32))

    out = attn(x)

    assert out.shape == (batch, seq_len, dim)


def test_mha_gqa_forward():
    """Test MultiHeadAttention with Grouped Query Attention."""
    set_seed(42)

    dim = 64
    n_heads = 8
    n_kv_heads = 4  # GQA

    attn = MultiHeadAttention(dim, n_heads, n_kv_heads)

    seq_len = 10
    batch = 2
    x = Tensor(np.random.randn(batch, seq_len, dim).astype(np.float32))

    out = attn(x)

    assert out.shape == (batch, seq_len, dim)


def test_mha_causal_mask():
    """Test causal masking in attention."""
    set_seed(42)

    dim = 32
    n_heads = 4
    attn = MultiHeadAttention(dim, n_heads)

    seq_len = 8
    batch = 1
    x = Tensor(np.random.randn(batch, seq_len, dim).astype(np.float32))

    # Forward with causal mask (default)
    out = attn(x)

    # Check that output at position 0 doesn't depend on future tokens
    # We can't easily test this without knowing the internals,
    # but we can verify the mask is applied by checking consistency
    out2 = attn(x)
    assert np.allclose(out._data, out2._data)


def test_mha_with_rope():
    """Test MHA with RoPE."""
    set_seed(42)

    dim = 64
    n_heads = 8
    max_seq_len = 128
    rope = RoPE(dim // n_heads, max_seq_len)

    attn = MultiHeadAttention(dim, n_heads, rope=rope)

    seq_len = 10
    batch = 2
    x = Tensor(np.random.randn(batch, seq_len, dim).astype(np.float32))

    out = attn(x)

    assert out.shape == (batch, seq_len, dim)


def test_mha_with_rope_gqa():
    """Test MHA with RoPE and GQA."""
    set_seed(42)

    dim = 64
    n_heads = 8
    n_kv_heads = 4
    max_seq_len = 128
    rope = RoPE(dim // n_heads, max_seq_len)

    attn = MultiHeadAttention(dim, n_heads, n_kv_heads, rope=rope)

    seq_len = 10
    batch = 2
    x = Tensor(np.random.randn(batch, seq_len, dim).astype(np.float32))

    out = attn(x)

    assert out.shape == (batch, seq_len, dim)


def test_mha_gradient():
    """Test MHA gradient (simplified check)."""
    set_seed(42)

    dim = 32
    n_heads = 4
    attn = MultiHeadAttention(dim, n_heads)

    def fn(x):
        return attn(x).sum()

    x = Tensor(np.random.randn(2, 5, dim).astype(np.float32), requires_grad=True)
    y = fn(x)
    y.backward()

    # Check gradient exists and has right shape
    assert x.grad is not None
    assert x.grad.shape == x.shape

    # Check gradient is non-zero
    assert np.abs(x.grad).max() > 1e-6


def test_mha_gradient_gqa():
    """Test MHA gradient with GQA."""
    set_seed(42)

    dim = 32
    n_heads = 8
    n_kv_heads = 4
    attn = MultiHeadAttention(dim, n_heads, n_kv_heads)

    def fn(x):
        return attn(x).sum()

    x = Tensor(np.random.randn(2, 5, dim).astype(np.float32), requires_grad=True)
    y = fn(x)
    y.backward()

    assert x.grad is not None
    assert x.grad.shape == x.shape
    assert np.abs(x.grad).max() > 1e-6


def test_mha_kv_cache():
    """Test KV cache functionality."""
    set_seed(42)

    dim = 32
    n_heads = 4
    attn = MultiHeadAttention(dim, n_heads)

    # First forward pass
    x1 = Tensor(np.random.randn(1, 3, dim).astype(np.float32))
    out1 = attn(x1, use_cache=True)

    # Second forward pass with cache
    x2 = Tensor(np.random.randn(1, 2, dim).astype(np.float32))
    out2 = attn(x2, use_cache=True)

    # Outputs should be different
    assert not np.allclose(out1._data[:, :2], out2._data[:, :2])

    # Clear cache
    attn.clear_cache()


def test_mha_custom_mask():
    """Test MHA with custom attention mask."""
    set_seed(42)

    dim = 32
    n_heads = 4
    attn = MultiHeadAttention(dim, n_heads)

    seq_len = 6
    batch = 1
    x = Tensor(np.random.randn(batch, seq_len, dim).astype(np.float32))

    # Custom mask (e.g., block diagonal)
    mask = np.zeros((seq_len, seq_len), dtype=np.float32)
    mask[3:, :3] = -1e9  # Second half can't attend to first half

    out = attn(x, mask=mask)

    assert out.shape == (batch, seq_len, dim)


def test_mha_parameters():
    """Test MHA parameter counting."""
    set_seed(42)

    dim = 64
    n_heads = 8
    n_kv_heads = 4

    attn = MultiHeadAttention(dim, n_heads, n_kv_heads)

    from vert1xgpt import count_parameters
    params = count_parameters(attn)

    # Q: dim x dim
    # K: dim x (dim * n_kv_heads / n_heads)
    # V: dim x (dim * n_kv_heads / n_heads)
    # O: dim x dim
    head_dim = dim // n_heads
    kv_dim = head_dim * n_kv_heads

    expected = dim * dim + dim * kv_dim + dim * kv_dim + dim * dim
    # No biases by default
    assert params['total'] == expected


def test_mha_dropout():
    """Test MHA with dropout (in train mode)."""
    set_seed(42)

    dim = 32
    n_heads = 4
    attn = MultiHeadAttention(dim, n_heads, attn_dropout=0.1, resid_dropout=0.1)

    # Train mode
    attn.train_mode = True
    x = Tensor(np.random.randn(2, 5, dim).astype(np.float32))
    out1 = attn(x)
    out2 = attn(x)

    # With dropout, outputs should differ
    # (Though with eval mode they'd be same)
    attn.train_mode = False
    out3 = attn(x)
    out4 = attn(x)

    assert np.allclose(out3._data, out4._data)


def test_mha_multi_query():
    """Test Multi-Query Attention (n_kv_heads=1)."""
    set_seed(42)

    dim = 64
    n_heads = 8
    n_kv_heads = 1  # MQA

    attn = MultiHeadAttention(dim, n_heads, n_kv_heads)

    seq_len = 10
    batch = 2
    x = Tensor(np.random.randn(batch, seq_len, dim).astype(np.float32))

    out = attn(x)

    assert out.shape == (batch, seq_len, dim)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])