#!/usr/bin/env python
"""
Tests for Tensor class and autograd operations.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pytest

from vert1xgpt import (
    Tensor, set_seed,
    numerical_gradient, check_gradient
)


def test_tensor_creation():
    """Test tensor creation."""
    # From list
    t = Tensor([1, 2, 3])
    assert t.shape == (3,)
    assert np.allclose(t._data, [1, 2, 3])

    # From numpy array
    arr = np.array([[1, 2], [3, 4]], dtype=np.float32)
    t = Tensor(arr)
    assert t.shape == (2, 2)
    assert np.allclose(t._data, arr)

    # With requires_grad
    t = Tensor([1.0, 2.0], requires_grad=True)
    assert t.requires_grad == True
    assert t.grad is None


def test_tensor_operations():
    """Test basic tensor operations."""
    set_seed(42)

    a = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    b = Tensor([4.0, 5.0, 6.0], requires_grad=True)

    # Addition
    c = a + b
    assert np.allclose(c._data, [5.0, 7.0, 9.0])

    # Multiplication
    c = a * b
    assert np.allclose(c._data, [4.0, 10.0, 18.0])

    # Subtraction
    c = a - b
    assert np.allclose(c._data, [-3.0, -3.0, -3.0])

    # Division
    c = a / b
    assert np.allclose(c._data, [0.25, 0.4, 0.5])

    # Scalar operations
    c = a + 10
    assert np.allclose(c._data, [11.0, 12.0, 13.0])

    c = a * 2
    assert np.allclose(c._data, [2.0, 4.0, 6.0])


def test_matmul():
    """Test matrix multiplication."""
    set_seed(42)

    a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    b = Tensor([[5.0, 6.0], [7.0, 8.0]], requires_grad=True)

    c = a @ b
    expected = np.array([[19.0, 22.0], [43.0, 50.0]])
    assert np.allclose(c._data, expected)


def test_activations():
    """Test activation functions."""
    set_seed(42)

    x = Tensor([-1.0, 0.0, 1.0, 2.0], requires_grad=True)

    # ReLU
    y = x.relu()
    assert np.allclose(y._data, [0.0, 0.0, 1.0, 2.0])

    # GELU
    y = x.gelu()
    # GELU(0) = 0, GELU(-1) ≈ -0.158, GELU(1) ≈ 0.841
    assert y._data[1] == 0.0

    # SiLU
    y = x.silu()
    assert np.allclose(y._data, x._data * (1 / (1 + np.exp(-x._data))))

    # Softmax
    x = Tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]], requires_grad=True)
    y = x.softmax(dim=-1)
    # Rows should sum to 1
    assert np.allclose(y._data.sum(axis=-1), [1.0, 1.0])


def test_reductions():
    """Test reduction operations."""
    set_seed(42)

    x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)

    # Sum
    y = x.sum()
    assert y._data == 10.0

    y = x.sum(axis=0)
    assert np.allclose(y._data, [4.0, 6.0])

    y = x.sum(axis=1)
    assert np.allclose(y._data, [3.0, 7.0])

    # Mean
    y = x.mean()
    assert y._data == 2.5

    # Max
    y = x.max()
    assert y._data == 4.0


def test_reshape_ops():
    """Test reshape operations."""
    set_seed(42)

    x = Tensor([[1, 2], [3, 4], [5, 6]], requires_grad=True)

    # Reshape
    y = x.reshape(2, 3)
    assert y.shape == (2, 3)

    # Transpose
    y = x.transpose()
    assert y.shape == (2, 3)

    # Squeeze/unsqueeze
    x = Tensor([[[1, 2]]])  # (1, 1, 2)
    y = x.squeeze()
    assert y.shape == (2,)

    y = x.squeeze(0)
    assert y.shape == (1, 2)


def test_gradient_flow():
    """Test gradient computation."""
    set_seed(42)

    x = Tensor([2.0, 3.0], requires_grad=True)
    y = (x * x).sum()  # y = x1^2 + x2^2
    y.backward()

    # dy/dx = 2*x
    assert np.allclose(x.grad, [4.0, 6.0])


def test_chain_rule():
    """Test chain rule in backprop."""
    set_seed(42)

    x = Tensor([2.0], requires_grad=True)
    y = x * 3  # y = 3x
    z = y * y  # z = 9x^2
    z.backward()

    # dz/dx = 18x = 36 at x=2
    assert np.allclose(x.grad, [36.0])


def test_gradient_checking():
    """Test gradient checking against numerical gradients."""
    set_seed(42)

    def fn(x):
        return (x * x).sum()

    x = Tensor(np.array([1.0, 2.0, 3.0]), requires_grad=True)
    y = fn(x)
    y.backward()

    # Numerical gradient - use adaptive epsilon
    def fn_np(x_np):
        return float(np.sum(x_np ** 2))

    num_grad = numerical_gradient(fn_np, x._data)

    assert check_gradient(x.grad, num_grad, rtol=1.5e-3, atol=1e-6)


def test_gradient_checking_matmul():
    """Test gradient checking for matmul."""
    set_seed(42)

    def fn(x):
        w = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]), requires_grad=False)
        return (x @ w).sum()

    x = Tensor(np.array([[1.0, 2.0]]), requires_grad=True)
    y = fn(x)
    y.backward()

    def fn_np(x_np):
        w = np.array([[1.0, 2.0], [3.0, 4.0]])
        return float(np.sum(x_np @ w))

    num_grad = numerical_gradient(fn_np, x._data)

    assert check_gradient(x.grad, num_grad, rtol=1e-3, atol=1e-6)


def test_gradient_checking_relu():
    """Test gradient checking for ReLU."""
    set_seed(42)

    def fn(x):
        return x.relu().sum()

    # Avoid x=0 where ReLU is not differentiable
    x = Tensor(np.array([-1.0, 0.5, 1.0, 2.0]), requires_grad=True)
    y = fn(x)
    y.backward()

    def fn_np(x_np):
        return float(np.sum(np.maximum(x_np, 0)))

    num_grad = numerical_gradient(fn_np, x._data)

    assert check_gradient(x.grad, num_grad, rtol=1.5e-3, atol=1e-6)


def test_gradient_checking_softmax():
    """Test gradient checking for softmax."""
    set_seed(42)

    def fn(x):
        return x.softmax(dim=-1).sum()

    x = Tensor(np.array([[1.0, 2.0, 3.0]]), requires_grad=True)
    y = fn(x)
    y.backward()

    def fn_np(x_np):
        e = np.exp(x_np - x_np.max(axis=-1, keepdims=True))
        return float(np.sum(e / e.sum(axis=-1, keepdims=True)))

    num_grad = numerical_gradient(fn_np, x._data, eps=1e-6)

    assert check_gradient(x.grad, num_grad, rtol=1e-3, atol=1e-5)


def test_no_grad_context():
    """Test no_grad context manager."""
    set_seed(42)

    x = Tensor([1.0, 2.0], requires_grad=True)

    with Tensor.no_grad():
        y = x * 2
        assert y.requires_grad == False

    y = x * 2
    assert y.requires_grad == True


def test_detach():
    """Test detach operation."""
    set_seed(42)

    x = Tensor([1.0, 2.0], requires_grad=True)
    y = x.detach()

    assert y.requires_grad == False
    assert np.allclose(y._data, x._data)

    # Modifying detached tensor shouldn't affect original
    y._data[0] = 100
    assert x._data[0] == 100  # Shares memory!


def test_broadcasting():
    """Test broadcasting in operations."""
    set_seed(42)

    a = Tensor([[1.0], [2.0]], requires_grad=True)  # (2, 1)
    b = Tensor([10.0, 20.0], requires_grad=True)    # (2,)

    c = a + b  # Should broadcast to (2, 2)
    assert c.shape == (2, 2)

    expected = np.array([[11.0, 21.0], [12.0, 22.0]])
    assert np.allclose(c._data, expected)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])