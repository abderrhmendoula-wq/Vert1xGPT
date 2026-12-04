"""
Tensor class with automatic differentiation (autograd) and Numba acceleration.
This is the core of Vert1xGPT - a minimal autograd engine inspired by micrograd
but optimized with Numba JIT compilation for numerical operations.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple, List, Union, Any
from contextlib import contextmanager
import numpy as np
from numba import njit, prange
import weakref
# =============================================================================
# Numba-accelerated primitive operations
# =============================================================================
@njit(cache=True, fastmath=True)
def _matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrix multiplication with Numba acceleration."""
    return a @ b
@njit(cache=True, fastmath=True)
def _add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise addition."""
    return a + b
@njit(cache=True, fastmath=True)
def _mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise multiplication."""
    return a * b
@njit(cache=True, fastmath=True)
def _relu(x: np.ndarray) -> np.ndarray:
    """ReLU activation."""
    return np.maximum(x, 0)
@njit(cache=True, fastmath=True)
def _gelu(x: np.ndarray) -> np.ndarray:
    """GELU activation (approximate)."""
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))
@njit(cache=True, fastmath=True)
def _silu(x: np.ndarray) -> np.ndarray:
    """SiLU (Swish) activation: x * sigmoid(x)."""
    return x / (1 + np.exp(-x))
@njit(cache=True, fastmath=True)
def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax - Numba compatible version (last axis only)."""
    # For Numba compatibility, we only support axis=-1 (last dimension)
    # Reshape to 2D if needed, apply softmax, reshape back
    orig_shape = x.shape
    if x.ndim > 1:
        x = x.reshape(-1, orig_shape[-1])

    # Apply softmax on last dimension - manual implementation for Numba
    n_rows, n_cols = x.shape
    result = np.empty_like(x)
    for i in range(n_rows):
        # Find max for numerical stability
        row_max = x[i, 0]
        for j in range(1, n_cols):
            if x[i, j] > row_max:
                row_max = x[i, j]

        # Compute exp and sum
        exp_sum = 0.0
        for j in range(n_cols):
            val = np.exp(x[i, j] - row_max)
            result[i, j] = val
            exp_sum += val

        # Normalize
        for j in range(n_cols):
            result[i, j] /= exp_sum

    # Reshape back to original shape
    return result.reshape(orig_shape)
@njit(cache=True, fastmath=True)
def _cross_entropy_loss(logits: np.ndarray, targets: np.ndarray) -> float:
    """Cross entropy loss with logits (numerically stable)."""
    # logits: (batch, seq, vocab), targets: (batch, seq)
    batch, seq, vocab = logits.shape
    logits_flat = logits.reshape(-1, vocab)
    targets_flat = targets.reshape(-1)
    # Log softmax
    max_logits = np.max(logits_flat, axis=1, keepdims=True)
    log_sum_exp = max_logits + np.log(np.sum(np.exp(logits_flat - max_logits), axis=1, keepdims=True))
    log_probs = logits_flat - log_sum_exp
    # NLL loss
    nll = -log_probs[np.arange(logits_flat.shape[0]), targets_flat]
    return float(np.mean(nll))
@njit(cache=True, fastmath=True, parallel=True)
def _cross_entropy_grad(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Gradient of cross entropy loss w.r.t logits."""
    batch, seq, vocab = logits.shape
    logits_flat = logits.reshape(-1, vocab)
    targets_flat = targets.reshape(-1)
    grad = np.zeros_like(logits_flat)
    # Softmax
    max_logits = np.max(logits_flat, axis=1, keepdims=True)
    exp_logits = np.exp(logits_flat - max_logits)
    softmax_out = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    # Gradient: softmax - one_hot
    for i in prange(logits_flat.shape[0]):
        grad[i] = softmax_out[i]
        grad[i, targets_flat[i]] -= 1.0
    grad /= logits_flat.shape[0]
    return grad.reshape(batch, seq, vocab)
@njit(cache=True, fastmath=True)
def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """RMSNorm: x * weight / sqrt(mean(x^2) + eps)"""
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * weight
@njit(cache=True, fastmath=True)
def _rms_norm_grad(x: np.ndarray, weight: np.ndarray, grad_out: np.ndarray, eps: float = 1e-6) -> tuple:
    """Gradient of RMSNorm."""
    # x: (..., d), weight: (d,), grad_out: (..., d)
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    x_normalized = x / rms
    # grad_weight = sum(grad_out * x_normalized, axis=all_but_last)
    grad_weight = np.sum(grad_out * x_normalized, axis=tuple(range(grad_out.ndim - 1)))
    # grad_x = (grad_out * weight - x_normalized * mean(grad_out * weight * x_normalized)) / rms
    grad_x_normalized = grad_out * weight
    mean_term = np.mean(grad_x_normalized * x_normalized, axis=-1, keepdims=True)
    grad_x = (grad_x_normalized - x_normalized * mean_term) / rms
    return grad_x, grad_weight
@njit(cache=True, fastmath=True)
def _rope_angles(dim: int, base: float = 10000.0) -> np.ndarray:
    """Precompute RoPE angles (inverse frequencies)."""
    # theta_i = base^(-2i/d) for i in [0, d/2)
    inv_freq = 1.0 / (base ** (np.arange(0, dim, 2) / dim))
    return inv_freq
@njit(cache=True, fastmath=True)
def _apply_rope(x: np.ndarray, inv_freq: np.ndarray, offset: int = 0) -> np.ndarray:
    """Apply Rotary Positional Embedding to last dimension."""
    # x: (..., seq_len, dim), dim must be even
    seq_len, dim = x.shape[-2], x.shape[-1]
    half_dim = dim // 2
    # Create position indices
    positions = np.arange(offset, offset + seq_len, dtype=np.float32)
    # (seq_len, half_dim)
    angles = positions[:, None] * inv_freq[None, :]
    cos = np.cos(angles)
    sin = np.sin(angles)
    # Split x into two halves
    x1 = x[..., :half_dim]
    x2 = x[..., half_dim:]
    # Rotate: [x1, x2] -> [x1*cos - x2*sin, x1*sin + x2*cos]
    x_rotated_1 = x1 * cos - x2 * sin
    x_rotated_2 = x1 * sin + x2 * cos
    # Combine
    result = np.empty_like(x)
    result[..., :half_dim] = x_rotated_1
    result[..., half_dim:] = x_rotated_2
    return result
# =============================================================================
# Autograd Engine
# =============================================================================
@dataclass
class Function:
    """Represents a differentiable operation in the computation graph."""
    forward_fn: Callable
    backward_fn: Callable
    args: tuple = field(default_factory=tuple)
    kwargs: dict = field(default_factory=dict)
    saved_tensors: tuple = field(default_factory=tuple)
    requires_grad: bool = True
    def forward(self) -> np.ndarray:
        return self.forward_fn(*self.args, **self.kwargs)
    def backward(self, grad: np.ndarray) -> tuple:
        return self.backward_fn(grad, *self.saved_tensors)
class Tensor:
    """
    Tensor with automatic differentiation support.
    Features:
    - NumPy-like API
    - Autograd with dynamic computation graph
    - Numba-accelerated operations
    - Gradient accumulation
    - Shape broadcasting support
    """
    __slots__ = ('_data', '_grad', '_requires_grad', '_backward_fn', '_prev', '_op', '_shape')
    def __init__(
        self,
        data: Union[np.ndarray, list, float, int, np.generic],
        requires_grad: bool = False,
        _backward_fn: Optional[Callable] = None,
        _prev: Optional[List[Tensor]] = None,
        _op: str = ""
    ):
        if isinstance(data, (list, float, int, np.generic)):
            data = np.array(data, dtype=np.float32)
        elif not isinstance(data, np.ndarray):
            raise TypeError(f"Expected np.ndarray, list, or scalar, got {type(data)}")
        self._data = data.astype(np.float32, copy=False)
        self._grad = None
        # Check no_grad context
        if Tensor._no_grad_context:
            self._requires_grad = False
        else:
            self._requires_grad = requires_grad
        self._backward_fn = _backward_fn
        self._prev = _prev if _prev is not None else []
        self._op = _op
        self._shape = self._data.shape

    _no_grad_context = False

    @classmethod
    @contextmanager
    def no_grad(cls):
        """Context manager to disable gradient computation."""
        old = cls._no_grad_context
        cls._no_grad_context = True
        try:
            yield
        finally:
            cls._no_grad_context = old
    @property
    def data(self) -> np.ndarray:
        return self._data
    @property
    def grad(self) -> Optional[np.ndarray]:
        return self._grad
    @property
    def requires_grad(self) -> bool:
        return self._requires_grad

    @requires_grad.setter
    def requires_grad(self, value: bool) -> None:
        self._requires_grad = value

    @property
    def shape(self) -> tuple:
        return self._shape
    @property
    def ndim(self) -> int:
        return self._data.ndim
    @property
    def size(self) -> int:
        return self._data.size
    def __repr__(self) -> str:
        req = " (req_grad)" if self._requires_grad else ""
        return f"Tensor(shape={self._shape}, dtype={self._data.dtype}{req})"
    # -------------------------------------------------------------------------
    # Gradient management
    # -------------------------------------------------------------------------
    def zero_grad(self) -> None:
        """Zero out gradients."""
        if self._grad is not None:
            self._grad.fill(0.0)
    def backward(self, grad: Optional[np.ndarray] = None) -> None:
        """
        Compute gradients via reverse-mode autodiff.
        Args:
            grad: Initial gradient (default: ones for scalar outputs)
        """
        if not self._requires_grad:
            return
        if grad is None:
            if self._data.size != 1:
                raise RuntimeError("grad can be omitted only for scalar outputs")
            grad = np.ones_like(self._data)
        # Topological sort
        topo = []
        visited = set()
        def build_topo(t: Tensor) -> None:
            if id(t) not in visited:
                visited.add(id(t))
                for prev in t._prev:
                    build_topo(prev)
                topo.append(t)
        build_topo(self)
        # Initialize output gradient
        self._grad = grad
        # Backward pass
        for t in reversed(topo):
            if t._backward_fn is not None:
                grads = t._backward_fn(t._grad)
                if not isinstance(grads, tuple):
                    grads = (grads,)
                for prev, g in zip(t._prev, grads):
                    if prev._grad is None:
                        prev._grad = g.copy() if hasattr(g, 'copy') else np.array(g)
                    else:
                        prev._grad = prev._grad + g
    # -------------------------------------------------------------------------
    # Factory methods
    # -------------------------------------------------------------------------
    @classmethod
    def zeros(cls, shape: tuple, requires_grad: bool = False) -> Tensor:
        return cls(np.zeros(shape, dtype=np.float32), requires_grad=requires_grad)
    @classmethod
    def ones(cls, shape: tuple, requires_grad: bool = False) -> Tensor:
        return cls(np.ones(shape, dtype=np.float32), requires_grad=requires_grad)
    @classmethod
    def randn(cls, shape: tuple, requires_grad: bool = False, std: float = 1.0) -> Tensor:
        return cls(np.random.randn(*shape).astype(np.float32) * std, requires_grad=requires_grad)
    @classmethod
    def uniform(cls, shape: tuple, low: float = -1.0, high: float = 1.0, requires_grad: bool = False) -> Tensor:
        return cls(np.random.uniform(low, high, shape).astype(np.float32), requires_grad=requires_grad)
    @classmethod
    def from_numpy(cls, arr: np.ndarray, requires_grad: bool = False) -> Tensor:
        return cls(arr.astype(np.float32, copy=False), requires_grad=requires_grad)
    # -------------------------------------------------------------------------
    # NumPy-like operations with autograd
    # -------------------------------------------------------------------------
    def __add__(self, other: Union[Tensor, np.ndarray, float, int]) -> Tensor:
        other = other if isinstance(other, Tensor) else Tensor(np.array(other, dtype=np.float32))
        def _backward(grad: np.ndarray) -> tuple:
            grad_self = _unbroadcast(grad, self._data.shape)
            grad_other = _unbroadcast(grad, other._data.shape)
            return grad_self, grad_other
        out = Tensor(
            _add(self._data, other._data),
            requires_grad=self._requires_grad or other._requires_grad,
            _backward_fn=_backward,
            _prev=[self, other],
            _op="+"
        )
        return out
    def __radd__(self, other: Union[np.ndarray, float, int]) -> Tensor:
        return self.__add__(other)
    def __mul__(self, other: Union[Tensor, np.ndarray, float, int]) -> Tensor:
        other = other if isinstance(other, Tensor) else Tensor(np.array(other, dtype=np.float32))
        def _backward(grad: np.ndarray) -> tuple:
            grad_self = _unbroadcast(grad * other._data, self._data.shape)
            grad_other = _unbroadcast(grad * self._data, other._data.shape)
            return grad_self, grad_other
        out = Tensor(
            _mul(self._data, other._data),
            requires_grad=self._requires_grad or other._requires_grad,
            _backward_fn=_backward,
            _prev=[self, other],
            _op="*"
        )
        return out
    def __rmul__(self, other: Union[np.ndarray, float, int]) -> Tensor:
        return self.__mul__(other)
    def __sub__(self, other: Union[Tensor, np.ndarray, float, int]) -> Tensor:
        other = other if isinstance(other, Tensor) else Tensor(np.array(other, dtype=np.float32))
        def _backward(grad: np.ndarray) -> tuple:
            grad_self = _unbroadcast(grad, self._data.shape)
            grad_other = _unbroadcast(-grad, other._data.shape)
            return grad_self, grad_other
        out = Tensor(
            _add(self._data, -other._data),
            requires_grad=self._requires_grad or other._requires_grad,
            _backward_fn=_backward,
            _prev=[self, other],
            _op="-"
        )
        return out
    def __rsub__(self, other: Union[np.ndarray, float, int]) -> Tensor:
        return Tensor(np.array(other, dtype=np.float32)) - self
    def __truediv__(self, other: Union[Tensor, np.ndarray, float, int]) -> Tensor:
        other = other if isinstance(other, Tensor) else Tensor(np.array(other, dtype=np.float32))
        def _backward(grad: np.ndarray) -> tuple:
            grad_self = _unbroadcast(grad / other._data, self._data.shape)
            grad_other = _unbroadcast(-grad * self._data / (other._data * other._data), other._data.shape)
            return grad_self, grad_other
        out = Tensor(
            self._data / other._data,
            requires_grad=self._requires_grad or other._requires_grad,
            _backward_fn=_backward,
            _prev=[self, other],
            _op="/"
        )
        return out
    def __rtruediv__(self, other: Union[np.ndarray, float, int]) -> Tensor:
        return Tensor(np.array(other, dtype=np.float32)) / self
    def __matmul__(self, other: Tensor) -> Tensor:
        if not isinstance(other, Tensor):
            other = Tensor(np.array(other, dtype=np.float32))
        def _backward(grad: np.ndarray) -> tuple:
            grad_a = _matmul(grad, np.swapaxes(other._data, -1, -2))
            grad_b = _matmul(np.swapaxes(self._data, -1, -2), grad)
            return _unbroadcast(grad_a, self._data.shape), _unbroadcast(grad_b, other._data.shape)
        out = Tensor(
            _matmul(self._data, other._data),
            requires_grad=self._requires_grad or other._requires_grad,
            _backward_fn=_backward,
            _prev=[self, other],
            _op="@"
        )
        return out
    def relu(self) -> Tensor:
        def _backward(grad: np.ndarray) -> np.ndarray:
            return grad * (self._data > 0).astype(np.float32)
        return Tensor(
            _relu(self._data),
            requires_grad=self._requires_grad,
            _backward_fn=_backward,
            _prev=[self],
            _op="relu"
        )
    def gelu(self) -> Tensor:
        def _backward(grad: np.ndarray) -> np.ndarray:
            x = self._data
            sqrt_2_over_pi = np.sqrt(2 / np.pi)
            x3 = x * x * x
            inner = sqrt_2_over_pi * (x + 0.044715 * x3)
            tanh_inner = np.tanh(inner)
            cosh2_inner = 1 - tanh_inner * tanh_inner
            gelu_grad = 0.5 * (1 + tanh_inner) + 0.5 * x * cosh2_inner * sqrt_2_over_pi * (1 + 3 * 0.044715 * x * x)
            return grad * gelu_grad
        return Tensor(
            _gelu(self._data),
            requires_grad=self._requires_grad,
            _backward_fn=_backward,
            _prev=[self],
            _op="gelu"
        )
    def silu(self) -> Tensor:
        def _backward(grad: np.ndarray) -> np.ndarray:
            x = self._data
            sigmoid = 1 / (1 + np.exp(-x))
            silu_grad = sigmoid + x * sigmoid * (1 - sigmoid)
            return grad * silu_grad
        return Tensor(
            _silu(self._data),
            requires_grad=self._requires_grad,
            _backward_fn=_backward,
            _prev=[self],
            _op="silu"
        )
    def softmax(self, axis: int = -1, dim: Optional[int] = None) -> Tensor:
        if dim is not None:
            axis = dim
        def _backward(grad: np.ndarray) -> np.ndarray:
            s = _softmax(self._data, axis=axis)
            return grad * s - s * np.sum(grad * s, axis=axis, keepdims=True)
        return Tensor(
            _softmax(self._data, axis),
            requires_grad=self._requires_grad,
            _backward_fn=_backward,
            _prev=[self],
            _op="softmax"
        )
    def rms_norm(self, weight: Tensor, eps: float = 1e-6) -> Tensor:
        def _backward(grad: np.ndarray) -> tuple:
            grad_x, grad_w = _rms_norm_grad(self._data, weight._data, grad, eps)
            return _unbroadcast(grad_x, self._data.shape), _unbroadcast(grad_w, weight._data.shape)
        return Tensor(
            _rms_norm(self._data, weight._data, eps),
            requires_grad=self._requires_grad or weight._requires_grad,
            _backward_fn=_backward,
            _prev=[self, weight],
            _op="rms_norm"
        )
    def transpose(self, *axes: int) -> Tensor:
        if not axes:
            axes = tuple(reversed(range(self.ndim)))
        def _backward(grad: np.ndarray) -> np.ndarray:
            return np.transpose(grad, np.argsort(axes))
        return Tensor(
            np.transpose(self._data, axes),
            requires_grad=self._requires_grad,
            _backward_fn=_backward,
            _prev=[self],
            _op="transpose"
        )
    def reshape(self, *shape: int) -> Tensor:
        def _backward(grad: np.ndarray) -> np.ndarray:
            return grad.reshape(self._data.shape)
        return Tensor(
            self._data.reshape(shape),
            requires_grad=self._requires_grad,
            _backward_fn=_backward,
            _prev=[self],
            _op="reshape"
        )
    def squeeze(self, axis: Optional[int] = None) -> Tensor:
        def _backward(grad: np.ndarray) -> np.ndarray:
            if axis is None:
                return grad.reshape(self._data.shape)
            return np.expand_dims(grad, axis)
        return Tensor(
            np.squeeze(self._data, axis=axis),
            requires_grad=self._requires_grad,
            _backward_fn=_backward,
            _prev=[self],
            _op="squeeze"
        )
    def unsqueeze(self, axis: int) -> Tensor:
        def _backward(grad: np.ndarray) -> np.ndarray:
            return np.squeeze(grad, axis=axis)
        return Tensor(
            np.expand_dims(self._data, axis=axis),
            requires_grad=self._requires_grad,
            _backward_fn=_backward,
            _prev=[self],
            _op="unsqueeze"
        )
    def sum(self, axis: Optional[int] = None, keepdims: bool = False) -> Union[Tensor, np.float32]:
        def _backward(grad: np.ndarray) -> np.ndarray:
            if axis is None:
                return np.broadcast_to(grad, self._data.shape)
            if not keepdims:
                grad = np.expand_dims(grad, axis)
            return np.broadcast_to(grad, self._data.shape)
        return Tensor(
            np.sum(self._data, axis=axis, keepdims=keepdims),
            requires_grad=self._requires_grad,
            _backward_fn=_backward,
             _prev=[self],
            _op="sum"
        )
    def mean(self, axis: Optional[int] = None, keepdims: bool = False) -> Tensor:
        def _backward(grad: np.ndarray) -> np.ndarray:
            if axis is None:
                n = self._data.size
            else:
                n = self._data.shape[axis] if not keepdims else 1
            if not keepdims and axis is not None:
                grad = np.expand_dims(grad, axis)
            return np.broadcast_to(grad / n, self._data.shape)
        return Tensor(
            np.mean(self._data, axis=axis, keepdims=keepdims),
            requires_grad=self._requires_grad,
            _backward_fn=_backward,
            _prev=[self],
            _op="mean"
        )
    def max(self, axis: Optional[int] = None, keepdims: bool = False) -> Tensor:
        def _backward(grad: np.ndarray) -> np.ndarray:
            # Gradient flows only to max elements
            max_mask = (self._data == np.max(self._data, axis=axis, keepdims=True)).astype(np.float32)
            if not keepdims and axis is not None:
                grad = np.expand_dims(grad, axis)
            # Divide by count of max elements to handle ties
            max_count = np.sum(max_mask, axis=axis, keepdims=True) if not keepdims and axis is not None else np.sum(max_mask, axis=axis, keepdims=True)
            max_count = np.where(max_count == 0, 1, max_count)
            return np.broadcast_to(grad * max_mask / max_count, self._data.shape)
        return Tensor(
            np.max(self._data, axis=axis, keepdims=keepdims),
            requires_grad=self._requires_grad,
            _backward_fn=_backward,
            _prev=[self],
            _op="max"
        )
    # -------------------------------------------------------------------------
    # Indexing
    # -------------------------------------------------------------------------
    def __getitem__(self, key) -> Tensor:
        def _backward(grad: np.ndarray) -> np.ndarray:
            grad_full = np.zeros_like(self._data)
            grad_full[key] = grad
            return grad_full
        return Tensor(
            self._data[key],
            requires_grad=self._requires_grad,
            _backward_fn=_backward,
             _prev=[self],
            _op="getitem"
        )
    # -------------------------------------------------------------------------
    # Utility
    # -------------------------------------------------------------------------
    def numpy(self) -> np.ndarray:
        return self._data.copy()
    def detach(self) -> Tensor:
        return Tensor(self._data, requires_grad=False)
    def item(self) -> float:
        return self._data.item()
def _unbroadcast(grad: np.ndarray, target_shape: tuple) -> np.ndarray:
    """Handle gradient broadcasting - sum over broadcasted dimensions."""
    # Add leading dimensions if needed
    while grad.ndim > len(target_shape):
        grad = grad.sum(axis=0)
    # Sum over broadcasted dimensions (where target_shape has 1)
    for i, (g_dim, t_dim) in enumerate(zip(grad.shape, target_shape)):
        if g_dim != t_dim and t_dim == 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad
# =============================================================================
# Loss Functions (standalone for flexibility)
# =============================================================================
def cross_entropy_loss(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Cross entropy loss with autograd support."""
    def _backward(grad: np.ndarray) -> np.ndarray:
        return _cross_entropy_grad(logits._data, targets)
    loss_val = _cross_entropy_loss(logits._data, targets)
    return Tensor(
        np.array(loss_val, dtype=np.float32),
        requires_grad=logits._requires_grad,
        _backward_fn=_backward,
         _prev=[logits],
        _op="cross_entropy"
    )
def z_loss(logits: Tensor, targets: np.ndarray, z_coeff: float = 1e-4) -> Tensor:
    """Z-Loss (log-sum-exp regularization) + CrossEntropy."""
    def _backward(grad: np.ndarray) -> np.ndarray:
        batch, seq, vocab = logits._data.shape
        logits_flat = logits._data.reshape(-1, vocab)
        targets_flat = targets.reshape(-1)
        max_logits = np.max(logits_flat, axis=1, keepdims=True)
        log_sum_exp = max_logits + np.log(np.sum(np.exp(logits_flat - max_logits), axis=1, keepdims=True))
        log_probs = logits_flat - log_sum_exp
        # Cross entropy gradient
        exp_logits = np.exp(logits_flat - max_logits)
        softmax_out = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        ce_grad = softmax_out.copy()
        ce_grad[np.arange(logits_flat.shape[0]), targets_flat] -= 1.0
        # Z-loss gradient: 2 * z_coeff * log_sum_exp * softmax
        z_grad = 2 * z_coeff * log_sum_exp * softmax_out
        total_grad = (ce_grad + z_grad) / logits_flat.shape[0]
        return total_grad.reshape(batch, seq, vocab)
    batch, seq, vocab = logits._data.shape
    logits_flat = logits._data.reshape(-1, vocab)
    targets_flat = targets.reshape(-1)
    max_logits = np.max(logits_flat, axis=1, keepdims=True)
    log_sum_exp = max_logits + np.log(np.sum(np.exp(logits_flat - max_logits), axis=1, keepdims=True))
    log_probs = logits_flat - log_sum_exp
    ce = -log_probs[np.arange(logits_flat.shape[0]), targets_flat].mean()
    z = z_coeff * (log_sum_exp ** 2).mean()
    return Tensor(
        np.array(ce + z, dtype=np.float32),
        requires_grad=logits._requires_grad,
        _backward_fn=_backward,
         _prev=[logits],
        _op="z_loss"
    )
