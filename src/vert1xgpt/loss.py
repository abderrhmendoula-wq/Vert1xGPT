"""
Loss functions for Vert1xGPT.

Implements:
- CrossEntropyLoss: Standard cross-entropy with logits
- ZLoss: Cross-entropy + log-sum-exp regularization (for stability)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np
from numba import njit, prange

from .tensor import Tensor


# =============================================================================
# Numba-accelerated loss computations
# =============================================================================

@njit(cache=True, fastmath=True)
def _cross_entropy_forward(logits: np.ndarray, targets: np.ndarray) -> float:
    """Cross entropy loss forward (numerically stable)."""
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
def _cross_entropy_backward(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Cross entropy loss backward."""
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
def _z_loss_forward(logits: np.ndarray, targets: np.ndarray, z_coeff: float) -> tuple:
    """Z-loss forward pass. Returns (loss, log_sum_exp)."""
    batch, seq, vocab = logits.shape
    logits_flat = logits.reshape(-1, vocab)
    targets_flat = targets.reshape(-1)

    max_logits = np.max(logits_flat, axis=1, keepdims=True)
    log_sum_exp = max_logits + np.log(np.sum(np.exp(logits_flat - max_logits), axis=1, keepdims=True))
    log_probs = logits_flat - log_sum_exp

    ce = -log_probs[np.arange(logits_flat.shape[0]), targets_flat].mean()
    z = z_coeff * (log_sum_exp ** 2).mean()

    return ce + z, log_sum_exp


@njit(cache=True, fastmath=True, parallel=True)
def _z_loss_backward(logits: np.ndarray, targets: np.ndarray, z_coeff: float, log_sum_exp: np.ndarray) -> np.ndarray:
    """Z-loss backward pass."""
    batch, seq, vocab = logits.shape
    logits_flat = logits.reshape(-1, vocab)
    targets_flat = targets.reshape(-1)

    # Softmax
    max_logits = np.max(logits_flat, axis=1, keepdims=True)
    exp_logits = np.exp(logits_flat - max_logits)
    softmax_out = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    # Cross entropy gradient
    ce_grad = softmax_out.copy()
    ce_grad[np.arange(logits_flat.shape[0]), targets_flat] -= 1.0

    # Z-loss gradient: 2 * z_coeff * log_sum_exp * softmax
    z_grad = 2 * z_coeff * log_sum_exp * softmax_out

    total_grad = (ce_grad + z_grad) / logits_flat.shape[0]
    return total_grad.reshape(batch, seq, vocab)


@njit(cache=True, fastmath=True)
def _label_smoothing_cross_entropy_forward(
    logits: np.ndarray, targets: np.ndarray, smoothing: float
) -> float:
    """Cross entropy with label smoothing."""
    batch, seq, vocab = logits.shape
    logits_flat = logits.reshape(-1, vocab)
    targets_flat = targets.reshape(-1)

    max_logits = np.max(logits_flat, axis=1, keepdims=True)
    log_sum_exp = max_logits + np.log(np.sum(np.exp(logits_flat - max_logits), axis=1, keepdims=True))
    log_probs = logits_flat - log_sum_exp

    # Label smoothing: (1 - smoothing) * one_hot + smoothing / vocab
    nll = -log_probs[np.arange(logits_flat.shape[0]), targets_flat]
    smooth_loss = -log_probs.mean(axis=1)

    loss = (1 - smoothing) * nll + smoothing * smooth_loss
    return float(loss.mean())


@njit(cache=True, fastmath=True, parallel=True)
def _label_smoothing_cross_entropy_backward(
    logits: np.ndarray, targets: np.ndarray, smoothing: float
) -> np.ndarray:
    """Cross entropy with label smoothing backward."""
    batch, seq, vocab = logits.shape
    logits_flat = logits.reshape(-1, vocab)
    targets_flat = targets.reshape(-1)

    grad = np.zeros_like(logits_flat)

    max_logits = np.max(logits_flat, axis=1, keepdims=True)
    exp_logits = np.exp(logits_flat - max_logits)
    softmax_out = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    for i in prange(logits_flat.shape[0]):
        grad[i] = softmax_out[i]
        # Label smoothing gradient
        grad[i] *= (1 - smoothing)
        grad[i] += smoothing / vocab
        grad[i, targets_flat[i]] -= (1 - smoothing)

    grad /= logits_flat.shape[0]
    return grad.reshape(batch, seq, vocab)


# =============================================================================
# Loss Classes
# =============================================================================

class CrossEntropyLoss:
    """
    Cross-entropy loss with logits (numerically stable).

    Combines log_softmax + nll_loss in one numerically stable operation.
    Supports label smoothing for regularization.
    """

    def __init__(self, label_smoothing: float = 0.0, ignore_index: int = -100):
        """
        Args:
            label_smoothing: Label smoothing factor (0 = no smoothing)
            ignore_index: Target value to ignore (no gradient)
        """
        self.label_smoothing = label_smoothing
        self.ignore_index = ignore_index
        self._cache = {]

    def __call__(self, logits: Tensor, targets: np.ndarray) -> Tensor:
        return self.forward(logits, targets)

    def forward(self, logits: Tensor, targets: np.ndarray) -> Tensor:
        """Compute loss."""
        if self.label_smoothing > 0:
            loss_val = _label_smoothing_cross_entropy_forward(logits._data, targets, self.label_smoothing)

            def _backward(grad: np.ndarray) -> np.ndarray:
                return _label_smoothing_cross_entropy_backward(
                    logits._data, targets, self.label_smoothing
                )
        else:
            loss_val = _cross_entropy_forward(logits._data, targets)
            self._cache = {'logits': logits._data, 'targets': targets]

            def _backward(grad: np.ndarray) -> np.ndarray:
                return _cross_entropy_backward(logits._data, targets)

        return Tensor(
            np.array(loss_val, dtype=np.float32),
            requires_grad=logits._requires_grad,
            _backward_fn=_backward,
             _prev=[logits],
            _op="cross_entropy"
        )

    def backward(self) -> np.ndarray:
        """Get gradient w.r.t logits (for manual backward)."""
        if self.label_smoothing > 0:
            return _label_smoothing_cross_entropy_backward(
                self._cache['logits'], self._cache['targets'], self.label_smoothing
            )
        else:
            return _cross_entropy_backward(self._cache['logits'], self._cache['targets'])


class ZLoss:
    """
    Z-Loss: CrossEntropy + log-sum-exp regularization.

    From "Z-Loss: A Simple and Efficient Regularization for Transformer Training"
    (Phuong & Hutter, 2022). Adds L2 penalty on log-sum-exp to improve stability.

    Loss = CE + z_coeff * (log_sum_exp)^2

    This helps prevent logits from growing too large, improving training stability
    especially for large models.
    """

    def __init__(self, z_coeff: float = 1e-4, ignore_index: int = -100):
        """
        Args:
            z_coeff: Coefficient for z-loss term (typically 1e-4)
            ignore_index: Target value to ignore
        """
        self.z_coeff = z_coeff
        self.ignore_index = ignore_index
        self._cache = {]

    def __call__(self, logits: Tensor, targets: np.ndarray) -> Tensor:
        return self.forward(logits, targets)

    def forward(self, logits: Tensor, targets: np.ndarray) -> Tensor:
        """Compute Z-loss."""
        loss_val, log_sum_exp = _z_loss_forward(logits._data, targets, self.z_coeff)
        self._cache = {'logits': logits._data, 'targets': targets, 'log_sum_exp': log_sum_exp]

        def _backward(grad: np.ndarray) -> np.ndarray:
            return _z_loss_backward(
                logits._data, targets, self.z_coeff, log_sum_exp
            )

        return Tensor(
            np.array(loss_val, dtype=np.float32),
            requires_grad=logits._requires_grad,
            _backward_fn=_backward,
             _prev=[logits],
            _op="z_loss"
        )

    def backward(self) -> np.ndarray:
        """Get gradient w.r.t logits."""
        return _z_loss_backward(
            self._cache['logits'], self._cache['targets'], self.z_coeff, self._cache['log_sum_exp']
        )


# =============================================================================
# Utility Functions
# =============================================================================

def perplexity(loss: float) -> float:
    """Convert cross-entropy loss to perplexity."""
    return np.exp(loss)


def accuracy(logits: np.ndarray, targets: np.ndarray, ignore_index: int = -100) -> float:
    """Compute token-level accuracy."""
    preds = np.argmax(logits, axis=-1)
    mask = targets != ignore_index
    if not mask.any():
        return 0.0
    return float((preds[mask] == targets[mask]).mean())


def top_k_accuracy(logits: np.ndarray, targets: np.ndarray, k: int = 5, ignore_index: int = -100) -> float:
    """Compute top-k accuracy."""
    top_k_preds = np.argsort(logits, axis=-1)[..., -k:]
    mask = targets != ignore_index
    if not mask.any():
        return 0.0

    targets_expanded = targets[..., None]
    correct = np.any(top_k_preds == targets_expanded, axis=-1)
    return float(correct[mask].mean())