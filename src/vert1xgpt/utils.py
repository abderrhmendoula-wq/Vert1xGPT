"""
Utility functions for Vert1xGPT.
"""

from __future__ import annotations
import numpy as np
import random
import os
from typing import Optional, Union, List, Dict, Any
from contextlib import contextmanager


# =============================================================================
# Reproducibility
# =============================================================================

def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

    # Try to set numba seed if available
    try:
        from numba import config
        config.NUMBA_NUM_THREADS = 1  # Deterministic threading
    except ImportError:
        pass


@contextmanager
def temp_seed(seed: int):
    """Context manager for temporary seed."""
    state_np = np.random.get_state()
    state_rand = random.getstate()
    try:
        set_seed(seed)
        yield
    finally:
        np.random.set_state(state_np)
        random.setstate(state_rand)


# =============================================================================
# Parameter Counting & Model Info
# =============================================================================

def count_parameters(model: Any, trainable_only: bool = True) -> Dict[str, int]:
    """
    Count model parameters.

    Returns dict with total, trainable, non_trainable counts.
    """
    total = 0
    trainable = 0

    if hasattr(model, 'parameters'):
        params = model.parameters()
    elif hasattr(model, '__dict__'):
        # Try to find tensors in model
        params = []
        for attr_name in dir(model):
            attr = getattr(model, attr_name)
            if hasattr(attr, '_data') and hasattr(attr, 'requires_grad'):
                params.append(attr)
            elif isinstance(attr, (list, tuple)):
                for item in attr:
                    if hasattr(item, '_data') and hasattr(item, 'requires_grad'):
                        params.append(item)
    else:
        return {'total': 0, 'trainable': 0, 'non_trainable': 0}

    for p in params:
        if hasattr(p, '_data'):
            n = p._data.size
            total += n
            if getattr(p, 'requires_grad', True):
                trainable += n

    return {
        'total': total,
        'trainable': trainable,
        'non_trainable': total - trainable
    }


def format_number(n: Union[int, float]) -> str:
    """Format number with SI suffixes (K, M, B)."""
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    elif n >= 1e6:
        return f"{n / 1e6:.2f}M"
    elif n >= 1e3:
        return f"{n / 1e3:.2f}K"
    else:
        return str(n)


def model_summary(model: Any) -> str:
    """Generate a model summary string."""
    counts = count_parameters(model)
    lines = [
        "=" * 60,
        "Model Summary",
        "=" * 60,
        f"Total Parameters:      {format_number(counts['total']):>12}",
        f"Trainable Parameters:  {format_number(counts['trainable']):>12}",
        f"Non-trainable:         {format_number(counts['non_trainable']):>12}",
        "=" * 60,
    ]
    return "\n".join(lines)


# =============================================================================
# Data Utilities
# =============================================================================

def get_batches(
    batch_size: int,
    *arrays: np.ndarray,
    shuffle: bool = True,
    drop_last: bool = False
) -> List[Tuple[np.ndarray, ...]]:
    """
    Split arrays into batches.

    Args:
        batch_size: Batch size
        *arrays: Arrays to split (all must have same first dimension)
        shuffle: Whether to shuffle batches
        drop_last: Whether to drop incomplete last batch

    Returns:
        List of tuples of batched arrays
    """
    if not arrays:
        return []

    n = arrays[0].shape[0]
    for arr in arrays:
        if arr.shape[0] != n:
            raise ValueError("All arrays must have same first dimension")

    indices = np.arange(n)
    if shuffle:
        np.random.shuffle(indices)

    batches = []
    for i in range(0, n, batch_size):
        end = min(i + batch_size, n)
        batch_indices = indices[i:end]

        if drop_last and len(batch_indices) < batch_size:
            break

        batch = tuple(arr[batch_indices] for arr in arrays)
        batches.append(batch)

    return batches


def create_causal_mask(seq_len: int, device: str = "cpu") -> np.ndarray:
    """Create causal attention mask (upper triangular with -inf)."""
    mask = np.triu(np.ones((seq_len, seq_len), dtype=np.float32), k=1)
    mask = np.where(mask == 1, -1e9, 0.0)
    return mask


def create_padding_mask(lengths: np.ndarray, max_len: Optional[int] = None) -> np.ndarray:
    """Create padding mask from sequence lengths."""
    if max_len is None:
        max_len = lengths.max()

    batch_size = lengths.shape[0]
    mask = np.arange(max_len)[None, :] >= lengths[:, None]
    return mask.astype(np.float32) * -1e9


# =============================================================================
# Training Utilities
# =============================================================================

class AverageMeter:
    """Track average and current value of a metric."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class EarlyStopping:
    """Early stopping based on validation metric."""

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 1e-4,
        mode: str = 'min',
        restore_best: bool = True
    ):
        """
        Args:
            patience: Number of epochs to wait for improvement
            min_delta: Minimum change to qualify as improvement
            mode: 'min' (loss) or 'max' (accuracy)
            restore_best: Whether to restore best model weights
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.restore_best = restore_best

        self.best_score = None
        self.counter = 0
        self.early_stop = False
        self.best_weights = None

    def __call__(self, score: float, model: Optional[Any] = None) -> bool:
        """
        Check if training should stop.

        Returns:
            True if should stop, False otherwise
        """
        if self.mode == 'min':
            improved = self.best_score is None or score < self.best_score - self.min_delta
        else:
            improved = self.best_score is None or score > self.best_score + self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
            if self.restore_best and model is not None and hasattr(model, 'parameters'):
                self.best_weights = [p._data.copy() for p in model.parameters()]
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                if self.restore_best and self.best_weights is not None and model is not None:
                    for p, w in zip(model.parameters(), self.best_weights):
                        p._data[:] = w

        return self.early_stop


# =============================================================================
# Gradient Checking (for debugging)
# =============================================================================

def numerical_gradient(
    fn: callable,
    x: np.ndarray,
    eps: float = None
) -> np.ndarray:
    """Compute numerical gradient using central differences.

    Uses float64 internally for numerical stability, returns in input dtype.
    Default eps is adaptive: 1e-4 for float32, 1e-7 for float64.
    """
    # Adaptive epsilon based on dtype precision
    if eps is None:
        if x.dtype == np.float32:
            eps = 1e-4  # sqrt(float32 eps) ~ 1e-4
        else:
            eps = 1e-7  # sqrt(float64 eps) ~ 1e-8

    # Use float64 for numerical stability - keep computation in float64
    x_f64 = x.astype(np.float64)
    grad = np.zeros_like(x_f64)
    it = np.nditer(x_f64, flags=['multi_index'], op_flags=['readwrite'])

    while not it.finished:
        idx = it.multi_index

        x_plus = x_f64.copy()
        x_plus[idx] += eps
        # Call fn with float64 for better precision, let fn handle conversion if needed
        f_plus = fn(x_plus)

        x_minus = x_f64.copy()
        x_minus[idx] -= eps
        f_minus = fn(x_minus)

        grad[idx] = (f_plus - f_minus) / (2 * eps)
        it.iternext()

    return grad.astype(x.dtype)


def check_gradient(
    analytical: np.ndarray,
    numerical: np.ndarray,
    rtol: float = 1e-4,
    atol: float = 1e-6,
    verbose: bool = True
) -> bool:
    """
    Compare analytical and numerical gradients.

    Returns True if they match within tolerance.
    """
    diff = np.abs(analytical - numerical)
    max_diff = diff.max()
    rel_diff = diff / (np.abs(numerical) + 1e-8)
    max_rel_diff = rel_diff.max()

    passed = max_diff < atol or max_rel_diff < rtol

    if verbose:
        print(f"Max absolute diff: {max_diff:.6f}")
        print(f"Max relative diff: {max_rel_diff:.6f}")
        print(f"Passed: {passed}")

    return passed


# =============================================================================
# Checkpointing
# =============================================================================

def save_checkpoint(
    path: str,
    model: Any,
    optimizer: Any,
    lr_scheduler: Any,
    epoch: int,
    step: int,
    best_val_loss: float,
    config: Optional[Dict] = None
) -> None:
    """Save training checkpoint."""
    import pickle

    checkpoint = {
        'epoch': epoch,
        'step': step,
        'best_val_loss': best_val_loss,
        'model_state': {id(p): p._data.copy() for p in model.parameters()},
        'optimizer_state': optimizer.state_dict(),
        'lr_scheduler_state': lr_scheduler.state_dict() if lr_scheduler else None,
        'config': config,
    }

    with open(path, 'wb') as f:
        pickle.dump(checkpoint, f)


def load_checkpoint(
    path: str,
    model: Any,
    optimizer: Any,
    lr_scheduler: Any = None
) -> Dict:
    """Load training checkpoint."""
    import pickle

    with open(path, 'rb') as f:
        checkpoint = pickle.load(f)

    # Restore model weights
    for p in model.parameters():
        if id(p) in checkpoint['model_state']:
            p._data[:] = checkpoint['model_state'][id(p)]

    # Restore optimizer
    optimizer.load_state_dict(checkpoint['optimizer_state'])

    # Restore scheduler
    if lr_scheduler and checkpoint['lr_scheduler_state']:
        lr_scheduler.load_state_dict(checkpoint['lr_scheduler_state'])

    return {
        'epoch': checkpoint['epoch'],
        'step': checkpoint['step'],
        'best_val_loss': checkpoint['best_val_loss'],
        'config': checkpoint.get('config'),
    }


# =============================================================================
# Mixed Precision (simulated)
# =============================================================================

class GradScaler:
    """Gradient scaler for mixed precision training (simulated)."""

    def __init__(self, init_scale: float = 65536.0, growth_factor: float = 2.0,
                 backoff_factor: float = 0.5, growth_interval: int = 2000):
        self.scale = init_scale
        self.growth_factor = growth_factor
        self.backoff_factor = backoff_factor
        self.growth_interval = growth_interval
        self._growth_counter = 0

    def scale_loss(self, loss: float) -> float:
        return loss * self.scale

    def unscale_gradients(self, params: List) -> bool:
        """Unscale gradients, return True if finite."""
        has_inf = False
        for p in params:
            if p.grad is not None:
                p.grad /= self.scale
                if not np.all(np.isfinite(p.grad)):
                    has_inf = True
        return not has_inf

    def update(self, has_inf: bool) -> None:
        if has_inf:
            self.scale *= self.backoff_factor
            self._growth_counter = 0
        else:
            self._growth_counter += 1
            if self._growth_counter >= self.growth_interval:
                self.scale *= self.growth_factor
                self._growth_counter = 0

    def state_dict(self) -> dict:
        return {
            'scale': self.scale,
            'growth_counter': self._growth_counter
        }

    def load_state_dict(self, state: dict) -> None:
        self.scale = state['scale']
        self._growth_counter = state['growth_counter']