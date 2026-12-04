"""
Optimizers and learning rate schedules for Vert1xGPT.

Implements:
- AdamW: Adam with decoupled weight decay
- Lion: Evolutionary discovered optimizer (memory efficient)
- CosineDecayWithWarmup: Cosine annealing with linear warmup
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Iterator
import numpy as np

from .tensor import Tensor


# =============================================================================
# Learning Rate Schedules
# =============================================================================

class LRScheduler:
    """Base learning rate scheduler."""

    def __init__(self, base_lr: float):
        self.base_lr = base_lr
        self.step_count = 0
        self.last_lr = base_lr

    def step(self) -> float:
        self.step_count += 1
        self.last_lr = self.get_lr()
        return self.last_lr

    def get_lr(self) -> float:
        raise NotImplementedError

    def state_dict(self) -> dict:
        return {'step_count': self.step_count, 'last_lr': self.last_lr}

    def load_state_dict(self, state: dict) -> None:
        self.step_count = state['step_count']
        self.last_lr = state['last_lr']


class CosineDecayWithWarmup(LRScheduler):
    """
    Cosine decay with linear warmup.

    Schedule:
    - Linear warmup from lr_min to lr_max over warmup_steps
    - Cosine decay from lr_max to lr_min over decay_steps
    - Stays at lr_min after
    """

    def __init__(
        self,
        lr_max: float,
        lr_min: float = 1e-5,
        warmup_steps: int = 1000,
        decay_steps: int = 10000,
    ):
        super().__init__(lr_max)
        self.lr_max = lr_max
        self.lr_min = lr_min
        self.warmup_steps = warmup_steps
        self.decay_steps = decay_steps
        self.total_steps = warmup_steps + decay_steps

    def get_lr(self) -> float:
        if self.step_count < self.warmup_steps:
            # Linear warmup
            progress = self.step_count / max(1, self.warmup_steps)
            return self.lr_min + (self.lr_max - self.lr_min) * progress
        elif self.step_count < self.total_steps:
            # Cosine decay
            progress = (self.step_count - self.warmup_steps) / max(1, self.decay_steps)
            cosine_factor = 0.5 * (1 + np.cos(np.pi * progress))
            return self.lr_min + (self.lr_max - self.lr_min) * cosine_factor
        else:
            # Constant at minimum
            return self.lr_min


class ConstantLR(LRScheduler):
    """Constant learning rate."""

    def get_lr(self) -> float:
        return self.base_lr


# =============================================================================
# Optimizers
# =============================================================================

class Optimizer:
    """Base optimizer class."""

    def __init__(self, params: List[Tensor], lr: float = 1e-3):
        self.params = [p for p in params if p.requires_grad]
        self.lr = lr
        self.step_count = 0

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()

    def step(self) -> None:
        raise NotImplementedError

    def clip_grad_norm(self, max_norm: float = 1.0) -> float:
        """Clip gradient norm and return the total norm before clipping."""
        total_norm = 0.0
        for p in self.params:
            if p.grad is not None:
                total_norm += np.sum(p.grad ** 2)
        total_norm = np.sqrt(total_norm)

        if total_norm > max_norm:
            clip_coef = max_norm / (total_norm + 1e-6)
            for p in self.params:
                if p.grad is not None:
                    p.grad *= clip_coef
        return total_norm

    def state_dict(self) -> dict:
        return {'step_count': self.step_count, 'lr': self.lr}

    def load_state_dict(self, state: dict) -> None:
        self.step_count = state['step_count']
        self.lr = state['lr']


class AdamW(Optimizer):
    """
    AdamW optimizer with decoupled weight decay.

    Args:
        params: List of parameters to optimize
        lr: Learning rate
        beta1: Beta1 (first moment decay)
        beta2: Beta2 (second moment decay)
        eps: Numerical stability constant
        weight_decay: Weight decay coefficient (applied only to weights, not biases)
        lr_scheduler: Optional learning rate scheduler
    """

    def __init__(
        self,
        params: List[Tensor],
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        lr_scheduler: Optional[LRScheduler] = None
    ):
        super().__init__(params, lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.lr_scheduler = lr_scheduler

        # State for each parameter
        self.state = {}
        for p in self.params:
            self.state[id(p)] = {
                'm': np.zeros_like(p._data),  # First moment
                'v': np.zeros_like(p._data),  # Second moment
            }

    def step(self) -> None:
        self.step_count += 1

        # Update learning rate from scheduler
        if self.lr_scheduler:
            self.lr = self.lr_scheduler.step()

        lr = self.lr
        beta1 = self.beta1
        beta2 = self.beta2
        eps = self.eps
        wd = self.weight_decay

        for p in self.params:
            if p.grad is None:
                continue

            grad = p.grad
            state = self.state[id(p)]

            # Update moments
            state['m'] = beta1 * state['m'] + (1 - beta1) * grad
            state['v'] = beta2 * state['v'] + (1 - beta2) * (grad ** 2)

            # Bias correction
            m_hat = state['m'] / (1 - beta1 ** self.step_count)
            v_hat = state['v'] / (1 - beta2 ** self.step_count)

            # Update
            update = m_hat / (np.sqrt(v_hat) + eps)

            # Decoupled weight decay (only on weights, not biases)
            # Heuristic: apply weight decay if parameter is 2D (weight matrix)
            if p._data.ndim >= 2 and wd > 0:
                update += wd * p._data

            p._data -= lr * update

    def state_dict(self) -> dict:
        state = super().state_dict()
        state['optimizer_state'] = {
            str(k): {'m': v['m'].copy(), 'v': v['v'].copy()}
            for k, v in self.state.items()
        }
        if self.lr_scheduler:
            state['lr_scheduler'] = self.lr_scheduler.state_dict()
        return state

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        for k, v in state.get('optimizer_state', {}).items():
            if k in self.state:
                self.state[k]['m'] = v['m']
                self.state[k]['v'] = v['v']
        if self.lr_scheduler and 'lr_scheduler' in state:
            self.lr_scheduler.load_state_dict(state['lr_scheduler'])


class Lion(Optimizer):
    """
    Lion optimizer (Evolved Sign Momentum).

    Memory-efficient optimizer that uses only momentum (no second moment).
    From "Symbolic Discovery of Optimization Algorithms" (Chen et al., 2023).

    Args:
        params: List of parameters to optimize
        lr: Learning rate
        beta1: Momentum decay for first moment
        beta2: Momentum decay for second moment (used for update direction)
        weight_decay: Weight decay coefficient
        lr_scheduler: Optional learning rate scheduler
    """

    def __init__(
        self,
        params: List[Tensor],
        lr: float = 1e-4,
        beta1: float = 0.9,
        beta2: float = 0.99,
        weight_decay: float = 0.01,
        lr_scheduler: Optional[LRScheduler] = None
    ):
        super().__init__(params, lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.weight_decay = weight_decay
        self.lr_scheduler = lr_scheduler

        # State: only first moment (momentum)
        self.state = {}
        for p in self.params:
            self.state[id(p)] = {
                'm': np.zeros_like(p._data),
            }

    def step(self) -> None:
        self.step_count += 1

        if self.lr_scheduler:
            self.lr = self.lr_scheduler.step()

        lr = self.lr
        beta1 = self.beta1
        beta2 = self.beta2
        wd = self.weight_decay

        for p in self.params:
            if p.grad is None:
                continue

            grad = p.grad
            state = self.state[id(p)]

            # Lion update: sign(beta1 * m + (1 - beta1) * grad)
            update = beta1 * state['m'] + (1 - beta1) * grad
            update = np.sign(update)

            # Decoupled weight decay
            if p._data.ndim >= 2 and wd > 0:
                update += wd * p._data

            p._data -= lr * update

            # Update momentum: m = beta2 * m + (1 - beta2) * grad
            state['m'] = beta2 * state['m'] + (1 - beta2) * grad

    def state_dict(self) -> dict:
        state = super().state_dict()
        state['optimizer_state'] = {
            str(k): {'m': v['m'].copy()}
            for k, v in self.state.items()
        }
        if self.lr_scheduler:
            state['lr_scheduler'] = self.lr_scheduler.state_dict()
        return state

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        for k, v in state.get('optimizer_state', {}).items():
            if k in self.state:
                self.state[k]['m'] = v['m']
        if self.lr_scheduler and 'lr_scheduler' in state:
            self.lr_scheduler.load_state_dict(state['lr_scheduler'])


class SGD(Optimizer):
    """SGD with momentum and weight decay."""

    def __init__(
        self,
        params: List[Tensor],
        lr: float = 1e-2,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
        nesterov: bool = True,
        lr_scheduler: Optional[LRScheduler] = None
    ):
        super().__init__(params, lr)
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.nesterov = nesterov
        self.lr_scheduler = lr_scheduler

        self.state = {}
        for p in self.params:
            self.state[id(p)] = {'velocity': np.zeros_like(p._data)}

    def step(self) -> None:
        self.step_count += 1

        if self.lr_scheduler:
            self.lr = self.lr_scheduler.step()

        lr = self.lr
        momentum = self.momentum
        wd = self.weight_decay
        nesterov = self.nesterov

        for p in self.params:
            if p.grad is None:
                continue

            grad = p.grad
            state = self.state[id(p)]

            # Weight decay
            if wd > 0:
                grad = grad + wd * p._data

            # Momentum update
            velocity = state['velocity']
            velocity = momentum * velocity + grad

            if nesterov:
                update = grad + momentum * velocity
            else:
                update = velocity

            p._data -= lr * update
            state['velocity'] = velocity

    def state_dict(self) -> dict:
        state = super().state_dict()
        state['optimizer_state'] = {
            str(k): {'velocity': v['velocity'].copy()}
            for k, v in self.state.items()
        }
        if self.lr_scheduler:
            state['lr_scheduler'] = self.lr_scheduler.state_dict()
        return state

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        for k, v in state.get('optimizer_state', {}).items():
            if k in self.state:
                self.state[k]['velocity'] = v['velocity']
        if self.lr_scheduler and 'lr_scheduler' in state:
            self.lr_scheduler.load_state_dict(state['lr_scheduler'])


# =============================================================================
# Optimizer Factory
# =============================================================================

def create_optimizer(
    name: str,
    params: List[Tensor],
    lr: float = 1e-3,
    **kwargs
) -> Optimizer:
    """Create optimizer by name."""
    optimizers = {
        'adamw': AdamW,
        'lion': Lion,
        'sgd': SGD,
    }
    name = name.lower()
    if name not in optimizers:
        raise ValueError(f"Unknown optimizer: {name}. Available: {list(optimizers.keys())}")
    return optimizers[name](params, lr, **kwargs)