"""
Transformer blocks and Vert1xGPT model.

Implements modern decoder-only transformer architecture with:
- Pre-norm residual connections
- RMSNorm + SwiGLU + RoPE attention
- Residual weight scaling (2 * n_layers)^(-0.5)
- Weight tying between input/output embeddings
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, List, Tuple, Dict, Any
import numpy as np

from .tensor import Tensor
from .layers import RMSNorm, SwiGLU, RoPE, apply_rope
from .attention import MultiHeadAttention, create_causal_mask


# =============================================================================
# Embedding Module (for weight tying)
# =============================================================================

class Embedding:
    """
    Token embedding module that supports weight tying with output projection.

    Acts as a callable that performs embedding lookup.
    """

    def __init__(self, weight: Tensor):
        self.weight = weight

    def __call__(self, input_ids: Tensor) -> Tensor:
        """Embedding lookup: input_ids -> embeddings."""
        # input_ids shape: (batch, seq_len) or (batch,)
        # weight shape: (vocab_size, dim)
        # output shape: (batch, seq_len, dim) or (batch, dim)
        # Ensure input_ids are integer type for indexing
        indices = input_ids._data.astype(np.int32, copy=False)
        x = self.weight._data[indices]
        return Tensor.from_numpy(x, requires_grad=self.weight._requires_grad)

    def parameters(self) -> list:
        return [self.weight]

    def zero_grad(self) -> None:
        self.weight.zero_grad()


# =============================================================================
# Transformer Block
# =============================================================================

class TransformerBlock:
    """
    Pre-norm Transformer block with attention and feed-forward.

    Architecture:
    x = x + attn(rms_norm(x))
    x = x + ffn(rms_norm(x))

    With residual weight scaling: alpha = (2 * n_layers)^(-0.5)
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        hidden_dim: Optional[int] = None,
        n_kv_heads: Optional[int] = None,
        head_dim: Optional[int] = None,
        dropout: float = 0.0,
        bias: bool = False,
        rope_base: float = 10000.0,
        rope_max_seq_len: int = 4096,
        layer_idx: int = 0,
        n_layers: int = 1,
        rope: Optional[RoPE] = None,
    ):
        self.dim = dim
        self.layer_idx = layer_idx
        self.n_layers = n_layers

        # Residual scaling factor: (2 * n_layers)^(-0.5)
        self.residual_scale = (2 * n_layers) ** -0.5

        # Pre-attention RMSNorm
        self.attn_norm = RMSNorm(dim)

        # Multi-head attention
        self.attn = MultiHeadAttention(
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            dropout=dropout,
            bias=bias,
            rope_base=rope_base,
            rope_max_seq_len=rope_max_seq_len,
            rope=rope,
        )

        # Pre-FFN RMSNorm
        self.ffn_norm = RMSNorm(dim)

        # SwiGLU feed-forward
        self.ffn = SwiGLU(dim=dim, hidden_dim=hidden_dim, bias=bias)

        self.dropout = dropout

    def __call__(self, x: Tensor, mask: Optional[np.ndarray] = None, offset: int = 0) -> Tensor:
        return self.forward(x, mask, offset)

    def forward(self, x: Tensor, mask: Optional[np.ndarray] = None, offset: int = 0) -> Tensor:
        """Forward pass through transformer block."""
        # Attention branch with residual
        attn_out = self.attn(self.attn_norm(x), mask, offset)
        x = x + attn_out * self.residual_scale

        # FFN branch with residual
        ffn_out = self.ffn(self.ffn_norm(x))
        x = x + ffn_out * self.residual_scale

        return x

    def parameters(self) -> list:
        params = []
        params.extend(self.attn_norm.parameters())
        params.extend(self.attn.parameters())
        params.extend(self.ffn_norm.parameters())
        params.extend(self.ffn.parameters())
        return params

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()


# =============================================================================
# Vert1xGPT Model
# =============================================================================

class Vert1xGPT:
    """
    Vert1xGPT - Modern decoder-only transformer language model.

    Architecture:
    - Token embeddings (tied with output head)
    - N TransformerBlocks (pre-norm, RMSNorm, SwiGLU, RoPE, GQA)
    - Final RMSNorm
    - Output projection (weight-tied with embeddings)

    Args:
        vocab_size: Vocabulary size
        dim: Model dimension (d_model)
        n_layers: Number of transformer layers
        n_heads: Number of attention heads
        n_kv_heads: Number of KV heads (for GQA)
        hidden_dim: FFN hidden dimension
        head_dim: Dimension per head
        max_seq_len: Maximum sequence length
        dropout: Dropout probability
        bias: Use bias in linear layers
        rope_base: RoPE base frequency
        tie_weights: Tie input/output embeddings
    """

    def __init__(
        self,
        vocab_size: int,
        dim: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        n_kv_heads: Optional[int] = None,
        hidden_dim: Optional[int] = None,
        head_dim: Optional[int] = None,
        max_seq_len: int = 2048,
        dropout: float = 0.0,
        bias: bool = False,
        rope_base: float = 10000.0,
        tie_weights: bool = True,
    ):
        self.vocab_size = vocab_size
        self.dim = dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        self.hidden_dim = hidden_dim
        self.head_dim = head_dim or (dim // n_heads)
        self.max_seq_len = max_seq_len
        self.dropout = dropout
        self.bias = bias
        self.rope_base = rope_base
        self.tie_weights = tie_weights

        # Token embeddings (as Embedding module for weight tying)
        std = 0.02
        tok_emb_weight = Tensor.randn((vocab_size, dim), requires_grad=True, std=std)
        self.tok_emb = Embedding(tok_emb_weight)

        # Transformer blocks
        self.blocks = [
            TransformerBlock(
                dim=dim,
                n_heads=n_heads,
                n_kv_heads=self.n_kv_heads,
                hidden_dim=hidden_dim,
                head_dim=self.head_dim,
                dropout=dropout,
                bias=bias,
                rope_base=rope_base,
                rope_max_seq_len=max_seq_len,
                layer_idx=i,
                n_layers=n_layers,
            )
            for i in range(n_layers)
        ]

        # Final RMSNorm (aliased as 'norm' for test compatibility)
        self.final_norm = RMSNorm(dim)
        self.norm = self.final_norm  # Alias for test compatibility

        # Output head (weight-tied with embeddings if tie_weights=True)
        if not tie_weights:
            self.output_head = Tensor.randn((dim, vocab_size), requires_grad=True, std=std)
        else:
            self.output_head = None  # Will use tok_emb.weight.T

        # Output projection module for weight tying
        # When tie_weights=True, uses tok_emb.weight.T for linear projection
        # When tie_weights=False, uses output_head
        class OutputProjection:
            def __init__(self, model):
                self.model = model
            def __call__(self, x: Tensor) -> Tensor:
                if self.model.tie_weights:
                    # Linear projection with tied weights: x @ tok_emb.weight.T
                    weight = self.model.tok_emb.weight
                    logits_data = x._data @ weight._data.T

                    def _backward(grad: np.ndarray) -> tuple:
                        # grad: (batch, seq, vocab)
                        # x: (batch, seq, dim)
                        # weight: (vocab, dim)
                        grad_x = grad @ weight._data  # (batch, seq, vocab) @ (vocab, dim) -> (batch, seq, dim)
                        grad_weight = grad.transpose(0, 2, 1) @ x._data  # (batch, vocab, seq) @ (batch, seq, dim) -> (batch, vocab, dim)
                        grad_weight = np.sum(grad_weight, axis=0)  # Sum over batch
                        return grad_x, grad_weight

                    return Tensor(
                        logits_data,
                        requires_grad=(x._requires_grad or weight._requires_grad),
                        _backward_fn=_backward,
                        _prev=[x, weight],
                        _op="output_proj_tied"
                    )
                else:
                    weight = self.model.output_head
                    logits_data = x._data @ weight._data

                    def _backward(grad: np.ndarray) -> tuple:
                        grad_x = grad @ weight._data.T
                        grad_weight = x._data.transpose(0, 2, 1) @ grad
                        grad_weight = np.sum(grad_weight, axis=0)
                        return grad_x, grad_weight

                    return Tensor(
                        logits_data,
                        requires_grad=(x._requires_grad or weight._requires_grad),
                        _backward_fn=_backward,
                        _prev=[x, weight],
                        _op="output_proj"
                    )

            @property
            def weight(self) -> Tensor:
                if self.model.tie_weights:
                    return self.model.tok_emb.weight
                return self.model.output_head

        self.output = OutputProjection(self)

        # Causal mask cache
        self._causal_mask_cache = {}

    def __call__(self, input_ids: np.ndarray, targets: Optional[np.ndarray] = None, mask: Optional[np.ndarray] = None) -> Tensor:
        return self.forward(input_ids, targets, mask)

    def forward(self, input_ids: np.ndarray, targets: Optional[np.ndarray] = None, mask: Optional[np.ndarray] = None):
        """
        Forward pass.

        Args:
            input_ids: (batch, seq_len) integer token IDs
            targets: Optional (batch, seq_len) target token IDs for loss computation
            mask: Optional attention mask

        Returns:
            If targets is None: logits (batch, seq_len, vocab_size)
            If targets is provided: (logits, loss)
        """
        # Handle input_ids as numpy array or Tensor
        if isinstance(input_ids, Tensor):
            input_ids_tensor = input_ids
            input_ids_data = input_ids._data
        else:
            input_ids_data = input_ids
            input_ids_tensor = None

        batch, seq_len = input_ids_data.shape

        # Create causal mask if not provided
        if mask is None:
            mask = self._get_causal_mask(seq_len)

        # Token embeddings
        if input_ids_tensor is not None:
            x = self.tok_emb(input_ids_tensor)
        else:
            x = self.tok_emb(Tensor(input_ids_data))

        # Transformer blocks
        for block in self.blocks:
            x = block(x, mask)

        # Final norm
        x = self.final_norm(x)

        # Output projection
        logits = self.output(x)

        # Compute loss if targets provided
        if targets is not None:
            # Flatten for cross-entropy
            # logits: (batch, seq_len, vocab_size) -> (batch * seq_len, vocab_size)
            # targets: (batch, seq_len) -> (batch * seq_len,)
            logits_flat = logits._data.reshape(-1, self.vocab_size)
            targets_flat = targets.reshape(-1)

            # Cross-entropy loss
            # Numerically stable: log_softmax + nll_loss
            max_logits = np.max(logits_flat, axis=-1, keepdims=True)
            exp_logits = np.exp(logits_flat - max_logits)
            sum_exp = np.sum(exp_logits, axis=-1, keepdims=True)
            log_probs = logits_flat - max_logits - np.log(sum_exp)

            # Gather target log probs
            target_log_probs = log_probs[np.arange(len(targets_flat)), targets_flat]
            loss_data = -np.mean(target_log_probs)

            loss = Tensor.from_numpy(np.array(loss_data), requires_grad=True)
            return logits, loss

        return logits

    def _get_causal_mask(self, seq_len: int) -> np.ndarray:
        """Get or create causal mask."""
        if seq_len not in self._causal_mask_cache:
            self._causal_mask_cache[seq_len] = create_causal_mask(seq_len)
        return self._causal_mask_cache[seq_len]

    def generate(
        self,
        input_ids: np.ndarray,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        stop_token: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate tokens autoregressively.

        Args:
            input_ids: (1, seq_len) or (seq_len,) initial tokens
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_k: Top-k filtering
            top_p: Nucleus (top-p) filtering
            stop_token: Stop generation at this token

        Returns:
            Generated token sequence
        """
        if input_ids.ndim == 1:
            input_ids = input_ids[None, :]

        generated = input_ids.copy()

        for _ in range(max_new_tokens):
            # Forward pass (only last token needed for causal)
            seq_len = generated.shape[1]
            logits = self.forward(generated)
            next_logits = logits._data[0, -1, :] / temperature

            # Apply top-k filtering
            if top_k is not None and top_k > 0:
                indices = np.argsort(next_logits)
                next_logits[indices[:-top_k]] = -np.inf

            # Apply top-p (nucleus) filtering
            if top_p is not None and top_p < 1.0:
                sorted_indices = np.argsort(next_logits)[::-1]
                sorted_logits = next_logits[sorted_indices]
                probs = np.exp(sorted_logits - np.max(sorted_logits))
                probs /= probs.sum()
                cumsum = np.cumsum(probs)
                cutoff = np.where(cumsum > top_p)[0]
                if len(cutoff) > 0:
                    next_logits[sorted_indices[cutoff[0]:]] = -np.inf

            # Sample
            probs = np.exp(next_logits - np.max(next_logits))
            probs /= probs.sum()
            next_token = np.random.choice(self.vocab_size, p=probs)

            # Append
            generated = np.concatenate([generated, [[next_token]]], axis=1)

            if stop_token is not None and next_token == stop_token:
                break

        return generated

    def parameters(self) -> list:
        params = [self.tok_emb.weight]
        for block in self.blocks:
            params.extend(block.parameters())
        params.extend(self.final_norm.parameters())
        if not self.tie_weights and self.output_head is not None:
            params.append(self.output_head)
        return params

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        total = 0
        for p in self.parameters():
            total += p._data.size
        return total

    def save(self, path: str) -> None:
        """Save model parameters to NPZ file."""
        params = {}
        params['tok_emb'] = self.tok_emb.weight._data
        for i, block in enumerate(self.blocks):
            key_attn_norm = f'block_{i}_attn_norm_weight'
            key_ffn_norm = f'block_{i}_ffn_norm_weight'
            key_q_proj = f'block_{i}_q_proj'
            key_k_proj = f'block_{i}_k_proj'
            key_v_proj = f'block_{i}_v_proj'
            key_o_proj = f'block_{i}_o_proj'
            # SwiGLU uses w1, w2, w3 naming
            key_gate_weight = f'block_{i}_w1'
            key_up_weight = f'block_{i}_w2'
            key_down_weight = f'block_{i}_w3'
            key_b1 = f'block_{i}_b1'
            key_b2 = f'block_{i}_b2'
            key_b3 = f'block_{i}_b3'

            params[key_attn_norm] = block.attn_norm.weight._data
            params[key_ffn_norm] = block.ffn_norm.weight._data
            params[key_q_proj] = block.attn.q_proj._data
            params[key_k_proj] = block.attn.k_proj._data
            params[key_v_proj] = block.attn.v_proj._data
            params[key_o_proj] = block.attn.o_proj._data
            params[key_gate_weight] = block.ffn.w1._data
            params[key_up_weight] = block.ffn.w2._data
            params[key_down_weight] = block.ffn.w3._data
            if block.ffn.b1 is not None:
                params[key_b1] = block.ffn.b1._data
                params[key_b2] = block.ffn.b2._data
                params[key_b3] = block.ffn.b3._data
        params['final_norm_weight'] = self.final_norm.weight._data
        if not self.tie_weights and self.output_head is not None:
            params['output_head'] = self.output_head._data

        # Save config
        params['_config'] = np.array([
            self.vocab_size, self.dim, self.n_layers, self.n_heads,
            self.n_kv_heads, self.hidden_dim or 0, self.head_dim,
            self.max_seq_len, int(self.dropout * 100), int(self.bias),
            self.rope_base, int(self.tie_weights)
        ], dtype=np.int32)

        np.savez_compressed(path, **params)

    def load(self, path: str) -> 'Vert1xGPT':
        """Load model weights from NPZ file into this instance."""
        data = np.load(path)

        # Load weights
        self.tok_emb.weight._data = data['tok_emb']
        n_layers = len(self.blocks)
        for i in range(n_layers):
            self.blocks[i].attn_norm.weight._data = data[f'block_{i}_attn_norm_weight']
            self.blocks[i].ffn_norm.weight._data = data[f'block_{i}_ffn_norm_weight']
            self.blocks[i].attn.q_proj._data = data[f'block_{i}_q_proj']
            self.blocks[i].attn.k_proj._data = data[f'block_{i}_k_proj']
            self.blocks[i].attn.v_proj._data = data[f'block_{i}_v_proj']
            self.blocks[i].attn.o_proj._data = data[f'block_{i}_o_proj']
            self.blocks[i].ffn.w1._data = data[f'block_{i}_w1']
            self.blocks[i].ffn.w2._data = data[f'block_{i}_w2']
            self.blocks[i].ffn.w3._data = data[f'block_{i}_w3']
            if f'block_{i}_b1' in data:
                self.blocks[i].ffn.b1._data = data[f'block_{i}_b1']
                self.blocks[i].ffn.b2._data = data[f'block_{i}_b2']
                self.blocks[i].ffn.b3._data = data[f'block_{i}_b3']
        self.final_norm.weight._data = data['final_norm_weight']
        if not self.tie_weights and hasattr(self, 'output_head') and self.output_head is not None and 'output_head' in data:
            self.output_head._data = data['output_head']

        return self

    @classmethod
    def from_file(cls, path: str) -> 'Vert1xGPT':
        """Load model from NPZ file, creating a new instance."""
        data = np.load(path)
        config = data['_config']

        vocab_size, dim, n_layers, n_heads, n_kv_heads, hidden_dim, head_dim, \
        max_seq_len, dropout_int, bias_int, rope_base, tie_weights_int = config

        hidden_dim = hidden_dim if hidden_dim > 0 else None
        dropout = dropout_int / 100
        bias = bool(bias_int)
        tie_weights = bool(tie_weights_int)

        model = cls(
            vocab_size=int(vocab_size),
            dim=int(dim),
            n_layers=int(n_layers),
            n_heads=int(n_heads),
            n_kv_heads=int(n_kv_heads),
            hidden_dim=hidden_dim,
            head_dim=int(head_dim),
            max_seq_len=int(max_seq_len),
            dropout=dropout,
            bias=bias,
            rope_base=float(rope_base),
            tie_weights=tie_weights
        )

        # Load weights
        model.load(path)
        return model


# =============================================================================
# Model Config Dataclass
# =============================================================================

@dataclass
class Vert1xGPTConfig:
    """Configuration for Vert1xGPT model."""
    vocab_size: int = 10000
    dim: int = 512
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: Optional[int] = None
    hidden_dim: Optional[int] = None
    head_dim: Optional[int] = None
    max_seq_len: int = 2048
    dropout: float = 0.0
    bias: bool = False
    rope_base: float = 10000.0
    tie_weights: bool = True

    def __post_init__(self):
        # Auto-compute hidden_dim if not provided (4x dim as per test expectation)
        if self.hidden_dim is None:
            self.hidden_dim = 4 * self.dim

    def to_dict(self) -> Dict[str, Any]:
        return {
            'vocab_size': self.vocab_size,
            'dim': self.dim,
            'n_layers': self.n_layers,
            'n_heads': self.n_heads,
            'n_kv_heads': self.n_kv_heads,
            'hidden_dim': self.hidden_dim,
            'head_dim': self.head_dim,
            'max_seq_len': self.max_seq_len,
            'dropout': self.dropout,
            'bias': self.bias,
            'rope_base': self.rope_base,
            'tie_weights': self.tie_weights,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'Vert1xGPTConfig':
        return cls(**d)

    def create_model(self) -> Vert1xGPT:
        return Vert1xGPT(**self.to_dict())


# =============================================================================
# Preset Configurations
# =============================================================================

def get_preset_config(preset: str) -> Vert1xGPTConfig:
    """Get preset model configurations."""
    presets = {
        'tiny': Vert1xGPTConfig(
            vocab_size=10000, dim=128, n_layers=2, n_heads=4, n_kv_heads=2,
            max_seq_len=512
        ),
        'small': Vert1xGPTConfig(
            vocab_size=10000, dim=256, n_layers=4, n_heads=8, n_kv_heads=4,
            max_seq_len=1024
        ),
        'medium': Vert1xGPTConfig(
            vocab_size=10000, dim=512, n_layers=8, n_heads=8, n_kv_heads=4,
            max_seq_len=2048
        ),
        'large': Vert1xGPTConfig(
            vocab_size=10000, dim=768, n_layers=12, n_heads=12, n_kv_heads=6,
            max_seq_len=4096
        ),
        'llama-1b': Vert1xGPTConfig(
            vocab_size=32000, dim=2048, n_layers=16, n_heads=32, n_kv_heads=8,
            hidden_dim=5632, max_seq_len=4096, rope_base=10000.0
        ),
        'llama-3b': Vert1xGPTConfig(
            vocab_size=32000, dim=3200, n_layers=26, n_heads=32, n_kv_heads=8,
            hidden_dim=8640, max_seq_len=4096, rope_base=500000.0
        ),
    }
    if preset not in presets:
        raise ValueError(f"Unknown preset: {preset}. Available: {list(presets.keys())}")
    return presets[preset]