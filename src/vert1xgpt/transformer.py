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
from .layers import RMSNorm, SwiGLU
from .attention import MultiHeadAttention, create_causal_mask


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
        n_kv_heads: Optional[int] = None,
        hidden_dim: Optional[int] = None,
        head_dim: Optional[int] = None,
        dropout: float = 0.0,
        bias: bool = False,
        rope_base: float = 10000.0,
        rope_max_seq_len: int = 4096,
        layer_idx: int = 0,
        n_layers: int = 1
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
            rope_max_seq_len=rope_max_seq_len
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
        tie_weights: bool = True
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

        # Token embeddings
        std = 0.02
        self.tok_emb = Tensor.randn((vocab_size, dim), requires_grad=True, std=std)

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
                n_layers=n_layers
            )
            for i in range(n_layers)
        ]

        # Final RMSNorm
        self.final_norm = RMSNorm(dim)

        # Output head (weight-tied with embeddings if tie_weights=True)
        if not tie_weights:
            self.output_head = Tensor.randn((dim, vocab_size), requires_grad=True, std=std)
        else:
            self.output_head = None  # Will use tok_emb.T

        # Causal mask cache
        self._causal_mask_cache = {]

    def __call__(self, input_ids: np.ndarray, mask: Optional[np.ndarray] = None) -> Tensor:
        return self.forward(input_ids, mask)

    def forward(self, input_ids: np.ndarray, mask: Optional[np.ndarray] = None) -> Tensor:
        """
        Forward pass.

        Args:
            input_ids: (batch, seq_len) integer token IDs
            mask: Optional attention mask

        Returns:
            logits: (batch, seq_len, vocab_size)
        """
        batch, seq_len = input_ids.shape

        # Create causal mask if not provided
        if mask is None:
            mask = self._get_causal_mask(seq_len)

        # Token embeddings
        x = self.tok_emb._data[input_ids]  # (batch, seq_len, dim)
        x = Tensor.from_numpy(x, requires_grad=True)

        # Transformer blocks
        for block in self.blocks:
            x = block(x, mask)

        # Final norm
        x = self.final_norm(x)

        # Output projection
        if self.tie_weights:
            # Weight tying: use transposed token embeddings
            logits_data = x._data @ self.tok_emb._data.T
        else:
            logits_data = x._data @ self.output_head._data

        return Tensor.from_numpy(logits_data, requires_grad=True)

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
        params = [self.tok_emb]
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
        params = {]
        params['tok_emb'] = self.tok_emb._data
        for i, block in enumerate(self.blocks):
            params[f'block_{i]_attn_norm_weight'] = block.attn_norm.weight._data
            params[f'block_{i]_ffn_norm_weight'] = block.ffn_norm.weight._data
            params[f'block_{i]_q_proj'] = block.attn.q_proj._data
            params[f'block_{i]_k_proj'] = block.attn.k_proj._data
            params[f'block_{i]_v_proj'] = block.attn.v_proj._data
            params[f'block_{i]_o_proj'] = block.attn.o_proj._data
            params[f'block_{i]_gate_weight'] = block.ffn.gate_weight._data
            params[f'block_{i]_up_weight'] = block.ffn.up_weight._data
            params[f'block_{i]_down_weight'] = block.ffn.down_weight._data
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

    @classmethod
    def load(cls, path: str) -> 'Vert1xGPT':
        """Load model from NPZ file."""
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
        model.tok_emb._data = data['tok_emb']
        for i in range(n_layers):
            model.blocks[i].attn_norm.weight._data = data[f'block_{i]_attn_norm_weight']
            model.blocks[i].ffn_norm.weight._data = data[f'block_{i]_ffn_norm_weight']
            model.blocks[i].attn.q_proj._data = data[f'block_{i]_q_proj']
            model.blocks[i].attn.k_proj._data = data[f'block_{i]_k_proj']
            model.blocks[i].attn.v_proj._data = data[f'block_{i]_v_proj']
            model.blocks[i].attn.o_proj._data = data[f'block_{i]_o_proj']
            model.blocks[i].ffn.gate_weight._data = data[f'block_{i]_gate_weight']
            model.blocks[i].ffn.up_weight._data = data[f'block_{i]_up_weight']
            model.blocks[i].ffn.down_weight._data = data[f'block_{i]_down_weight']
        model.final_norm.weight._data = data['final_norm_weight']
        if not tie_weights and 'output_head' in data:
            model.output_head._data = data['output_head']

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
        ]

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
    ]
    if preset not in presets:
        raise ValueError(f"Unknown preset: {preset]. Available: {list(presets.keys())]")
    return presets[preset]