"""
Vert1xGPT - A minimal, modern, educational GPT implementation in pure NumPy.

Author: Vert1xGPT Contributors
License: MIT
"""

__version__ = "0.1.0"
__author__ = "Vert1xGPT Contributors"
__license__ = "MIT"

from .tensor import Tensor
from .layers import RMSNorm, SwiGLU, RoPE, apply_rope
from .attention import MultiHeadAttention
from .transformer import TransformerBlock, Vert1xGPT, Vert1xGPTConfig, get_preset_config
from .optimizer import AdamW, Lion, CosineDecayWithWarmup
from .loss import CrossEntropyLoss, ZLoss
from .tokenizer import BPETokenizer
from .utils import set_seed, count_parameters, format_number, numerical_gradient, check_gradient

__all__ = [
    "Tensor",
    "RMSNorm",
    "SwiGLU",
    "RoPE",
    "apply_rope",
    "MultiHeadAttention",
    "TransformerBlock",
    "Vert1xGPT",
    "Vert1xGPTConfig",
    "get_preset_config",
    "AdamW",
    "Lion",
    "CosineDecayWithWarmup",
    "CrossEntropyLoss",
    "ZLoss",
    "BPETokenizer",
    "set_seed",
    "count_parameters",
    "format_number",
    "numerical_gradient",
    "check_gradient",
]