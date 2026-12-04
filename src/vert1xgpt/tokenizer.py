"""
BPE Tokenizer for Vert1xGPT.

Wrapper around HuggingFace tokenizers for fast, parallel BPE tokenization.
Falls back to a pure Python implementation if tokenizers not available.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Dict, Union, Tuple
import json
import os
import regex as re
from pathlib import Path

import numpy as np

try:
    from tokenizers import Tokenizer as HFTokenizer
    from tokenizers.models import BPE
    from tokenizers.trainers import BpeTrainer
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.normalizers import NFKC, Sequence
    HAS_TOKENIZERS = True
except ImportError:
    HAS_TOKENIZERS = False


# =============================================================================
# Pure Python BPE Implementation (fallback)
# =============================================================================

class PureBPE:
    """Pure Python BPE tokenizer for when tokenizers library is not available."""

    def __init__(self, vocab: Dict[str, int], merges: List[Tuple[str, str]],
                 special_tokens: Optional[List[str]] = None):
        self.vocab = vocab
        self.merges = merges
        self.merge_ranks = {merge: i for i, merge in enumerate(merges)]
        self.special_tokens = special_tokens or []

        # Inverse vocab
        self.id_to_token = {v: k for k, v in vocab.items()]

        # Special token IDs
        self.special_token_ids = {tok: vocab[tok] for tok in self.special_tokens if tok in vocab]

        # Pattern for pre-tokenization (GPT-2 style)
        self.pat = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L]+| ?\p{N]+| ?[^\s\p{L]\p{N]]+|\s+(?!\S)|\s+""")

    @classmethod
    def from_files(cls, vocab_path: str, merges_path: str,
                   special_tokens: Optional[List[str]] = None) -> 'PureBPE':
        """Load from vocab.json and merges.txt files."""
        with open(vocab_path, 'r', encoding='utf-8') as f:
            vocab = json.load(f)

        merges = []
        with open(merges_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    parts = line.split()
                    if len(parts) == 2:
                        merges.append((parts[0], parts[1]))

        return cls(vocab, merges, special_tokens)

    def _byte_encode(self, text: str) -> List[int]:
        """Encode text to bytes."""
        return list(text.encode('utf-8'))

    def _byte_decode(self, bytes_list: List[int]) -> str:
        """Decode bytes to text."""
        return bytes(bytes_list).decode('utf-8', errors='replace')

    def _bpe(self, token: str) -> List[str]:
        """Apply BPE merges to a token."""
        if len(token) == 1:
            return [token]

        word = list(token)
        word[-1] = word[-1] + '</w>'

        while True:
            # Find best merge
            best_rank = float('inf')
            best_pair = None
            best_idx = -1

            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                if pair in self.merge_ranks:
                    rank = self.merge_ranks[pair]
                    if rank < best_rank:
                        best_rank = rank
                        best_pair = pair
                        best_idx = i

            if best_pair is None:
                break

            # Apply merge
            word = word[:best_idx] + [best_pair[0] + best_pair[1]] + word[best_idx + 2:]

        # Remove </w> suffix
        if word[-1].endswith('</w>'):
            word[-1] = word[-1][:-4]

        return word

    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs."""
        tokens = []

        # Pre-tokenize
        words = re.findall(self.pat, text)

        for word in words:
            # Apply BPE
            bpe_tokens = self._bpe(word)
            for tok in bpe_tokens:
                if tok in self.vocab:
                    tokens.append(self.vocab[tok])
                else:
                    # Unknown token - use byte fallback
                    for b in word.encode('utf-8'):
                        byte_tok = f'<0x{b:02X]>'
                        if byte_tok in self.vocab:
                            tokens.append(self.vocab[byte_tok])
                        else:
                            # Ultimate fallback
                            tokens.append(self.vocab.get('<|unk|>', 0))

        return tokens

    def decode(self, ids: List[int]) -> str:
        """Decode token IDs to text."""
        tokens = [self.id_to_token.get(i, '<|unk|>') for i in ids]
        text = ''.join(tokens)
        return text

    def save(self, vocab_path: str, merges_path: str) -> None:
        """Save vocab and merges to files."""
        with open(vocab_path, 'w', encoding='utf-8') as f:
            json.dump(self.vocab, f, ensure_ascii=False, indent=2)

        with open(merges_path, 'w', encoding='utf-8') as f:
            f.write('#version: 0.2\n')
            for merge in self.merges:
                f.write(f"{merge[0]] {merge[1]]\n")


# =============================================================================
# Main Tokenizer Class
# =============================================================================

class BPETokenizer:
    """
    BPE Tokenizer with HuggingFace tokenizers backend (fast)
    and pure Python fallback.

    Usage:
        # Train new tokenizer
        tokenizer = BPETokenizer.train(texts, vocab_size=10000)
        tokenizer.save("tokenizer")

        # Load existing
        tokenizer = BPETokenizer.from_files("tokenizer/vocab.json", "tokenizer/merges.txt")

        # Encode/decode
        ids = tokenizer.encode("Hello world")
        text = tokenizer.decode(ids)
    """

    def __init__(
        self,
        vocab: Optional[Dict[str, int]] = None,
        merges: Optional[List[Tuple[str, str]]] = None,
        special_tokens: Optional[List[str]] = None,
        backend: str = "auto"
    ):
        """
        Args:
            vocab: Vocabulary dict (token -> id)
            merges: List of merge tuples
            special_tokens: List of special token strings
            backend: "hf" (HuggingFace), "pure" (Python), or "auto"
        """
        self.special_tokens = special_tokens or ["<|endoftext|>", "<|pad|>", "<|unk|>"]
        self.backend = backend

        if backend == "auto":
            self.backend = "hf" if HAS_TOKENIZERS else "pure"

        if self.backend == "hf" and HAS_TOKENIZERS:
            self._init_hf(vocab, merges)
        else:
            self._init_pure(vocab, merges)

    def _init_hf(self, vocab, merges):
        """Initialize HuggingFace tokenizer."""
        if vocab is not None and merges is not None:
            # Load from existing vocab/merges
            self.tokenizer = HFTokenizer(BPE(vocab, merges))
        else:
            # Create new empty tokenizer
            self.tokenizer = HFTokenizer(BPE(unk_token="<|unk|>"))

        # Configure
        self.tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
        self.tokenizer.decoder = ByteLevelDecoder()
        self.tokenizer.normalizer = Sequence([NFKC()])

        # Add special tokens
        self.tokenizer.add_special_tokens(self.special_tokens)

        self._pure = None

    def _init_pure(self, vocab, merges):
        """Initialize pure Python tokenizer."""
        if vocab is None or merges is None:
            # Create minimal vocab
            vocab = {f'<0x{b:02X]>': i for i, b in enumerate(range(256))]
            vocab.update({tok: len(vocab) + i for i, tok in enumerate(self.special_tokens)])
            merges = []

        self._pure = PureBPE(vocab, merges, self.special_tokens)
        self.tokenizer = None

    @property
    def vocab_size(self) -> int:
        if self.backend == "hf":
            return self.tokenizer.get_vocab_size()
        else:
            return len(self._pure.vocab)

    @property
    def vocab(self) -> Dict[str, int]:
        if self.backend == "hf":
            return self.tokenizer.get_vocab()
        else:
            return self._pure.vocab

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """Encode text to token IDs."""
        if self.backend == "hf":
            return self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids
        else:
            ids = self._pure.encode(text)
            if add_special_tokens and self.special_tokens:
                eos_id = self._pure.vocab.get(self.special_tokens[0])
                if eos_id is not None:
                    ids.append(eos_id)
            return ids

    def encode_batch(self, texts: List[str], add_special_tokens: bool = True) -> List[List[int]]:
        """Encode batch of texts."""
        if self.backend == "hf":
            return [enc.ids for enc in self.tokenizer.encode_batch(texts, add_special_tokens=add_special_tokens)]
        else:
            return [self.encode(t, add_special_tokens) for t in texts]

    def decode(self, ids: Union[List[int], np.ndarray], skip_special_tokens: bool = True) -> str:
        """Decode token IDs to text."""
        if isinstance(ids, np.ndarray):
            ids = ids.tolist()

        if self.backend == "hf":
            return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)
        else:
            text = self._pure.decode(ids)
            if skip_special_tokens:
                for tok in self.special_tokens:
                    text = text.replace(tok, '')
            return text

    def decode_batch(self, ids_list: List[List[int]], skip_special_tokens: bool = True) -> List[str]:
        """Decode batch of token IDs."""
        if self.backend == "hf":
            return self.tokenizer.decode_batch(ids_list, skip_special_tokens=skip_special_tokens)
        else:
            return [self.decode(ids, skip_special_tokens) for ids in ids_list]

    def train(
        self,
        texts: List[str],
        vocab_size: int = 10000,
        min_frequency: int = 2,
        show_progress: bool = True
    ) -> 'BPETokenizer':
        """Train a new BPE tokenizer on texts."""
        if self.backend == "hf":
            trainer = BpeTrainer(
                vocab_size=vocab_size,
                min_frequency=min_frequency,
                special_tokens=self.special_tokens,
                show_progress=show_progress
            )
            # Train from iterator
            self.tokenizer.train_from_iterator(texts, trainer=trainer)
        else:
            raise NotImplementedError("Training only supported with HuggingFace backend. Install tokenizers package.")

        return self

    @classmethod
    def train_new(
        cls,
        texts: List[str],
        vocab_size: int = 10000,
        special_tokens: Optional[List[str]] = None,
        min_frequency: int = 2,
        backend: str = "auto"
    ) -> 'BPETokenizer':
        """Class method to train a new tokenizer."""
        tokenizer = cls(special_tokens=special_tokens, backend=backend)
        return tokenizer.train(texts, vocab_size, min_frequency)

    @classmethod
    def from_files(
        cls,
        vocab_path: str,
        merges_path: str,
        special_tokens: Optional[List[str]] = None,
        backend: str = "auto"
    ) -> 'BPETokenizer':
        """Load tokenizer from vocab.json and merges.txt files."""
        if backend == "hf" and HAS_TOKENIZERS:
            tokenizer = cls(special_tokens=special_tokens, backend="hf")
            tokenizer.tokenizer = HFTokenizer.from_file(vocab_path)
            # The merges are embedded in the vocab file for HF tokenizers
            return tokenizer
        else:
            tokenizer = cls(special_tokens=special_tokens, backend="pure")
            tokenizer._pure = PureBPE.from_files(vocab_path, merges_path, special_tokens)
            return tokenizer

    def save(self, path: str) -> None:
        """Save tokenizer to directory."""
        os.makedirs(path, exist_ok=True)

        if self.backend == "hf":
            self.tokenizer.save(os.path.join(path, "tokenizer.json"))
            # Also save vocab.json and merges.txt for compatibility
            vocab = self.tokenizer.get_vocab()
            with open(os.path.join(path, "vocab.json"), 'w', encoding='utf-8') as f:
                json.dump(vocab, f, ensure_ascii=False, indent=2)
            # Note: HF tokenizer doesn't expose merges directly in a simple way
            # We save the model file instead
        else:
            self._pure.save(
                os.path.join(path, "vocab.json"),
                os.path.join(path, "merges.txt")
            )

        # Save config
        config = {
            'special_tokens': self.special_tokens,
            'backend': self.backend,
            'vocab_size': self.vocab_size
        ]
        with open(os.path.join(path, "tokenizer_config.json"), 'w') as f:
            json.dump(config, f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'BPETokenizer':
        """Load tokenizer from directory."""
        config_path = os.path.join(path, "tokenizer_config.json")
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
            special_tokens = config.get('special_tokens')
            backend = config.get('backend', 'auto')
        else:
            special_tokens = None
            backend = 'auto'

        # Try HF format first
        tokenizer_json = os.path.join(path, "tokenizer.json")
        vocab_json = os.path.join(path, "vocab.json")
        merges_txt = os.path.join(path, "merges.txt")

        if os.path.exists(tokenizer_json) and HAS_TOKENIZERS:
            return cls.from_files(tokenizer_json, merges_txt, special_tokens, backend="hf")
        elif os.path.exists(vocab_json) and os.path.exists(merges_txt):
            return cls.from_files(vocab_json, merges_txt, special_tokens, backend="pure")
        else:
            raise FileNotFoundError(f"No tokenizer files found in {path]")

    def __call__(self, text: Union[str, List[str]], **kwargs) -> Union[List[int], List[List[int]]]:
        """Convenience call: encode text or batch."""
        if isinstance(text, str):
            return self.encode(text, **kwargs)
        else:
            return self.encode_batch(text, **kwargs)

    def get_special_token_id(self, token: str) -> Optional[int]:
        """Get ID of a special token."""
        if self.backend == "hf":
            return self.tokenizer.token_to_id(token)
        else:
            return self._pure.vocab.get(token)

    @property
    def eos_token_id(self) -> Optional[int]:
        return self.get_special_token_id("<|endoftext|>")

    @property
    def pad_token_id(self) -> Optional[int]:
        return self.get_special_token_id("<|pad|>")

    @property
    def unk_token_id(self) -> Optional[int]:
        return self.get_special_token_id("<|unk|>")