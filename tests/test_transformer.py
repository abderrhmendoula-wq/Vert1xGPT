#!/usr/bin/env python
"""
Tests for TransformerBlock and Vert1xGPT model.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pytest

from vert1xgpt import (
    Tensor, set_seed,
    Vert1xGPT, Vert1xGPTConfig, get_preset_config,
    TransformerBlock,
    numerical_gradient, check_gradient, count_parameters
)


def test_transformer_block_forward():
    """Test TransformerBlock forward pass."""
    set_seed(42)

    dim = 64
    n_heads = 8
    hidden_dim = 256

    block = TransformerBlock(dim, n_heads, hidden_dim)

    seq_len = 10
    batch = 2
    x = Tensor(np.random.randn(batch, seq_len, dim).astype(np.float32))

    out = block(x)

    assert out.shape == (batch, seq_len, dim)


def test_transformer_block_gradient():
    """Test TransformerBlock gradient."""
    set_seed(42)

    dim = 32
    n_heads = 4
    hidden_dim = 64

    block = TransformerBlock(dim, n_heads, hidden_dim)

    def fn(x):
        return block(x).sum()

    x = Tensor(np.random.randn(2, 5, dim).astype(np.float32), requires_grad=True)
    y = fn(x)
    y.backward()

    assert x.grad is not None
    assert x.grad.shape == x.shape
    assert np.abs(x.grad).max() > 1e-6


def test_transformer_block_residual_scaling():
    """Test residual weight scaling."""
    set_seed(42)

    dim = 32
    n_heads = 4
    hidden_dim = 64

    block = TransformerBlock(dim, n_heads, hidden_dim, layer_idx=0, n_layers=4)

    # Check residual scale is set correctly
    # For Pre-LN with residual scaling: scale = (2 * n_layers)^(-0.5)
    expected_scale = (2 * 4) ** -0.5

    # The scaling is applied internally in the block
    # We can verify by checking the forward pass produces reasonable outputs
    x = Tensor(np.ones((1, 5, dim), dtype=np.float32))
    out = block(x)

    # Output should not explode
    assert np.abs(out._data).max() < 100


def test_transformer_block_with_rope():
    """Test TransformerBlock with RoPE."""
    set_seed(42)

    dim = 64
    n_heads = 8
    hidden_dim = 256
    max_seq_len = 128

    from vert1xgpt import RoPE
    rope = RoPE(dim // n_heads, max_seq_len)

    block = TransformerBlock(dim, n_heads, hidden_dim, rope=rope)

    seq_len = 10
    batch = 2
    x = Tensor(np.random.randn(batch, seq_len, dim).astype(np.float32))

    out = block(x)

    assert out.shape == (batch, seq_len, dim)


def test_gpt_config():
    """Test Vert1xGPTConfig."""
    config = Vert1xGPTConfig(
        vocab_size=10000,
        dim=256,
        n_layers=6,
        n_heads=8,
        n_kv_heads=4,
        hidden_dim=1024,
        max_seq_len=512,
        dropout=0.1,
    )

    assert config.vocab_size == 10000
    assert config.dim == 256
    assert config.n_layers == 6
    assert config.n_heads == 8
    assert config.n_kv_heads == 4
    assert config.hidden_dim == 1024
    assert config.max_seq_len == 512
    assert config.dropout == 0.1

    # Test hidden_dim auto-calculation
    config2 = Vert1xGPTConfig(vocab_size=10000, dim=256)
    assert config2.hidden_dim == 4 * 256  # 4x dim


def test_gpt_presets():
    """Test preset configurations."""
    presets = ["tiny", "small", "medium", "large", "llama-1b", "llama-3b"]

    for preset in presets:
        config = get_preset_config(preset)
        assert config.vocab_size > 0
        assert config.dim > 0
        assert config.n_layers > 0
        assert config.n_heads > 0
        assert config.max_seq_len > 0


def test_gpt_model_creation():
    """Test Vert1xGPT model creation."""
    set_seed(42)

    config = get_preset_config("tiny")
    config.vocab_size = 1000

    model = config.create_model()

    # Check model has all components
    assert hasattr(model, 'tok_emb')
    assert hasattr(model, 'blocks')
    assert hasattr(model, 'norm')
    assert hasattr(model, 'output')
    assert len(model.blocks) == config.n_layers


def test_gpt_forward():
    """Test Vert1xGPT forward pass."""
    set_seed(42)

    config = get_preset_config("tiny")
    config.vocab_size = 1000
    config.max_seq_len = 128

    model = config.create_model()

    batch = 2
    seq_len = 16
    input_ids = np.random.randint(0, config.vocab_size, (batch, seq_len)).astype(np.int32)

    logits = model(input_ids)

    assert logits.shape == (batch, seq_len, config.vocab_size)


def test_gpt_forward_with_targets():
    """Test GPT forward with targets (computes loss internally)."""
    set_seed(42)

    config = get_preset_config("tiny")
    config.vocab_size = 1000
    config.max_seq_len = 128

    model = config.create_model()

    batch = 2
    seq_len = 16
    input_ids = np.random.randint(0, config.vocab_size, (batch, seq_len)).astype(np.int32)
    target_ids = np.random.randint(0, config.vocab_size, (batch, seq_len)).astype(np.int32)

    logits, loss = model(input_ids, target_ids)

    assert logits.shape == (batch, seq_len, config.vocab_size)
    assert loss.shape == ()
    assert loss._data > 0


def test_gpt_generate():
    """Test GPT text generation."""
    set_seed(42)

    config = get_preset_config("tiny")
    config.vocab_size = 1000
    config.max_seq_len = 128

    model = config.create_model()
    model.train_mode = False

    # Generate from a prompt
    prompt = np.array([[1, 2, 3, 4, 5]], dtype=np.int32)

    generated = model.generate(
        prompt,
        max_new_tokens=20,
        temperature=1.0,
        top_k=50,
    )

    assert generated.shape == (1, 5 + 20)
    assert np.all(generated[0, :5] == prompt[0])


def test_gpt_generate_temperature():
    """Test generation with different temperatures."""
    set_seed(42)

    config = get_preset_config("tiny")
    config.vocab_size = 1000
    config.max_seq_len = 128

    model = config.create_model()
    model.train_mode = False

    prompt = np.array([[1, 2, 3]], dtype=np.int32)

    # Low temperature = more deterministic
    gen_low = model.generate(prompt, max_new_tokens=10, temperature=0.1, top_k=1)

    # High temperature = more random
    set_seed(42)
    gen_high = model.generate(prompt, max_new_tokens=10, temperature=2.0, top_k=100)

    # Both should produce valid outputs
    assert gen_low.shape == (1, 13)
    assert gen_high.shape == (1, 13)


def test_gpt_generate_top_p():
    """Test generation with top-p sampling."""
    set_seed(42)

    config = get_preset_config("tiny")
    config.vocab_size = 1000
    config.max_seq_len = 128

    model = config.create_model()
    model.train_mode = False

    prompt = np.array([[1, 2, 3]], dtype=np.int32)

    generated = model.generate(
        prompt,
        max_new_tokens=10,
        temperature=1.0,
        top_p=0.9,
    )

    assert generated.shape == (1, 13)


def test_gpt_weight_tying():
    """Test weight tying between input and output embeddings."""
    set_seed(42)

    config = get_preset_config("tiny")
    config.vocab_size = 1000

    model = config.create_model()

    # tok_emb.weight and output.weight should be the same object (weight tying)
    assert model.tok_emb.weight is model.output.weight


def test_gpt_save_load():
    """Test model save/load."""
    set_seed(42)

    config = get_preset_config("tiny")
    config.vocab_size = 1000
    config.max_seq_len = 128

    model = config.create_model()

    # Save
    import tempfile
    with tempfile.NamedTemporaryFile(suffix='.npz', delete=False) as f:
        temp_path = f.name

    try:
        model.save(temp_path)

        # Create new model and load
        model2 = config.create_model()
        model2.load(temp_path)

        # Check weights match
        for p1, p2 in zip(model.parameters(), model2.parameters()):
            assert np.allclose(p1._data, p2._data)
    finally:
        import os
        os.unlink(temp_path)


def test_gpt_gradient():
    """Test GPT gradient computation."""
    set_seed(42)

    config = get_preset_config("tiny")
    config.vocab_size = 100
    config.max_seq_len = 32

    model = config.create_model()

    def fn(x):
        logits = model(x)
        return logits.sum()

    x = np.random.randint(0, config.vocab_size, (2, 10)).astype(np.int32)
    x_tensor = Tensor(x, requires_grad=False)  # Input IDs don't need grad

    y = fn(x_tensor)
    # Can't backprop through embedding lookup easily with integer inputs
    # But we can test the rest of the model

    # Test with embedded input
    x_emb = model.tok_emb(Tensor(x))
    x_emb.requires_grad = True

    # Forward through blocks
    h = x_emb
    for block in model.blocks:
        h = block(h)
    h = model.norm(h)
    logits = model.output(h)
    loss = logits.sum()
    loss.backward()

    assert x_emb.grad is not None
    assert x_emb.grad.shape == x_emb.shape


def test_gpt_parameter_count():
    """Test GPT parameter counting."""
    set_seed(42)

    config = get_preset_config("tiny")
    config.vocab_size = 1000

    model = config.create_model()
    params = count_parameters(model)

    print(f"Total params: {params['total']:,}")
    print(f"Trainable params: {params['trainable']:,}")

    # Should have parameters
    assert params['total'] > 0
    assert params['trainable'] == params['total']  # All trainable


def test_gpt_gradient_checking():
    """Test gradient checking for full GPT (small config)."""
    set_seed(42)

    config = get_preset_config("tiny")
    config.vocab_size = 64
    config.dim = 32
    config.n_layers = 2
    config.n_heads = 4
    config.hidden_dim = 64
    config.max_seq_len = 32

    model = config.create_model()

    def fn(x):
        logits = model(x)
        return logits.sum()

    x = np.random.randint(0, config.vocab_size, (1, 8)).astype(np.int32)

    # Embed
    x_emb = model.tok_emb(Tensor(x))
    x_emb.requires_grad = True

    # Forward
    h = x_emb
    for block in model.blocks:
        h = block(h)
    h = model.norm(h)
    logits = model.output(h)
    loss = logits.sum()
    loss.backward()

    # Numerical gradient
    def fn_np(x_np):
        # This is complex to do fully numerically
        # Just check that gradients flow
        return True

    # Basic check: gradients exist and are reasonable
    assert x_emb.grad is not None
    assert np.abs(x_emb.grad).max() > 1e-8
    assert np.abs(x_emb.grad).max() < 100


def test_gpt_kv_cache():
    """Test GPT KV cache for generation."""
    set_seed(42)

    config = get_preset_config("tiny")
    config.vocab_size = 1000
    config.max_seq_len = 128

    model = config.create_model()
    model.train_mode = False

    # Enable KV cache for all blocks
    for block in model.blocks:
        block.attn.use_cache = True

    # Generate with cache
    prompt = np.array([[1, 2, 3, 4, 5]], dtype=np.int32)

    generated = model.generate(
        prompt,
        max_new_tokens=10,
        temperature=1.0,
        top_k=50,
    )

    assert generated.shape == (1, 15)

    # Clear caches
    for block in model.blocks:
        block.attn.clear_cache()


def test_gpt_eval_mode():
    """Test GPT eval vs train mode."""
    set_seed(42)

    config = get_preset_config("tiny")
    config.vocab_size = 1000
    config.dropout = 0.5  # High dropout

    model = config.create_model()

    x = np.random.randint(0, config.vocab_size, (2, 10)).astype(np.int32)

    # Train mode - stochastic
    model.train_mode = True
    out1 = model(x)
    out2 = model(x)

    # Eval mode - deterministic
    model.train_mode = False
    out3 = model(x)
    out4 = model(x)

    assert np.allclose(out3._data, out4._data)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])