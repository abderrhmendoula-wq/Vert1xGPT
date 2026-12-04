#!/usr/bin/env python
"""
Inference script for Vert1xGPT.

Supports:
- Text generation with various sampling strategies
- Interactive chat mode
- Batch generation
- Model loading from checkpoints or weight files
"""

from __future__ import annotations
import argparse
import sys
import os
import json
import time
from pathlib import Path
from typing import Optional, List

import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vert1xgpt import (
    Vert1xGPT, Vert1xGPTConfig, get_preset_config,
    BPETokenizer, set_seed, count_parameters, format_number,
    load_checkpoint
)


def load_model_and_tokenizer(
    model_path: str,
    tokenizer_path: str,
    preset: Optional[str] = None,
    config_path: Optional[str] = None,
    device: str = "cpu"
) -> tuple:
    """Load model and tokenizer."""
    # Load tokenizer
    print(f"Loading tokenizer from {tokenizer_path}...")
    tokenizer = BPETokenizer.load(tokenizer_path)
    print(f"Tokenizer vocab size: {tokenizer.vocab_size}")

    # Load model config
    if config_path:
        import yaml
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        config = Vert1xGPTConfig(**config_dict)
        config.vocab_size = tokenizer.vocab_size
    elif preset:
        config = get_preset_config(preset)
        config.vocab_size = tokenizer.vocab_size
    else:
        # Try to infer from checkpoint
        config = Vert1xGPTConfig(vocab_size=tokenizer.vocab_size)

    # Create model
    print("Creating model...")
    model = config.create_model()

    # Load weights
    if model_path.endswith('.npz'):
        print(f"Loading weights from {model_path}...")
        model.load(model_path)
    elif model_path.endswith('.pkl'):
        print(f"Loading checkpoint from {model_path}...")
        load_checkpoint(model_path, model, None, None)
    else:
        raise ValueError(f"Unknown model file format: {model_path}")

    model.train_mode = False
    print(f"Model loaded: {count_parameters(model)['total']:,} parameters")

    return model, tokenizer


def generate_text(
    model: Vert1xGPT,
    tokenizer: BPETokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    stop_tokens: Optional[List[int]] = None,
    seed: Optional[int] = None
) -> str:
    """Generate text from prompt."""
    if seed is not None:
        set_seed(seed)

    # Encode prompt
    input_ids = tokenizer.encode(prompt, add_special_tokens=False)
    input_ids = np.array([input_ids], dtype=np.int32)

    # Generate
    print(f"Generating {max_new_tokens} tokens...")
    start_time = time.time()

    generated = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        stop_token=stop_tokens[0] if stop_tokens else None
    )

    elapsed = time.time() - start_time
    tokens_per_sec = max_new_tokens / elapsed

    # Decode
    output_text = tokenizer.decode(generated[0], skip_special_tokens=True)

    print(f"Generated in {elapsed:.2f}s ({tokens_per_sec:.1f} tokens/s)")
    return output_text


def interactive_chat(
    model: Vert1xGPT,
    tokenizer: BPETokenizer,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.9,
    system_prompt: str = ""
) -> None:
    """Interactive chat loop."""
    print("\n" + "=" * 60)
    print("Interactive Chat Mode (type 'quit' or 'exit' to end)")
    print("=" * 60)

    conversation_history = system_prompt

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting...")
            break

        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break

        if not user_input:
            continue

        # Add to conversation
        conversation_history += f"\nUser: {user_input}\nAssistant:"

        # Generate response
        response = generate_text(
            model, tokenizer,
            prompt=conversation_history,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )

        # Extract only the new part
        response = response[len(conversation_history):].strip()

        print(f"Assistant: {response}")

        # Update conversation history
        conversation_history += f" {response}"

        # Keep history manageable
        if len(conversation_history) > 4000:
            # Keep last 2000 chars
            conversation_history = conversation_history[-2000:]


def batch_generate(
    model: Vert1xGPT,
    tokenizer: BPETokenizer,
    prompts: List[str],
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 1.0,
) -> List[str]:
    """Generate for multiple prompts in batch."""
    results = []

    for i, prompt in enumerate(prompts):
        print(f"\nGenerating {i+1}/{len(prompts)}...")
        output = generate_text(
            model, tokenizer,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        results.append(output)

    return results


def main():
    parser = argparse.ArgumentParser(description="Vert1xGPT Inference")

    # Model
    parser.add_argument("--model", type=str, required=True,
                        help="Path to model file (.npz or .pkl)")
    parser.add_argument("--tokenizer", type=str, default="tokenizer",
                        help="Path to tokenizer directory")
    parser.add_argument("--preset", type=str,
                        choices=["tiny", "small", "medium", "large", "llama-1b", "llama-3b"],
                        help="Model preset (if not loading from config)")
    parser.add_argument("--config", type=str, help="Path to model config YAML")

    # Generation
    parser.add_argument("--prompt", type=str, default="",
                        help="Prompt text (if not provided, uses interactive mode)")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=None, help="Random seed")

    # Modes
    parser.add_argument("--interactive", action="store_true",
                        help="Interactive chat mode")
    parser.add_argument("--batch-file", type=str,
                        help="File with prompts (one per line) for batch generation")
    parser.add_argument("--output-file", type=str,
                        help="Save generated text to file")

    # System
    parser.add_argument("--system-prompt", type=str, default="",
                        help="System prompt for chat mode")
    parser.add_argument("--device", type=str, default="cpu")

    args = parser.parse_args()

    # Set seed if provided
    if args.seed is not None:
        set_seed(args.seed)

    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(
        args.model, args.tokenizer, args.preset, args.config, args.device
    )

    # Determine stop tokens
    stop_tokens = []
    if tokenizer.eos_token_id is not None:
        stop_tokens.append(tokenizer.eos_token_id)

    if args.interactive or not args.prompt:
        # Interactive mode
        interactive_chat(
            model, tokenizer,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            system_prompt=args.system_prompt
        )
    elif args.batch_file:
        # Batch mode from file
        with open(args.batch_file, 'r', encoding='utf-8') as f:
            prompts = [line.strip() for line in f if line.strip()]

        print(f"Batch generating for {len(prompts)} prompts...")
        results = batch_generate(
            model, tokenizer, prompts,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )

        if args.output_file:
            with open(args.output_file, 'w', encoding='utf-8') as f:
                for prompt, output in zip(prompts, results):
                    f.write(f"Prompt: {prompt}\n")
                    f.write(f"Output: {output}\n")
                    f.write("=" * 80 + "\n")
            print(f"Results saved to {args.output_file}")
        else:
            for prompt, output in zip(prompts, results):
                print(f"\nPrompt: {prompt}")
                print(f"Output: {output}")
                print("-" * 80)
    else:
        # Single prompt generation
        output = generate_text(
            model, tokenizer,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            stop_tokens=stop_tokens,
            seed=args.seed
        )

        print(f"\nPrompt: {args.prompt}")
        print(f"Generated:\n{output}")

        if args.output_file:
            with open(args.output_file, 'w', encoding='utf-8') as f:
                f.write(output)
            print(f"\nSaved to {args.output_file}")


if __name__ == "__main__":
    main()