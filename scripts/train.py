#!/usr/bin/env python
"""
Training script for Vert1xGPT.

Supports:
- Language modeling on text data (Shakespeare, custom datasets)
- Configurable model sizes (tiny, small, medium, large)
- Mixed precision training (simulated)
- Gradient accumulation
- Checkpointing and resuming
- WandB logging (optional)
"""

from __future__ import annotations
import argparse
import os
import sys
import json
import time
from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np
from tqdm import tqdm
import yaml

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vert1xgpt import (
    Vert1xGPT, Vert1xGPTConfig, get_preset_config,
    AdamW, Lion, CosineDecayWithWarmup, CrossEntropyLoss, ZLoss,
    BPETokenizer, set_seed, count_parameters, format_number,
    get_batches, create_causal_mask, AverageMeter, EarlyStopping,
    save_checkpoint, load_checkpoint, GradScaler
)


# =============================================================================
# Data Loading
# =============================================================================

def load_text_data(data_path: str) -> str:
    """Load text from file."""
    with open(data_path, 'r', encoding='utf-8') as f:
        return f.read()


def prepare_lm_data(
    text: str,
    tokenizer: BPETokenizer,
    seq_len: int,
    stride: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepare data for language modeling.

    Returns:
        input_ids: (num_sequences, seq_len)
        target_ids: (num_sequences, seq_len) - shifted by 1
    """
    # Encode entire text
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    token_ids = np.array(token_ids, dtype=np.int32)

    # Create sequences with sliding window
    if stride is None:
        stride = seq_len

    sequences = []
    targets = []

    for i in range(0, len(token_ids) - seq_len, stride):
        seq = token_ids[i:i + seq_len]
        tgt = token_ids[i + 1:i + seq_len + 1]
        if len(seq) == seq_len and len(tgt) == seq_len:
            sequences.append(seq)
            targets.append(tgt)

    return np.array(sequences), np.array(targets)


def load_shakespeare(data_dir: str = "data") -> str:
    """Load Shakespeare dataset."""
    path = Path(data_dir) / "shakespeare_all.txt"
    if path.exists():
        return load_text_data(str(path))
    else:
        # Try to download
        print("Shakespeare dataset not found. Please place shakespeare_all.txt in data/")
        raise FileNotFoundError(f"Dataset not found at {path}")


# =============================================================================
# Training Loop
# =============================================================================

def train_epoch(
    model: Vert1xGPT,
    train_inputs: np.ndarray,
    train_targets: np.ndarray,
    optimizer,
    loss_fn,
    batch_size: int,
    grad_accum_steps: int = 1,
    max_grad_norm: float = 1.0,
    scaler: Optional[GradScaler] = None,
    log_interval: int = 10,
    epoch: int = 0,
    use_wandb: bool = False
) -> dict:
    """Train for one epoch."""
    model.train_mode = True

    # Get batches
    batches = get_batches(batch_size, train_inputs, train_targets, shuffle=True)

    loss_meter = AverageMeter()
    grad_norm_meter = AverageMeter()

    optimizer.zero_grad()

    for batch_idx, (input_ids, target_ids) in enumerate(tqdm(batches, desc=f"Epoch {epoch}")):
        # Forward
        logits = model(input_ids)
        loss = loss_fn(logits, target_ids)

        # Scale loss for gradient accumulation
        loss_val = loss._data.item() / grad_accum_steps

        # Backward
        loss.backward()

        loss_meter.update(loss_val * grad_accum_steps)

        # Gradient accumulation step
        if (batch_idx + 1) % grad_accum_steps == 0:
            # Clip gradients
            grad_norm = optimizer.clip_grad_norm(max_grad_norm)
            grad_norm_meter.update(grad_norm)

            # Optimizer step
            optimizer.step()
            optimizer.zero_grad()

        # Logging
        if batch_idx % log_interval == 0:
            lr = optimizer.lr_scheduler.last_lr if optimizer.lr_scheduler else optimizer.lr
            print(f"  Batch {batch_idx}/{len(batches)} | "
                  f"Loss: {loss_meter.avg:.4f} | "
                  f"Grad Norm: {grad_norm_meter.avg:.4f} | "
                  f"LR: {lr:.6f}")

            if use_wandb:
                import wandb
                wandb.log({
                    'train/loss': loss_meter.avg,
                    'train/grad_norm': grad_norm_meter.avg,
                    'train/lr': lr,
                    'train/epoch': epoch,
                    'train/batch': batch_idx,
                })

    return {
        'loss': loss_meter.avg,
        'grad_norm': grad_norm_meter.avg,
    }


def evaluate(
    model: Vert1xGPT,
    val_inputs: np.ndarray,
    val_targets: np.ndarray,
    loss_fn,
    batch_size: int,
    max_batches: Optional[int] = None
) -> dict:
    """Evaluate on validation set."""
    model.train_mode = False

    batches = get_batches(batch_size, val_inputs, val_targets, shuffle=False)

    if max_batches:
        batches = batches[:max_batches]

    loss_meter = AverageMeter()

    for input_ids, target_ids in tqdm(batches, desc="Validation", leave=False):
        logits = model(input_ids)
        loss = loss_fn(logits, target_ids)
        loss_meter.update(loss._data.item())

    return {
        'loss': loss_meter.avg,
        'perplexity': np.exp(loss_meter.avg),
    }


def generate_sample(
    model: Vert1xGPT,
    tokenizer: BPETokenizer,
    prompt: str = "\n",
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.9
) -> str:
    """Generate text sample."""
    model.train_mode = False

    # Encode prompt
    input_ids = np.array([tokenizer.encode(prompt, add_special_tokens=False)])

    # Generate
    generated = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        stop_token=tokenizer.eos_token_id
    )

    # Decode
    return tokenizer.decode(generated[0], skip_special_tokens=True)


# =============================================================================
# Main Training Function
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Train Vert1xGPT")

    # Model config
    parser.add_argument("--preset", type=str, default="small",
                        choices=["tiny", "small", "medium", "large", "llama-1b", "llama-3b"],
                        help="Model preset")
    parser.add_argument("--config", type=str, help="Path to YAML config file")

    # Data
    parser.add_argument("--data", type=str, default="data/shakespeare_all.txt",
                        help="Path to training text file")
    parser.add_argument("--tokenizer", type=str, default="tokenizer",
                        help="Path to tokenizer directory")
    parser.add_argument("--seq-len", type=int, default=512,
                        help="Sequence length")
    parser.add_argument("--val-split", type=float, default=0.05,
                        help="Validation split ratio")

    # Training
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1,
                        help="Gradient accumulation steps")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--optimizer", type=str, default="adamw",
                        choices=["adamw", "lion", "sgd"])

    # Loss
    parser.add_argument("--loss", type=str, default="cross_entropy",
                        choices=["cross_entropy", "z_loss"])
    parser.add_argument("--z-coeff", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.0)

    # Checkpointing
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--save-every", type=int, default=1,
                        help="Save checkpoint every N epochs")
    parser.add_argument("--resume", type=str, help="Resume from checkpoint")

    # Logging
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--eval-interval", type=int, default=1,
                        help="Evaluate every N epochs")
    parser.add_argument("--sample-interval", type=int, default=5,
                        help="Generate sample every N epochs")
    parser.add_argument("--wandb", action="store_true", help="Use WandB logging")
    parser.add_argument("--wandb-project", type=str, default="vert1xgpt")
    parser.add_argument("--wandb-run", type=str, default=None)

    # System
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")

    args = parser.parse_args()

    # Set seed
    set_seed(args.seed)

    # Load config if provided
    if args.config:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        # Override with CLI args
        for k, v in vars(args).items():
            if v is not None:
                config[k] = v
        args = argparse.Namespace(**config)

    # Load tokenizer
    print(f"Loading tokenizer from {args.tokenizer}...")
    tokenizer = BPETokenizer.load(args.tokenizer)
    print(f"Tokenizer vocab size: {tokenizer.vocab_size}")

    # Update vocab size in model config
    vocab_size = tokenizer.vocab_size

    # Load data
    print(f"Loading data from {args.data}...")
    text = load_text_data(args.data)
    print(f"Text length: {len(text):,} characters")

    # Prepare sequences
    print("Preparing sequences...")
    input_ids, target_ids = prepare_lm_data(text, tokenizer, args.seq_len)
    print(f"Number of sequences: {len(input_ids):,}")

    # Train/val split
    n_val = int(len(input_ids) * args.val_split)
    val_inputs, val_targets = input_ids[:n_val], target_ids[:n_val]
    train_inputs, train_targets = input_ids[n_val:], target_ids[n_val:]
    print(f"Train: {len(train_inputs):,} | Val: {len(val_inputs):,}")

    # Create model
    print("Creating model...")
    if args.preset != "custom":
        model_config = get_preset_config(args.preset)
        model_config.vocab_size = vocab_size
        model_config.max_seq_len = args.seq_len
    else:
        model_config = Vert1xGPTConfig(
            vocab_size=vocab_size,
            dim=args.dim if hasattr(args, 'dim') else 512,
            n_layers=args.n_layers if hasattr(args, 'n_layers') else 6,
            n_heads=args.n_heads if hasattr(args, 'n_heads') else 8,
            n_kv_heads=args.n_kv_heads if hasattr(args, 'n_kv_heads') else 8,
            max_seq_len=args.seq_len,
        )

    model = model_config.create_model()
    print(model_summary(model))

    # Create optimizer
    params = model.parameters()
    if args.optimizer == "adamw":
        lr_scheduler = CosineDecayWithWarmup(
            lr_max=args.lr,
            lr_min=args.min_lr,
            warmup_steps=args.warmup_steps,
            decay_steps=len(train_inputs) // args.batch_size * args.epochs
        )
        optimizer = AdamW(
            params, lr=args.lr,
            beta1=args.beta1, beta2=args.beta2,
            weight_decay=args.weight_decay,
            lr_scheduler=lr_scheduler
        )
    elif args.optimizer == "lion":
        lr_scheduler = CosineDecayWithWarmup(
            lr_max=args.lr,
            lr_min=args.min_lr,
            warmup_steps=args.warmup_steps,
            decay_steps=len(train_inputs) // args.batch_size * args.epochs
        )
        optimizer = Lion(
            params, lr=args.lr,
            beta1=args.beta1, beta2=args.beta2,
            weight_decay=args.weight_decay,
            lr_scheduler=lr_scheduler
        )
    else:
        lr_scheduler = CosineDecayWithWarmup(
            lr_max=args.lr,
            lr_min=args.min_lr,
            warmup_steps=args.warmup_steps,
            decay_steps=len(train_inputs) // args.batch_size * args.epochs
        )
        optimizer = SGD(
            params, lr=args.lr,
            momentum=0.9, weight_decay=args.weight_decay,
            lr_scheduler=lr_scheduler
        )

    # Create loss function
    if args.loss == "cross_entropy":
        loss_fn = CrossEntropyLoss(label_smoothing=args.label_smoothing)
    else:
        loss_fn = ZLoss(z_coeff=args.z_coeff)

    # Mixed precision scaler
    scaler = GradScaler()

    # WandB
    if args.wandb:
        try:
            import wandb
            wandb.init(project=args.wandb_project, name=args.wandb_run, config=vars(args))
            wandb.watch(model)
        except ImportError:
            print("WandB not installed, skipping...")
            args.wandb = False

    # Resume from checkpoint
    start_epoch = 0
    best_val_loss = float('inf')
    if args.resume:
        print(f"Resuming from {args.resume}...")
        checkpoint_info = load_checkpoint(args.resume, model, optimizer, lr_scheduler)
        start_epoch = checkpoint_info['epoch']
        best_val_loss = checkpoint_info['best_val_loss']
        print(f"Resumed at epoch {start_epoch}, best val loss: {best_val_loss:.4f}")

    # Early stopping
    early_stopping = EarlyStopping(patience=10, mode='min')

    # Training loop
    print("\nStarting training...")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()

        # Train
        train_stats = train_epoch(
            model, train_inputs, train_targets,
            optimizer, loss_fn,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum,
            max_grad_norm=args.max_grad_norm,
            scaler=scaler,
            log_interval=args.log_interval,
            epoch=epoch,
            use_wandb=args.wandb
        )

        # Evaluate
        val_stats = {}
        if (epoch + 1) % args.eval_interval == 0:
            val_stats = evaluate(
                model, val_inputs, val_targets,
                loss_fn, args.batch_size,
                max_batches=50  # Limit validation batches for speed
            )

        # Generate sample
        sample_text = ""
        if (epoch + 1) % args.sample_interval == 0:
            print("\nGenerating sample...")
            sample_text = generate_sample(
                model, tokenizer,
                prompt="\n",
                max_new_tokens=200,
                temperature=0.8,
                top_k=50
            )
            print(f"Sample:\n{sample_text}\n")

        # Logging
        epoch_time = time.time() - epoch_start
        lr = optimizer.lr_scheduler.last_lr if optimizer.lr_scheduler else optimizer.lr

        print(f"Epoch {epoch+1}/{args.epochs} | "
              f"Time: {epoch_time:.1f}s | "
              f"Train Loss: {train_stats['loss']:.4f} | "
              f"Val Loss: {val_stats.get('loss', 'N/A'):.4f} | "
              f"Val PPL: {val_stats.get('perplexity', 'N/A'):.2f} | "
              f"LR: {lr:.6f}")

        if args.wandb:
            import wandb
            wandb.log({
                'epoch': epoch,
                'train/loss': train_stats['loss'],
                'val/loss': val_stats.get('loss'),
                'val/perplexity': val_stats.get('perplexity'),
                'lr': lr,
                'epoch_time': epoch_time,
            })

        # Save checkpoint
        if (epoch + 1) % args.save_every == 0:
            val_loss = val_stats.get('loss', train_stats['loss'])
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss

            checkpoint_path = save_dir / f"checkpoint_epoch{epoch+1}.pkl"
            save_checkpoint(
                str(checkpoint_path),
                model, optimizer, lr_scheduler,
                epoch + 1, epoch * len(train_inputs) // args.batch_size,
                best_val_loss,
                config=vars(args)
            )
            print(f"Saved checkpoint to {checkpoint_path}")

            if is_best:
                best_path = save_dir / "best_model.pkl"
                save_checkpoint(
                    str(best_path),
                    model, optimizer, lr_scheduler,
                    epoch + 1, epoch * len(train_inputs) // args.batch_size,
                    best_val_loss,
                    config=vars(args)
                )
                # Also save model weights only
                model.save(str(save_dir / "best_model.npz"))
                print(f"New best model saved!")

        # Early stopping
        if val_stats and early_stopping(val_stats['loss'], model):
            print(f"Early stopping triggered at epoch {epoch+1}")
            break

    # Save final model
    final_path = save_dir / "final_model.npz"
    model.save(str(final_path))
    print(f"\nFinal model saved to {final_path}")

    if args.wandb:
        import wandb
        wandb.finish()

    print("Training complete!")


if __name__ == "__main__":
    main()