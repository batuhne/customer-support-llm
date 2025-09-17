"""
MLX LoRA fine-tuning launcher for Llama-3.2-3B-Instruct.

This script is a thin, robust wrapper around `python -m mlx_lm.lora`.
We validate inputs, build the CLI, and execute it with clear logs.

Usage:
  python scripts/train_lora.py \
    --model meta-llama/Llama-3.2-3B-Instruct \
    --train data/processed/train.jsonl \
    --val data/processed/val.jsonl \
    --iters 1000 \
    --batch-size 1 \
    --lora-r 16 \
    --lora-alpha 32 \
    --lora-dropout 0.05 \
    --learning-rate 1e-5 \
    --max-seq-len 2048 \
    --out-dir models/adapters/bitext-lora
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
from typing import List


def file_nonempty(path: str) -> bool:
    return os.path.isfile(path) and os.path.getsize(path) > 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LoRA fine-tuning via MLX on Apple Silicon")
    p.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct",
                   help="Hugging Face model id or local path")
    p.add_argument("--train", default="data/processed/train.jsonl", help="Training JSONL path")
    p.add_argument("--val", default="data/processed/val.jsonl", help="Validation JSONL path")
    p.add_argument("--iters", type=int, default=1000, help="Total training iterations")
    p.add_argument("--batch-size", type=int, default=1, help="Global batch size used by mlx-lm")
    p.add_argument("--lora-r", type=int, default=16, help="LoRA rank")
    p.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha")
    p.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout")
    p.add_argument("--learning-rate", type=float, default=1e-5, help="Learning rate")
    p.add_argument("--max-seq-len", type=int, default=2048, help="Max sequence length")
    p.add_argument("--out-dir", default="models/adapters/bitext-lora", help="Where to save LoRA adapters")
    # Advanced toggles (kept minimal for clarity)
    p.add_argument("--grad-accum-steps", type=int, default=1,
                   help="Gradient accumulation steps (if supported by mlx-lm version)")
    return p.parse_args()


def validate_inputs(ns: argparse.Namespace) -> None:
    if not file_nonempty(ns.train):
        raise FileNotFoundError(f"Train file not found or empty: {ns.train}")
    if not file_nonempty(ns.val):
        raise FileNotFoundError(f"Val file not found or empty: {ns.val}")
    if ns.iters <= 0:
        raise ValueError("--iters must be > 0")
    if ns.batch_size <= 0:
        raise ValueError("--batch-size must be > 0")
    if ns.max_seq_len <= 0:
        raise ValueError("--max-seq-len must be > 0")
    os.makedirs(ns.out_dir, exist_ok=True)


def build_command(ns: argparse.Namespace) -> List[str]:
    """
    Build `python -m mlx_lm.lora` command. We only include stable flags.
    If your mlx-lm version supports extra flags, extend here carefully.
    """
    parts = [
        "python", "-m", "mlx_lm.lora",
        "--model", ns.model,
        "--train",
        "--data", ns.train,
        "--val-data", ns.val,
        "--iters", str(ns.iters),
        "--batch-size", str(ns.batch_size),
        "--lora-r", str(ns.lora_r),
        "--lora-alpha", str(ns.lora_alpha),
        "--lora-dropout", str(ns.lora_dropout),
        "--learning-rate", str(ns.learning_rate),
        "--max-seq-len", str(ns.max_seq_len),
        "--save-dir", ns.out_dir,
    ]

    # Some mlx-lm versions accept --grad-accum-steps; include if >1 to avoid surprises on older versions.
    if ns.grad_accum_steps > 1:
        parts.extend(["--grad-accum-steps", str(ns.grad_accum_steps)])

    # Quote only at the shell layer (subprocess will handle safely when list-form is used)
    return [shlex.quote(p) if " " in p else p for p in parts]


def main() -> None:
    ns = parse_args()
    validate_inputs(ns)
    cmd = build_command(ns)
    print("[info] launching LoRA training:")
    print("       " + " ".join(cmd))
    try:
        proc = subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        raise SystemError(f"mlx-lm.lora failed with exit code {e.returncode}") from e

    if proc.returncode == 0:
        print(f"[ok] LoRA adapters saved under: {ns.out_dir}")


if __name__ == "__main__":
    main()
