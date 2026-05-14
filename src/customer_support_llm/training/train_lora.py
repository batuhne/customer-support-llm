"""LoRA fine-tuning launcher for MLX."""

from __future__ import annotations

import argparse
import logging
import os
import re
import subprocess

from customer_support_llm.config import settings

log = logging.getLogger(__name__)

_CHECKPOINT_RE = re.compile(r"^\d+_adapters\.safetensors$")


def _dir_has_splits(path: str) -> bool:
    required = ["train.jsonl", "valid.jsonl"]
    return all(
        os.path.isfile(os.path.join(path, f)) and os.path.getsize(os.path.join(path, f)) > 0
        for f in required
    )


def find_latest_checkpoint(adapter_path: str) -> str | None:
    """Return path to the highest-numbered NNNN_adapters.safetensors, or None."""
    if not os.path.isdir(adapter_path):
        return None
    files = [f for f in os.listdir(adapter_path) if _CHECKPOINT_RE.match(f)]
    if not files:
        return None
    files.sort()
    return os.path.join(adapter_path, files[-1])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LoRA fine-tuning via MLX")
    p.add_argument("--model", default=settings.model_id)
    p.add_argument(
        "--data",
        default=str(settings.data_processed_dir),
        help="Directory containing train.jsonl and valid.jsonl",
    )
    p.add_argument("--config", default="configs/lora.yaml", help="YAML config with LoRA parameters")
    p.add_argument("--iters", type=int, default=settings.train_iters)
    p.add_argument("--batch-size", type=int, default=settings.batch_size)
    p.add_argument("--learning-rate", type=float, default=settings.learning_rate)
    p.add_argument("--max-seq-length", type=int, default=settings.max_seq_len)
    p.add_argument("--adapter-path", default=str(settings.adapter_dir))
    p.add_argument("--grad-accumulation-steps", type=int, default=settings.grad_accum_steps)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--steps-per-eval", type=int, default=100)
    p.add_argument("--steps-per-report", type=int, default=20)
    p.add_argument("--mask-prompt", action="store_true", default=True)
    p.add_argument(
        "--grad-checkpoint",
        action="store_true",
        default=True,
        help="Trade compute for memory via gradient checkpointing",
    )
    p.add_argument(
        "--no-resume",
        action="store_true",
        help="Start fresh even if there are numbered checkpoints in adapter-path",
    )
    return p.parse_args()


def validate(ns: argparse.Namespace) -> None:
    if not _dir_has_splits(ns.data):
        raise FileNotFoundError(f"Data dir must contain train.jsonl and valid.jsonl: {ns.data}")
    if ns.config and not os.path.isfile(ns.config):
        raise FileNotFoundError(f"Config not found: {ns.config}")
    os.makedirs(ns.adapter_path, exist_ok=True)


def build_command(ns: argparse.Namespace) -> list[str]:
    cmd = [
        "python",
        "-m",
        "mlx_lm",
        "lora",
        "--model",
        ns.model,
        "--train",
        "--data",
        ns.data,
        "--iters",
        str(ns.iters),
        "--batch-size",
        str(ns.batch_size),
        "--learning-rate",
        str(ns.learning_rate),
        "--max-seq-length",
        str(ns.max_seq_length),
        "--adapter-path",
        ns.adapter_path,
        "--grad-accumulation-steps",
        str(ns.grad_accumulation_steps),
        "--save-every",
        str(ns.save_every),
        "--steps-per-eval",
        str(ns.steps_per_eval),
        "--steps-per-report",
        str(ns.steps_per_report),
    ]
    if ns.config:
        cmd.extend(["-c", ns.config])
    if ns.mask_prompt:
        cmd.append("--mask-prompt")
    if ns.grad_checkpoint:
        cmd.append("--grad-checkpoint")
    if not ns.no_resume:
        latest = find_latest_checkpoint(ns.adapter_path)
        if latest:
            cmd.extend(["--resume-adapter-file", latest])
            log.info("Resuming from checkpoint: %s", latest)
    return cmd


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ns = parse_args()
    validate(ns)
    cmd = build_command(ns)
    log.info("Launching: %s", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        raise SystemExit(
            f"mlx_lm lora failed (exit {e.returncode}). Command: {' '.join(cmd)}"
        ) from e
    log.info("Adapters saved to %s", ns.adapter_path)


if __name__ == "__main__":
    main()
