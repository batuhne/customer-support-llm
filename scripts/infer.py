"""
Batch inference with MLX (`mlx_lm generate`) using a trained LoRA adapter.

Reads a processed split (default: data/processed/test.jsonl) and produces
predictions under reports/json/predictions.jsonl.

We rebuild the generation prompt with the model's chat template by setting
`add_generation_prompt=True` (via transformers tokenizer) so that mlx-lm
receives the correct serialized prompt string.

Usage:
  python scripts/infer.py \
    --adapter models/adapters/bitext-lora \
    --test data/processed/test.jsonl \
    --out reports/json/predictions.jsonl \
    --system "You are a concise, helpful customer support agent. Preserve placeholders exactly."
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from typing import Any, Dict, Iterable, List, Optional

from transformers import AutoTokenizer
from scripts.postprocess import constrain_by_intent 

MODEL_ID_DEFAULT = "meta-llama/Llama-3.2-3B-Instruct"
TEST_PATH_DEFAULT = "data/processed/test.jsonl"
OUT_PATH_DEFAULT = "reports/json/predictions.jsonl"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch inference via mlx-lm generate")
    p.add_argument("--model", default=MODEL_ID_DEFAULT, help="HF model id or local path")
    p.add_argument("--adapter", required=True, help="Path to LoRA adapter directory")
    p.add_argument("--test", default=TEST_PATH_DEFAULT, help="JSONL with fields question/answer/... or messages[]")
    p.add_argument("--out", default=OUT_PATH_DEFAULT, help="Output predictions JSONL")
    p.add_argument(
        "--system",
        default="You are a concise, helpful customer support agent. Preserve placeholders exactly.",
        help="System prompt used to build the serialized chat template.",
    )
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--temp", type=float, default=0.2)
    p.add_argument("--every", type=int, default=50, help="Progress print frequency")
    p.add_argument("--timeout", type=int, default=180, help="Per-sample timeout (seconds)")
    p.add_argument("--quiet", action="store_true", help="Silence stderr from mlx_lm generate")
    return p.parse_args()


def ensure_io(ns: argparse.Namespace) -> None:
    if not os.path.isdir(ns.adapter):
        raise FileNotFoundError(f"Adapter directory not found: {ns.adapter}")
    if not os.path.isfile(ns.test):
        raise FileNotFoundError(f"Test file not found: {ns.test}")
    out_dir = os.path.dirname(ns.out) or "."
    os.makedirs(out_dir, exist_ok=True)


def iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def extract_user_and_gold(rec: Dict[str, Any]) -> tuple[str, str]:
    """
    Returns (user_text, gold_text).
    - user_text: from rec['question'] OR first messages[role='user']
    - gold_text: from rec['answer']/['output']/['response'] OR first messages[role='assistant']
    """
    user_text = (rec.get("question") or "").strip()
    gold = (rec.get("answer") or rec.get("output") or rec.get("response") or "").strip()

    msgs = rec.get("messages")
    if (not user_text or not gold) and isinstance(msgs, list):
        # prefer the FIRST occurrence
        if not user_text:
            for m in msgs:
                if isinstance(m, dict) and m.get("role") == "user":
                    c = (m.get("content") or "").strip()
                    if c:
                        user_text = c
                        break
        if not gold:
            for m in msgs:
                if isinstance(m, dict) and m.get("role") == "assistant":
                    c = (m.get("content") or "").strip()
                    if c:
                        gold = c
                        break
    return user_text, gold


def build_prompt(tokenizer: AutoTokenizer, system_msg: str, user_msg: str) -> str:
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]
    # assistant header so generation continues from assistant turn
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def clean_generate_output(raw: str) -> str:
    """
    Extract model's text from `mlx_lm generate` stdout.
    The useful content is between the first and second '==========' lines.
    Falls back by removing metric lines if separators are missing.
    """
    lines: List[str] = [l for l in raw.splitlines() if l.strip()]

    # Preferred path: between separators
    try:
        first = next(i for i, l in enumerate(lines) if l.strip().startswith("=========="))
        second = next(i for i, l in enumerate(lines[first + 1 :], start=first + 1) if l.strip().startswith("=========="))
        text = "\n".join(lines[first + 1 : second]).strip()
        if text:
            return text
    except StopIteration:
        pass

    # Fallback: remove metric lines
    metric_prefixes = ("Prompt:", "Generation:", "Peak memory:")
    text_lines = [l for l in lines if not any(l.strip().startswith(p) for p in metric_prefixes)]
    return "\n".join(text_lines).strip()


def generate_one(
    model_id: str,
    adapter_dir: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    timeout: int,
    quiet: bool,
) -> str:
    """
    Call `python -m mlx_lm generate` and return cleaned text from stdout.
    """
    cmd_list = [
        "python", "-m", "mlx_lm", "generate",
        "--model", model_id,
        "--adapter-path", adapter_dir,
        "--prompt", prompt,
        "--max-tokens", str(max_tokens),
        "--temp", str(temperature),
        "--verbose", "0",
    ]

    try:
        result = subprocess.run(
            cmd_list,
            stdout=subprocess.PIPE,
            stderr=(subprocess.DEVNULL if quiet else subprocess.PIPE),
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return "[ERROR] generation timeout"

    if result.returncode != 0:
        return f"[ERROR] generate failed (code {result.returncode})"

    return clean_generate_output(result.stdout or "")


def main() -> None:
    ns = parse_args()
    ensure_io(ns)

    tokenizer = AutoTokenizer.from_pretrained(ns.model)

    written = 0
    with open(ns.out, "w", encoding="utf-8") as out_f:
        for i, rec in enumerate(iter_jsonl(ns.test), 1):
            # 1) input & gold
            question, gold = extract_user_and_gold(rec)
            if not question:
                continue

            # 2) labels: category / intent (support meta.*)
            meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
            category: Optional[str] = rec.get("category") or meta.get("category")
            intent: Optional[str] = rec.get("intent") or meta.get("intent")

            # 3) prompt & generation
            prompt = build_prompt(tokenizer, ns.system, question)
            pred = generate_one(
                ns.model, ns.adapter, prompt, ns.max_tokens, ns.temp, ns.timeout, ns.quiet
            )

            # 3.5) post-process
            pred = constrain_by_intent(pred, question, intent)

            # 4) write one line
            json.dump(
                {
                    "question": question,
                    "gold": gold,
                    "prediction": pred,
                    "category": category,
                    "intent": intent,
                },
                out_f,
                ensure_ascii=False,
            )
            out_f.write("\n")
            out_f.flush()
            os.fsync(out_f.fileno())

            written += 1
            if ns.every and (written % ns.every == 0):
                print(f"[info] wrote {written} predictions...", flush=True)

    print(f"[ok] wrote {written} predictions → {ns.out}")


if __name__ == "__main__":
    main()
