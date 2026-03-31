"""Batch inference using mlx_lm Python API with LoRA adapter."""

from __future__ import annotations

import argparse
import json
import logging
import os

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler
from transformers import AutoTokenizer

from customer_support_llm.config import settings
from customer_support_llm.inference.postprocess import constrain_by_intent

log = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch inference with LoRA adapter")
    p.add_argument("--model", default=settings.model_id)
    p.add_argument("--adapter", required=True, help="Path to LoRA adapter dir")
    p.add_argument("--test", default=str(settings.data_processed_dir / "test.jsonl"))
    p.add_argument("--out", default=str(settings.reports_json_dir / "predictions.jsonl"))
    p.add_argument("--system", default=settings.system_prompt)
    p.add_argument("--max-tokens", type=int, default=settings.max_tokens)
    p.add_argument("--temp", type=float, default=settings.temperature)
    p.add_argument("--every", type=int, default=50, help="Progress log frequency")
    return p.parse_args()


def iter_jsonl(path: str):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def extract_user_and_gold(rec: dict) -> tuple[str, str]:
    user_text = (rec.get("question") or "").strip()
    gold = (rec.get("answer") or rec.get("output") or rec.get("response") or "").strip()

    msgs = rec.get("messages")
    if (not user_text or not gold) and isinstance(msgs, list):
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
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ns = parse_args()

    if not os.path.isdir(ns.adapter):
        raise FileNotFoundError(f"Adapter dir not found: {ns.adapter}")
    if not os.path.isfile(ns.test):
        raise FileNotFoundError(f"Test file not found: {ns.test}")
    os.makedirs(os.path.dirname(ns.out) or ".", exist_ok=True)

    log.info("Loading model %s with adapter %s", ns.model, ns.adapter)
    model, tokenizer = load(ns.model, adapter_path=ns.adapter)

    written = 0
    with open(ns.out, "w", encoding="utf-8") as out_f:
        for rec in iter_jsonl(ns.test):
            question, gold = extract_user_and_gold(rec)
            if not question:
                continue

            meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
            category = rec.get("category") or meta.get("category")
            intent = rec.get("intent") or meta.get("intent")

            prompt = build_prompt(tokenizer, ns.system, question)
            sampler = make_sampler(temp=ns.temp)
            pred = generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=ns.max_tokens,
                sampler=sampler,
            )

            pred = constrain_by_intent(pred, question, intent)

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

            written += 1
            if ns.every and written % ns.every == 0:
                log.info("Wrote %d predictions...", written)

    log.info("Done: %d predictions -> %s", written, ns.out)


if __name__ == "__main__":
    main()
