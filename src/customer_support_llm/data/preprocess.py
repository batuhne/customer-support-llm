"""Preprocess Bitext dataset into Llama-style training JSONL splits."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
from collections import Counter
from dataclasses import dataclass

from datasets import load_dataset
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

from customer_support_llm.config import settings
from customer_support_llm.evaluation.placeholders import validate_placeholders

log = logging.getLogger(__name__)

DEFAULT_RATIOS = (0.90, 0.05, 0.05)


@dataclass(frozen=True)
class Example:
    question: str
    answer: str
    category: str | None
    intent: str | None


def _warn_malformed(text: str, label: str) -> None:
    bad = validate_placeholders(text)
    if bad:
        log.warning("Malformed placeholder in %s: %s", label, bad)


def iter_local_jsonl(path: str):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_rows_from_local(path: str) -> list[Example]:
    rows: list[Example] = []
    for rec in iter_local_jsonl(path):
        q = (rec.get("instruction") or rec.get("question") or "").strip()
        a = (rec.get("response") or rec.get("answer") or "").strip()
        if not q or not a:
            continue
        _warn_malformed(q, "question")
        _warn_malformed(a, "answer")
        rows.append(Example(q, a, rec.get("category"), rec.get("intent")))
    if not rows:
        raise RuntimeError(f"No valid rows from: {path}")
    return rows


def load_rows_from_hf(dataset_id: str, use_auth_token: bool) -> list[Example]:
    ds = load_dataset(dataset_id, split="train", use_auth_token=use_auth_token)
    rows: list[Example] = []
    for rec in ds:
        q = (rec.get("instruction") or "").strip()
        a = (rec.get("response") or "").strip()
        if not q or not a:
            continue
        _warn_malformed(q, "question")
        _warn_malformed(a, "answer")
        rows.append(Example(q, a, rec.get("category"), rec.get("intent")))
    if not rows:
        raise RuntimeError(f"No valid rows from HF dataset: {dataset_id}")
    return rows


def _safe_split(rows, test_size, seed, by_intent=True):
    """Stratified split with fallback for rare classes."""
    strat = None
    if by_intent:
        intents = [r.intent or "UNK" for r in rows]
        counts = Counter(intents)
        if all(c >= 2 for c in counts.values()):
            strat = intents
    try:
        a, b = train_test_split(rows, test_size=test_size, stratify=strat, random_state=seed)
        return a, b
    except ValueError:
        a, b = train_test_split(rows, test_size=test_size, shuffle=True, random_state=seed)
        return a, b


def stratified_split(
    rows: list[Example],
    ratios: tuple[float, float, float],
    seed: int,
) -> tuple[list[Example], list[Example], list[Example]]:
    tr, va, te = ratios
    if abs(tr + va + te - 1.0) > 1e-6:
        raise ValueError(f"Ratios must sum to 1.0, got {ratios}")
    train_rows, tmp = _safe_split(rows, test_size=va + te, seed=seed)
    val_ratio = va / (va + te) if (va + te) > 0 else 0.5
    val_rows, test_rows = _safe_split(tmp, test_size=1 - val_ratio, seed=seed)
    return train_rows, val_rows, test_rows


def to_messages(ex: Example, system_prompt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": ex.question},
        {"role": "assistant", "content": ex.answer},
    ]


def safe_truncate(text: str, tokenizer, max_len: int | None) -> str:
    if tokenizer is None or not max_len:
        return text
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_len:
        return text
    return tokenizer.decode(
        ids[:max_len], skip_special_tokens=False, clean_up_tokenization_spaces=False
    )


def apply_template(
    rows: list[Example],
    tokenizer,
    system_prompt: str,
    schema: str,
    max_len: int | None,
) -> list[dict]:
    out = []
    for ex in rows:
        messages = to_messages(ex, system_prompt)
        if schema == "chat":
            out.append(
                {
                    "messages": messages,
                    "meta": {"category": ex.category, "intent": ex.intent},
                }
            )
        else:
            if tokenizer is not None:
                serialized = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )
                serialized = safe_truncate(serialized, tokenizer, max_len)
            else:
                serialized = f"{system_prompt}\n\nUSER:\n{ex.question}\n\nASSISTANT:\n{ex.answer}"
            out.append(
                {
                    "text": serialized,
                    "question": ex.question,
                    "answer": ex.answer,
                    "category": ex.category,
                    "intent": ex.intent,
                }
            )
    return out


def write_jsonl(path: str, records: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            json.dump(r, f, ensure_ascii=False)
            f.write("\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=str, default=None)
    p.add_argument("--outdir", type=str, default=str(settings.data_processed_dir))
    p.add_argument("--hf-dataset", type=str, default=settings.hf_dataset_id)
    p.add_argument("--use-auth-token", action="store_true")
    p.add_argument("--schema", choices=["chat", "text"], default="chat")
    p.add_argument("--tokenizer-id", type=str, default=None)
    p.add_argument("--max-len", type=int, default=None)
    p.add_argument(
        "--ratios",
        type=float,
        nargs=3,
        default=list(DEFAULT_RATIOS),
        metavar=("TRAIN", "VAL", "TEST"),
    )
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    random.seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)

    tok_id = args.tokenizer_id or settings.model_id
    tokenizer = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            tok_id,
            use_auth_token=args.use_auth_token or None,
        )
    except Exception as e:
        log.warning("Failed to load tokenizer '%s': %s -- continuing without it", tok_id, e)

    if args.input:
        rows = load_rows_from_local(args.input)
    else:
        rows = load_rows_from_hf(args.hf_dataset, use_auth_token=args.use_auth_token)

    ratios = (float(args.ratios[0]), float(args.ratios[1]), float(args.ratios[2]))
    train_rows, val_rows, test_rows = stratified_split(rows, ratios, args.seed)

    prompt = settings.system_prompt
    train = apply_template(train_rows, tokenizer, prompt, args.schema, args.max_len)
    val = apply_template(val_rows, tokenizer, prompt, args.schema, args.max_len)
    test = apply_template(test_rows, tokenizer, prompt, args.schema, args.max_len)

    write_jsonl(os.path.join(args.outdir, "train.jsonl"), train)
    write_jsonl(os.path.join(args.outdir, "valid.jsonl"), val)
    write_jsonl(os.path.join(args.outdir, "test.jsonl"), test)

    log.info(
        "Wrote %d/%d/%d to %s/{train,valid,test}.jsonl",
        len(train),
        len(val),
        len(test),
        args.outdir,
    )


if __name__ == "__main__":
    main()
