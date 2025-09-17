"""
Preprocess Bitext dataset (or a local JSONL) into Llama-style training JSONL.

Features:
- Load from HF dataset (gated) OR from a local --input JSONL (fields: instruction/response/category/intent).
- Non-blocking placeholder validation (informational).
- Output schema: 'chat' (default; messages[{role,content}] + meta) OR 'text' (serialized prompt).
- Robust split: best-effort stratification by intent with safe fallback for rare classes.
- Tokenizer default: meta-llama/Llama-3.2-3B-Instruct (override via --tokenizer-id).
- Optional soft length guard (--max-len).

Usage:
  python -m scripts.preprocess \
    --input data/raw/bitext.jsonl \
    --outdir data/processed \
    --ratios 0.8 0.1 0.1 \
    --schema chat \
    --seed 42
"""

from __future__ import annotations
import argparse
import json
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Iterable, Optional
from collections import Counter

from datasets import load_dataset
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

# local import (scripts/ must contain __init__.py)
from scripts.placeholders import validate_placeholders

HF_DATASET_ID_DEFAULT = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
DEFAULT_MODEL_ID_FOR_TEMPLATE = "meta-llama/Llama-3.2-3B-Instruct"
DEFAULT_OUT_DIR = "data/processed"
DEFAULT_RATIOS = (0.90, 0.05, 0.05)  # train / val / test

SYSTEM_PROMPT = (
    "Cutting Knowledge Date: December 2023\n"
    "Today Date: 11 Sep 2025\n\n"
    "You are a concise, helpful customer support agent. "
    "When information is missing, ask one brief follow-up question. "
    "Preserve placeholders like {{Order Number}} exactly."
)

@dataclass(frozen=True)
class Example:
    question: str
    answer: str
    category: Optional[str]
    intent: Optional[str]

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    # IO
    p.add_argument("--input", type=str, default=None,
                   help="Optional local JSONL with fields: instruction, response, category, intent. "
                        "If omitted, loads from --hf-dataset.")
    p.add_argument("--outdir", type=str, default=DEFAULT_OUT_DIR)
    p.add_argument("--hf-dataset", type=str, default=HF_DATASET_ID_DEFAULT)
    p.add_argument("--use-auth-token", action="store_true",
                   help="Pass auth token to HF downloads (for gated repos).")

    # Schema & tokenization
    p.add_argument("--schema", type=str, choices=["chat", "text"], default="chat",
                   help="Output schema. 'chat' -> messages[{role,content}] + meta. 'text' -> serialized prompt.")
    p.add_argument("--tokenizer-id", type=str, default=None,
                   help="Override tokenizer repo id. Default: meta-llama/Llama-3.2-3B-Instruct")
    p.add_argument("--max-len", type=int, default=None,
                   help="If set, soft guard on serialized token length.")

    # Split & reproducibility
    p.add_argument("--ratios", type=float, nargs=3, default=list(DEFAULT_RATIOS),
                   metavar=("TRAIN", "VAL", "TEST"),
                   help="Split ratios (sum≈1.0).")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()

def ensure_dirs(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def iter_local_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)

def load_rows_from_local(path: str) -> List[Example]:
    rows: List[Example] = []
    for rec in iter_local_jsonl(path):
        q = (rec.get("instruction") or rec.get("question") or "").strip()
        a = (rec.get("response") or rec.get("answer") or "").strip()
        if not q or not a:
            continue
        _ = validate_placeholders(q); _ = validate_placeholders(a)  # non-blocking
        rows.append(Example(q, a, rec.get("category"), rec.get("intent")))
    if not rows:
        raise RuntimeError(f"No valid rows from local: {path}")
    return rows

def load_rows_from_hf(dataset_id: str, use_auth_token: bool) -> List[Example]:
    ds = load_dataset(dataset_id, split="train", use_auth_token=use_auth_token)
    rows: List[Example] = []
    for rec in ds:
        q = (rec.get("instruction") or "").strip()
        a = (rec.get("response") or "").strip()
        if not q or not a:
            continue
        _ = validate_placeholders(q); _ = validate_placeholders(a)  # non-blocking
        rows.append(Example(q, a, rec.get("category"), rec.get("intent")))
    if not rows:
        raise RuntimeError(f"No valid rows from HF dataset: {dataset_id}")
    return rows

def _safe_split(rows, test_size, seed, by_intent=True):
    """Try stratified; if any class has <2 samples, fall back to non-stratified."""
    strat = None
    if by_intent:
        intents = [r.intent if r.intent else "UNK" for r in rows]
        counts = Counter(intents)
        if all(c >= 2 for c in counts.values()):
            strat = intents
    try:
        a, b = train_test_split(rows, test_size=test_size, stratify=strat, random_state=seed)
        return a, b, (strat is not None)
    except ValueError:
        a, b = train_test_split(rows, test_size=test_size, shuffle=True, random_state=seed)
        return a, b, False

def stratified_split(rows: List[Example],
                     ratios: Tuple[float, float, float],
                     seed: int) -> Tuple[List[Example], List[Example], List[Example]]:
    tr, va, te = ratios
    if abs(tr + va + te - 1.0) > 1e-6:
        raise ValueError(f"Invalid ratios sum: {ratios}")
    # train vs tmp
    train_rows, tmp_rows, _ = _safe_split(rows, test_size=va + te, seed=seed, by_intent=True)
    # val vs test
    val_ratio_in_tmp = va / (va + te) if (va + te) > 0 else 0.5
    val_rows, test_rows, _ = _safe_split(tmp_rows, test_size=1 - val_ratio_in_tmp, seed=seed, by_intent=True)
    return train_rows, val_rows, test_rows

def to_messages(ex: Example, system_prompt: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": ex.question},
        {"role": "assistant", "content": ex.answer},
    ]

def serialize_with_template(messages: List[Dict[str, str]],
                            tokenizer: AutoTokenizer) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)

def safe_truncate_serialized(text: str,
                             tokenizer: Optional[AutoTokenizer],
                             max_len: Optional[int]) -> str:
    if tokenizer is None or not max_len:
        return text
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_len:
        return text
    ids = ids[:max_len]
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

def apply_template(rows: List[Example],
                   tokenizer: Optional[AutoTokenizer],
                   system_prompt: str,
                   schema: str,
                   max_len: Optional[int]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for ex in rows:
        messages = to_messages(ex, system_prompt)
        if tokenizer is not None:
            serialized = serialize_with_template(messages, tokenizer)
            serialized = safe_truncate_serialized(serialized, tokenizer, max_len)
        else:
            serialized = f"{system_prompt}\n\nUSER:\n{ex.question}\n\nASSISTANT:\n{ex.answer}"

        if schema == "chat":
            out.append({"messages": messages, "meta": {"category": ex.category, "intent": ex.intent}})
        else:  # "text"
            out.append({
                "text": serialized,
                "question": ex.question,
                "answer": ex.answer,
                "category": ex.category,
                "intent": ex.intent,
            })
    return out

def write_jsonl(path: str, records: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            json.dump(r, f, ensure_ascii=False)
            f.write("\n")

def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    ensure_dirs(args.outdir)

    tok_id = args.tokenizer_id or DEFAULT_MODEL_ID_FOR_TEMPLATE
    tokenizer: Optional[AutoTokenizer] = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(tok_id, use_auth_token=args.use_auth_token or None)
    except Exception as e:
        print(f"[warn] Failed to load tokenizer '{tok_id}': {e}\n"
              f"[warn] Continuing without tokenizer. Serialization length checks disabled.")

    if args.input:
        rows = load_rows_from_local(args.input)
    else:
        rows = load_rows_from_hf(args.hf_dataset, use_auth_token=args.use_auth_token)

    ratios_tuple = (float(args.ratios[0]), float(args.ratios[1]), float(args.ratios[2]))
    train_rows, val_rows, test_rows = stratified_split(rows, ratios_tuple, args.seed)

    train = apply_template(train_rows, tokenizer, SYSTEM_PROMPT, args.schema, args.max_len)
    val = apply_template(val_rows, tokenizer, SYSTEM_PROMPT, args.schema, args.max_len)
    test = apply_template(test_rows, tokenizer, SYSTEM_PROMPT, args.schema, args.max_len)

    write_jsonl(os.path.join(args.outdir, "train.jsonl"), train)
    write_jsonl(os.path.join(args.outdir, "val.jsonl"), val)
    write_jsonl(os.path.join(args.outdir, "test.jsonl"), test)

    print(f"[ok] Wrote {len(train)}/{len(val)}/{len(test)} to {args.outdir}/{{train,val,test}}.jsonl")
    print(f"[info] schema={args.schema} tokenizer_id={tok_id} max_len={args.max_len} seed={args.seed}")

if __name__ == "__main__":
    main()
