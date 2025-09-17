"""
Qualitative evaluation helper.

Reads prediction rows and prints sampled triplets:
{question, gold, prediction, category, intent}, plus placeholder integrity.

Usage:
  python scripts/eval_qual.py \
    --pred reports/json/predictions.jsonl \
    --k 20
"""

from __future__ import annotations

import argparse
import json
import random
from typing import Any, Dict, Iterable, List

# local
from scripts.placeholders import (
    same_placeholders,
    extract_placeholders,
)


def iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    """Yield JSON objects from a JSONL file."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def sample_rows(path: str, k: int, seed: int = 42) -> List[Dict[str, Any]]:
    """Return up to k sampled rows from the predictions file."""
    rows = list(iter_jsonl(path))
    if not rows:
        raise ValueError(f"No rows found in predictions file: {path}")
    random.seed(seed)
    return random.sample(rows, min(k, len(rows)))


def format_header(idx: int, ok: bool, gold_ph: set[str], pred_ph: set[str]) -> str:
    """Build a compact, informative header for each sample."""
    return (
        f"\n--- Sample #{idx} --- "
        f"PH_OK={ok}  "
        f"goldPH={sorted(gold_ph)}  "
        f"predPH={sorted(pred_ph)}"
    )


def print_sample(idx: int, rec: Dict[str, Any]) -> None:
    """Pretty-print one qualitative sample with placeholder checks."""
    question = (rec.get("question") or "").strip()
    gold = (rec.get("gold") or "").strip()

    pred = (rec.get("prediction") or "").strip()

    # labels: meta fallback
    meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
    category = rec.get("category") or meta.get("category")
    intent = rec.get("intent") or meta.get("intent")

    ok = same_placeholders(pred, gold)
    header = format_header(
        idx=idx,
        ok=ok,
        gold_ph=extract_placeholders(gold),
        pred_ph=extract_placeholders(pred),
    )
    print(header)
    print(f"intent={intent}  category={category}")
    print("Q:", question)
    print("G:", gold)
    print("P:", pred)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Qualitative evaluation (human inspection)")
    p.add_argument("--pred", default="reports/json/predictions.jsonl", help="Predictions JSONL path")
    p.add_argument("--k", type=int, default=20, help="Number of samples to print")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    return p.parse_args()


def main() -> None:
    ns = parse_args()
    rows = list(iter_jsonl(ns.pred))
    if not rows:
        raise ValueError(f"Empty or missing predictions file: {ns.pred}")

    random.seed(ns.seed)
    samples = random.sample(rows, min(ns.k, len(rows)))

    for i, rec in enumerate(samples, 1):
        print_sample(i, rec)


if __name__ == "__main__":
    main()
