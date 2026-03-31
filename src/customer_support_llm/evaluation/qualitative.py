"""Sample and print prediction triplets for manual inspection."""

from __future__ import annotations

import argparse
import json
import random

from customer_support_llm.config import settings
from customer_support_llm.evaluation.placeholders import (
    extract_placeholders,
    same_placeholders,
)


def iter_jsonl(path: str):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def print_sample(idx: int, rec: dict) -> None:
    question = (rec.get("question") or "").strip()
    gold = (rec.get("gold") or "").strip()
    pred = (rec.get("prediction") or "").strip()

    meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
    category = rec.get("category") or meta.get("category")
    intent = rec.get("intent") or meta.get("intent")

    ok = same_placeholders(pred, gold)
    gold_ph = sorted(extract_placeholders(gold))
    pred_ph = sorted(extract_placeholders(pred))

    print(f"\n--- #{idx} --- PH_OK={ok}  goldPH={gold_ph}  predPH={pred_ph}")
    print(f"intent={intent}  category={category}")
    print("Q:", question)
    print("G:", gold)
    print("P:", pred)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Qualitative eval")
    p.add_argument("--pred", default=str(settings.reports_json_dir / "predictions.jsonl"))
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    ns = parse_args()
    rows = list(iter_jsonl(ns.pred))
    if not rows:
        raise ValueError(f"Empty predictions file: {ns.pred}")
    random.seed(ns.seed)
    for i, rec in enumerate(random.sample(rows, min(ns.k, len(rows))), 1):
        print_sample(i, rec)


if __name__ == "__main__":
    main()
