"""Categorize prediction failures for manual review."""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter

from customer_support_llm.config import settings
from customer_support_llm.evaluation.placeholders import extract_placeholders

log = logging.getLogger(__name__)

# Heuristic thresholds for error classification.
MIN_LEN_RATIO = 0.3
MAX_LEN_RATIO = 3.0
MIN_WORD_OVERLAP_RATIO = 0.2


def iter_jsonl(path: str):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def classify_error(pred: str, gold: str) -> list[str]:
    """Return list of error categories for a single prediction."""
    errors = []
    pred_ph = extract_placeholders(pred)
    gold_ph = extract_placeholders(gold)

    hallucinated = pred_ph - gold_ph
    if hallucinated:
        errors.append("hallucinated_placeholder")

    missing = gold_ph - pred_ph
    if missing:
        errors.append("missing_placeholder")

    pred_lower = pred.strip().lower()
    gold_lower = gold.strip().lower()

    if len(pred_lower) < len(gold_lower) * MIN_LEN_RATIO:
        errors.append("too_short")
    elif len(pred_lower) > len(gold_lower) * MAX_LEN_RATIO:
        errors.append("too_long")

    gold_words = set(gold_lower.split())
    pred_words = set(pred_lower.split())
    overlap = gold_words & pred_words
    if gold_words and len(overlap) / len(gold_words) < MIN_WORD_OVERLAP_RATIO:
        errors.append("off_topic")

    if pred.startswith("[ERROR]"):
        errors.append("generation_error")

    return errors if errors else ["acceptable"]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    p = argparse.ArgumentParser(description="Error analysis on predictions")
    p.add_argument("--pred", default=str(settings.reports_json_dir / "predictions.jsonl"))
    ns = p.parse_args()

    error_counts: Counter = Counter()
    intent_errors: dict[str, Counter] = {}
    examples: dict[str, list[dict]] = {}
    total = 0

    for rec in iter_jsonl(ns.pred):
        gold = (rec.get("gold") or "").strip()
        pred = (rec.get("prediction") or "").strip()
        if not gold or not pred:
            continue

        total += 1
        intent = rec.get("intent") or "unknown"
        cats = classify_error(pred, gold)

        for cat in cats:
            error_counts[cat] += 1

            if intent not in intent_errors:
                intent_errors[intent] = Counter()
            intent_errors[intent][cat] += 1

            if cat not in examples:
                examples[cat] = []
            if len(examples[cat]) < 3:
                examples[cat].append(
                    {
                        "intent": intent,
                        "gold_snippet": gold[:100],
                        "pred_snippet": pred[:100],
                    }
                )

    print(f"\n=== Error Analysis ({total} samples) ===\n")
    print("Category counts:")
    for cat, count in error_counts.most_common():
        pct = 100 * count / total if total else 0
        print(f"  {cat}: {count} ({pct:.1f}%)")

    print("\nPer-intent breakdown:")
    for intent, counts in sorted(intent_errors.items()):
        print(f"  {intent}:")
        for cat, count in counts.most_common():
            print(f"    {cat}: {count}")

    print("\nExamples per category:")
    for cat, exs in examples.items():
        print(f"\n  [{cat}]")
        for ex in exs:
            print(f"    intent={ex['intent']}")
            print(f"    gold: {ex['gold_snippet']}")
            print(f"    pred: {ex['pred_snippet']}")
            print()


if __name__ == "__main__":
    main()
