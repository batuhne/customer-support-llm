"""
Evaluate predictions against gold references.

Metrics:
- Exact Match (EM)
- ROUGE-L
- BLEU (sacrebleu)
- Placeholder preservation (custom)

Input:
- A predictions JSONL produced by scripts/infer.py
  Each line has: question, gold, prediction, (optional) category/intent

Outputs:
- JSON with raw metrics under reports/json/
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import date
from typing import Any, Dict, List, Tuple

import evaluate

from scripts.placeholders import same_placeholders

REPORT_DIR = "reports/json"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate predictions file")
    p.add_argument("--pred", default="reports/json/predictions.jsonl", help="Predictions JSONL path")
    p.add_argument("--out-json", default=None, help="Path to save raw metrics JSON")
    return p.parse_args()


def iter_jsonl(path: str) -> Tuple[List[str], List[str]]:
    """Return (preds, refs) from predictions.jsonl"""
    preds, refs = [], []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            pred = (rec.get("prediction") or "").strip()
            gold = (rec.get("gold") or "").strip()
            # skip rows without either side
            if not gold or not pred:
                continue
            preds.append(pred)
            refs.append(gold)
    if not preds:
        raise ValueError(f"No comparable rows (prediction & gold) found in: {path}")
    return preds, refs


def compute_metrics(preds: List[str], refs: List[str]) -> Dict[str, Any]:
    # load metrics
    rouge = evaluate.load("rouge")
    sacrebleu = evaluate.load("sacrebleu")

    # sacrebleu expects list of list refs
    sb_out = sacrebleu.compute(predictions=preds, references=[[r] for r in refs])
    rouge_out = rouge.compute(predictions=preds, references=refs)

    # exact match
    em = sum(int(p.strip() == r.strip()) for p, r in zip(preds, refs)) / len(refs)

    return {
        "exact_match": em,
        "rougeL": rouge_out.get("rougeL", 0.0),
        "sacrebleu": sb_out.get("score", 0.0),
    }


def placeholder_score(preds: List[str], refs: List[str]) -> float:
    total = len(refs)
    ok = sum(int(same_placeholders(p, r)) for p, r in zip(preds, refs))
    return ok / total if total > 0 else 0.0


def main() -> None:
    ns = parse_args()
    os.makedirs(REPORT_DIR, exist_ok=True)

    preds, refs = iter_jsonl(ns.pred)

    metrics = compute_metrics(preds, refs)
    metrics["placeholder_score"] = placeholder_score(preds, refs)
    metrics["n_samples"] = len(refs)

    tag = "preds"
    # try to infer split name from file path
    base = os.path.basename(ns.pred)
    if "val" in base:
        tag = "val"
    elif "test" in base:
        tag = "test"

    out_json = ns.out_json or os.path.join(REPORT_DIR, f"metrics_{tag}_{date.today()}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"[ok] metrics saved → {out_json}")
    for k, v in metrics.items():
        print(f"{k:20s}: {v:.4f}" if isinstance(v, (int, float)) else f"{k:20s}: {v}")


if __name__ == "__main__":
    main()
