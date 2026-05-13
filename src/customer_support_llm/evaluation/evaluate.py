"""Evaluate predictions against gold references.

Metrics: Exact Match, ROUGE-L, SacreBLEU, BERTScore, Placeholder preservation.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import date
from functools import cache

import evaluate as hf_evaluate

from customer_support_llm.config import settings
from customer_support_llm.evaluation.placeholders import same_placeholders

log = logging.getLogger(__name__)


@cache
def _load_metric(name: str):
    return hf_evaluate.load(name)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate predictions")
    p.add_argument("--pred", default=str(settings.reports_json_dir / "predictions.jsonl"))
    p.add_argument("--out-json", default=None)
    p.add_argument(
        "--tag",
        default=None,
        help="Label for the output metrics filename. Defaults to 'preds'.",
    )
    return p.parse_args()


def load_predictions(path: str) -> tuple[list[str], list[str]]:
    preds, refs = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            p = (rec.get("prediction") or "").strip()
            g = (rec.get("gold") or "").strip()
            if p and g:
                preds.append(p)
                refs.append(g)
    if not preds:
        raise ValueError(f"No usable rows in {path}")
    return preds, refs


def load_predictions_with_meta(path: str) -> list[dict]:
    """Load full records for per-intent breakdown."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            p = (rec.get("prediction") or "").strip()
            g = (rec.get("gold") or "").strip()
            if p and g:
                rows.append(rec)
    return rows


def compute_metrics(preds: list[str], refs: list[str]) -> dict:
    rouge = _load_metric("rouge")
    sacrebleu = _load_metric("sacrebleu")

    rouge_out = rouge.compute(predictions=preds, references=refs)
    sb_out = sacrebleu.compute(predictions=preds, references=[[r] for r in refs])

    # normalized exact match (lowercased, stripped)
    em = sum(int(p.strip().lower() == r.strip().lower()) for p, r in zip(preds, refs)) / len(refs)

    metrics: dict = {
        "exact_match_normalized": em,
        "rougeL": rouge_out.get("rougeL", 0.0),
        "sacrebleu": sb_out.get("score", 0.0),
    }

    # BERTScore (may be slow on first run - downloads model)
    try:
        bertscore = _load_metric("bertscore")
        bs_out = bertscore.compute(predictions=preds, references=refs, lang="en")
        metrics["bertscore_f1"] = sum(bs_out["f1"]) / len(bs_out["f1"])
    except Exception as e:
        log.warning("BERTScore unavailable: %s", e)

    return metrics


def placeholder_score(preds: list[str], refs: list[str]) -> float:
    total = len(refs)
    ok = sum(int(same_placeholders(p, r)) for p, r in zip(preds, refs))
    return ok / total if total > 0 else 0.0


def per_intent_metrics(path: str) -> dict[str, dict]:
    """Compute ROUGE-L and placeholder score per intent."""
    from collections import defaultdict

    rouge = _load_metric("rouge")

    buckets: dict[str, dict[str, list]] = defaultdict(lambda: {"preds": [], "refs": []})
    for rec in load_predictions_with_meta(path):
        intent = rec.get("intent", "unknown") or "unknown"
        buckets[intent]["preds"].append(rec["prediction"].strip())
        buckets[intent]["refs"].append(rec["gold"].strip())

    result = {}
    for intent, data in sorted(buckets.items()):
        preds, refs = data["preds"], data["refs"]
        r_out = rouge.compute(predictions=preds, references=refs)
        result[intent] = {
            "n": len(preds),
            "rougeL": r_out.get("rougeL", 0.0),
            "placeholder_score": placeholder_score(preds, refs),
        }
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ns = parse_args()
    os.makedirs(str(settings.reports_json_dir), exist_ok=True)

    preds, refs = load_predictions(ns.pred)
    metrics = compute_metrics(preds, refs)
    metrics["placeholder_score"] = placeholder_score(preds, refs)
    metrics["n_samples"] = len(refs)

    intent_breakdown = per_intent_metrics(ns.pred)
    metrics["per_intent"] = intent_breakdown

    tag = ns.tag or "preds"
    out_path = ns.out_json or str(settings.reports_json_dir / f"metrics_{tag}_{date.today()}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    log.info("Metrics saved -> %s", out_path)
    for k, v in metrics.items():
        if isinstance(v, float):
            log.info("  %s: %.4f", k, v)
        elif k != "per_intent":
            log.info("  %s: %s", k, v)

    if intent_breakdown:
        log.info("Per-intent breakdown:")
        for intent, m in intent_breakdown.items():
            log.info(
                "  %s: n=%d rougeL=%.4f ph=%.4f",
                intent,
                m["n"],
                m["rougeL"],
                m["placeholder_score"],
            )


if __name__ == "__main__":
    main()
