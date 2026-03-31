"""Generate Markdown evaluation report from metrics JSON + placeholder breakdown."""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import date
from io import StringIO

from customer_support_llm.config import settings
from customer_support_llm.evaluation.breakdown import run_breakdown

log = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--pred", default=str(settings.reports_json_dir / "predictions.jsonl"))
    p.add_argument("--metrics", required=True)
    p.add_argument("--out", default=None)
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ns = parse_args()

    with open(ns.metrics, encoding="utf-8") as f:
        metrics = json.load(f)

    breakdown = run_breakdown(ns.pred)

    buf = StringIO()
    buf.write(f"# Evaluation Report - {date.today()}\n\n")
    buf.write("## Summary Metrics\n\n")
    buf.write("| Metric | Value |\n|---|---|\n")

    em = metrics.get("exact_match_normalized", metrics.get("exact_match", 0))
    buf.write(f"| Exact Match (norm) | {em:.4f} |\n")
    buf.write(f"| ROUGE-L | {metrics.get('rougeL', 0):.4f} |\n")

    sb = metrics.get("sacrebleu", metrics.get("bleu", 0))
    buf.write(f"| SacreBLEU | {sb:.4f} |\n")

    if "bertscore_f1" in metrics:
        buf.write(f"| BERTScore F1 | {metrics['bertscore_f1']:.4f} |\n")

    buf.write(f"| Placeholder Score | {metrics.get('placeholder_score', 0):.4f} |\n")
    buf.write(f"| #Samples | {metrics.get('n_samples', 0)} |\n\n")

    buf.write("## Placeholder Breakdown\n\n```\n")
    buf.write(breakdown.strip())
    buf.write("\n```\n")

    out_path = ns.out or str(settings.reports_dir / f"eval_{date.today()}.md")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(buf.getvalue())

    log.info("Report saved -> %s", out_path)


if __name__ == "__main__":
    main()
