"""
Generate a compact Markdown evaluation report.

Usage:
  python -m scripts.eval_report \
    --pred reports/json/predictions.jsonl \
    --metrics reports/json/metrics_preds_YYYY-MM-DD.json \
    --out reports/eval_YYYY-MM-DD.md
"""

from __future__ import annotations
import argparse, json, os
from datetime import date
from io import StringIO
import subprocess

def read_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def run(cmd: list[str]) -> str:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.stdout

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="reports/json/predictions.jsonl")
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    metrics = read_json(args.metrics)
    breakdown = run(["python","-m","scripts.eval_ph_breakdown","--pred",args.pred])

    buf = StringIO()
    buf.write(f"# Evaluation Report – {date.today()}\n\n")
    buf.write("## Summary Metrics\n\n")
    buf.write("| Metric | Value |\n|---|---|\n")
    buf.write(f"| Exact Match | {metrics.get('exact_match',0):.4f} |\n")
    buf.write(f"| ROUGE-L | {metrics.get('rougeL',0):.4f} |\n")
    sb = metrics.get("sacrebleu", metrics.get("bleu", 0))
    buf.write(f"| SacreBLEU | {sb:.4f} |\n")
    buf.write(f"| Placeholder Score | {metrics.get('placeholder_score',0):.4f} |\n")
    buf.write(f"| #Samples | {metrics.get('n_samples',0)} |\n\n")

    buf.write("## Placeholder Breakdown\n\n")
    buf.write("```\n")
    buf.write(breakdown.strip())
    buf.write("\n```\n")

    out_path = args.out or f"reports/eval_{date.today()}.md"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(buf.getvalue())

    print(f"[ok] wrote report → {out_path}")

if __name__ == "__main__":
    main()
