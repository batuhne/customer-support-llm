"""
Placeholder precision/recall breakdown per intent/category.

Usage:
  python -m scripts.eval_ph_breakdown \
    --pred reports/json/predictions.jsonl
"""

from __future__ import annotations
import argparse, json, collections
from typing import Dict, Tuple, List, Set

from scripts.placeholders import extract_placeholders

def iter_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def prf(p_set: Set[str], g_set: Set[str]) -> Tuple[float,float,float,int,int,int]:
    tp = len(p_set & g_set)
    fp = len(p_set - g_set)
    fn = len(g_set - p_set)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec  = tp / (tp + fn) if (tp + fn) else 0.0
    f1   = 2*prec*rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1, tp, fp, fn

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="reports/json/predictions.jsonl")
    args = ap.parse_args()

    per = collections.defaultdict(lambda: {"tp":0,"fp":0,"fn":0,"n":0})
    miss = collections.Counter()
    extra = collections.Counter()

    total = {"tp":0,"fp":0,"fn":0,"n":0}

    for rec in iter_jsonl(args.pred):
        gold = (rec.get("gold") or "").strip()
        pred = (rec.get("prediction") or "").strip()
        if not gold or not pred:
            continue
        g = set(extract_placeholders(gold))
        p = set(extract_placeholders(pred))
        prec, rec_, f1, tp, fp, fn = prf(p, g)

        key = (rec.get("intent"), rec.get("category"))
        per[key]["tp"] += tp; per[key]["fp"] += fp; per[key]["fn"] += fn; per[key]["n"] += 1

        total["tp"] += tp; total["fp"] += fp; total["fn"] += fn; total["n"] += 1

        miss.update(g - p)
        extra.update(p - g)

    # Print per intent/category
    print("\n# Placeholder Precision/Recall by (intent, category)")
    for k, c in per.items():
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        prec = tp/(tp+fp) if (tp+fp) else 0.0
        rec  = tp/(tp+fn) if (tp+fn) else 0.0
        f1   = 2*prec*rec/(prec+rec) if (prec+rec) else 0.0
        print(f"{k}: P={prec:.3f} R={rec:.3f} F1={f1:.3f} (n={c['n']})")

    # Overall
    tp, fp, fn = total["tp"], total["fp"], total["fn"]
    prec = tp/(tp+fp) if (tp+fp) else 0.0
    rec  = tp/(tp+fn) if (tp+fn) else 0.0
    f1   = 2*prec*rec/(prec+rec) if (prec+rec) else 0.0
    print(f"\nOVERALL: P={prec:.3f} R={rec:.3f} F1={f1:.3f} (n={total['n']})")

    # Top missing/extra
    print("\nTOP MISSING placeholders:")
    for k,v in miss.most_common(10):
        print(f"  {k}: {v}")
    print("\nTOP EXTRA placeholders:")
    for k,v in extra.most_common(10):
        print(f"  {k}: {v}")

if __name__ == "__main__":
    main()
