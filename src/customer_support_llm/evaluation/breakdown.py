"""Placeholder precision/recall/F1 breakdown per intent."""

from __future__ import annotations

import argparse
import collections
import json
import logging
from io import StringIO

from customer_support_llm.config import settings
from customer_support_llm.evaluation.placeholders import extract_placeholders

log = logging.getLogger(__name__)


def iter_jsonl(path: str):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def prf(p_set: set[str], g_set: set[str]) -> tuple[float, float, float, int, int, int]:
    if not p_set and not g_set:
        # No placeholders expected, none predicted. Treat as a perfect row.
        return 1.0, 1.0, 1.0, 0, 0, 0
    tp = len(p_set & g_set)
    fp = len(p_set - g_set)
    fn = len(g_set - p_set)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1, tp, fp, fn


def run_breakdown(pred_path: str) -> str:
    """Run breakdown and return formatted output as string."""
    per: dict = collections.defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "n": 0})
    miss: collections.Counter = collections.Counter()
    extra: collections.Counter = collections.Counter()
    total = {"tp": 0, "fp": 0, "fn": 0, "n": 0}

    for rec in iter_jsonl(pred_path):
        gold = (rec.get("gold") or "").strip()
        pred = (rec.get("prediction") or "").strip()
        if not gold or not pred:
            continue
        g = set(extract_placeholders(gold))
        p = set(extract_placeholders(pred))
        _, _, _, tp, fp, fn = prf(p, g)

        key = (rec.get("intent"), rec.get("category"))
        per[key]["tp"] += tp
        per[key]["fp"] += fp
        per[key]["fn"] += fn
        per[key]["n"] += 1
        total["tp"] += tp
        total["fp"] += fp
        total["fn"] += fn
        total["n"] += 1
        miss.update(g - p)
        extra.update(p - g)

    def _aggregate(tp: int, fp: int, fn: int, n: int) -> tuple[float, float, float]:
        if n > 0 and tp == 0 and fp == 0 and fn == 0:
            # Every row had empty gold and empty pred. That's perfect, not zero.
            return 1.0, 1.0, 1.0
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        return prec, rec, f1

    buf = StringIO()
    buf.write("\n# Placeholder Precision/Recall by (intent, category)\n")
    for k, c in per.items():
        prec, rec, f1 = _aggregate(c["tp"], c["fp"], c["fn"], c["n"])
        buf.write(f"{k}: P={prec:.3f} R={rec:.3f} F1={f1:.3f} (n={c['n']})\n")

    prec, rec, f1 = _aggregate(total["tp"], total["fp"], total["fn"], total["n"])
    buf.write(f"\nOVERALL: P={prec:.3f} R={rec:.3f} F1={f1:.3f} (n={total['n']})\n")

    buf.write("\nTOP MISSING placeholders:\n")
    for k, v in miss.most_common(10):
        buf.write(f"  {k}: {v}\n")
    buf.write("\nTOP EXTRA placeholders:\n")
    for k, v in extra.most_common(10):
        buf.write(f"  {k}: {v}\n")

    return buf.getvalue()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--pred", default=str(settings.reports_json_dir / "predictions.jsonl"))
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ns = parse_args()
    print(run_breakdown(ns.pred))


if __name__ == "__main__":
    main()
