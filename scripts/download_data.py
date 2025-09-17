"""
Idempotent downloader for the Bitext Customer Support dataset.

- Verifies the dataset can be loaded from Hugging Face.
- Writes a lightweight raw snapshot to data/raw/bitext.jsonl for provenance.
- Prints a compact summary (rows, example categories/intents).

Usage:
  python scripts/download_data.py
  python scripts/download_data.py --out data/raw/bitext.jsonl --limit 0   # write full split (may be large)
  python scripts/download_data.py --limit 500                              # write first 500 rows
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, Iterable, List, Tuple

from datasets import load_dataset

DATASET_ID = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
DEFAULT_OUT = "data/raw/bitext.jsonl"


def ensure_dirs(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)


def project_row(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only the fields we use downstream; avoid bloating the raw snapshot."""
    return {
        "instruction": (rec.get("instruction") or "").strip(),
        "response": (rec.get("response") or "").strip(),
        "category": rec.get("category"),
        "intent": rec.get("intent"),
    }


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            json.dump(r, f, ensure_ascii=False)
            f.write("\n")
            n += 1
    return n


def summarize(rows: List[Dict[str, Any]], max_items: int = 10) -> Tuple[List[str], List[str]]:
    cats = []
    intents = []
    for r in rows[: max_items * 3]:  # sample a bit more than we print
        if r.get("category"):
            cats.append(r["category"])
        if r.get("intent"):
            intents.append(r["intent"])
        if len(cats) >= max_items and len(intents) >= max_items:
            break
    # deduplicate while preserving order
    def uniq(seq: List[str]) -> List[str]:
        seen = set()
        out: List[str] = []
        for x in seq:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    return uniq(cats)[:max_items], uniq(intents)[:max_items]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Download Bitext dataset snapshot")
    ap.add_argument("--out", default=DEFAULT_OUT, help="Output JSONL path under data/raw/")
    ap.add_argument(
        "--limit",
        type=int,
        default=2000,
        help="Number of rows to write (0 = full split). Default=2000 for a light snapshot.",
    )
    return ap.parse_args()


def main() -> None:
    ns = parse_args()
    ensure_dirs(ns.out)

    ds = load_dataset(DATASET_ID, split="train")
    if len(ds) == 0:
        raise RuntimeError(f"Empty dataset returned from {DATASET_ID}")

    # Materialize rows (projected) with optional limit
    rows = [project_row(r) for r in ds]
    if ns.limit and ns.limit > 0:
        rows = rows[: ns.limit]

    n = write_jsonl(ns.out, rows)
    cats, intents = summarize(rows)

    size_mb = os.path.getsize(ns.out) / (1024 * 1024)
    print(f"[ok] wrote {n} rows → {ns.out}  ({size_mb:.2f} MB)")
    print(f"[info] sample categories: {cats or '—'}")
    print(f"[info] sample intents   : {intents or '—'}")
    print("[hint] full preprocessing: python scripts/preprocess.py")


if __name__ == "__main__":
    main()
