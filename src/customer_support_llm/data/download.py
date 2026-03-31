"""Download and save Bitext customer support dataset from HuggingFace."""

from __future__ import annotations

import argparse
import json
import logging
import os

from datasets import load_dataset

from customer_support_llm.config import settings

log = logging.getLogger(__name__)


def project_row(rec: dict) -> dict:
    """Keep only the fields we use downstream."""
    return {
        "instruction": (rec.get("instruction") or "").strip(),
        "response": (rec.get("response") or "").strip(),
        "category": rec.get("category"),
        "intent": rec.get("intent"),
    }


def write_jsonl(path: str, rows) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            json.dump(r, f, ensure_ascii=False)
            f.write("\n")
            n += 1
    return n


def summarize(rows: list[dict], max_items: int = 10) -> tuple[list[str], list[str]]:
    cats, intents = [], []
    seen_cats: set[str] = set()
    seen_intents: set[str] = set()
    for r in rows[: max_items * 3]:
        c = r.get("category")
        if c and c not in seen_cats:
            seen_cats.add(c)
            cats.append(c)
        i = r.get("intent")
        if i and i not in seen_intents:
            seen_intents.add(i)
            intents.append(i)
        if len(cats) >= max_items and len(intents) >= max_items:
            break
    return cats[:max_items], intents[:max_items]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download Bitext dataset snapshot")
    p.add_argument("--out", default=str(settings.data_raw_dir / "bitext.jsonl"))
    p.add_argument("--limit", type=int, default=0, help="Max rows to write (0 = all)")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ns = parse_args()
    os.makedirs(os.path.dirname(ns.out), exist_ok=True)

    ds = load_dataset(settings.hf_dataset_id, split="train")
    if len(ds) == 0:
        raise RuntimeError(f"Empty dataset from {settings.hf_dataset_id}")

    rows = [project_row(r) for r in ds]
    if ns.limit > 0:
        rows = rows[: ns.limit]

    n = write_jsonl(ns.out, rows)
    cats, intents = summarize(rows)
    size_mb = os.path.getsize(ns.out) / (1024 * 1024)

    log.info("Wrote %d rows -> %s (%.2f MB)", n, ns.out, size_mb)
    log.info("Sample categories: %s", cats or "none")
    log.info("Sample intents: %s", intents or "none")


if __name__ == "__main__":
    main()
