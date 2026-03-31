"""Placeholder extraction and validation for {{...}} tokens."""

from __future__ import annotations

import re

PLACEHOLDER_RE = re.compile(r"\{\{[A-Za-z0-9 _\-]+\}\}")

# Single-brace typos like {Order Number} that should be {{Order Number}}
_MALFORMED_RE = re.compile(r"(?<!\{)\{([A-Za-z0-9 _\-]+)\}(?!\})")


def extract_placeholders(text: str) -> set[str]:
    return set(PLACEHOLDER_RE.findall(text or ""))


def validate_placeholders(text: str) -> list[str]:
    """Return list of malformed placeholders (single-brace). Empty = all good."""
    if not text:
        return []
    return _MALFORMED_RE.findall(text)


def same_placeholders(pred: str, gold: str) -> bool:
    return extract_placeholders(pred) == extract_placeholders(gold)


def assert_placeholders_intact(pred: str, gold: str) -> None:
    if not same_placeholders(pred, gold):
        raise ValueError(
            f"Placeholder mismatch: "
            f"pred={extract_placeholders(pred)} gold={extract_placeholders(gold)}"
        )
