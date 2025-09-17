"""
Post-process helpers to constrain placeholders by intent/category.

Heuristic policy:
- cancel_order: enforce the canonical 6 placeholders
- change_order: keep ONLY {{Order Number}} (strip other placeholders)

Exports:
- constrain_by_intent(pred: str, user: str, intent: Optional[str]) -> str
"""

from __future__ import annotations
import re
from typing import Optional, Set, Iterable

# simple placeholder regex: {{ ... }}
PH_RE = re.compile(r"\{\{[^{}]+\}\}")

CANON_CANCEL: Set[str] = {
    "{{Online Company Portal Info}}",
    "{{Online Order Interaction}}",
    "{{Order Number}}",
    "{{Customer Support Phone Number}}",
    "{{Customer Support Hours}}",
    "{{Website URL}}",
}

CANON_CHANGE: Set[str] = {
    "{{Order Number}}",
}

def extract_placeholders(text: str) -> Set[str]:
    return set(PH_RE.findall(text or ""))

def dedupe_spaces(text: str) -> str:
    # minimal cleanup for double spaces from deletions
    return re.sub(r"[ \t]{2,}", " ", text).strip()

def strip_unexpected_placeholders(text: str, allowed: Set[str]) -> str:
    """Remove lines/segments that only carry disallowed placeholders."""
    def repl_line(line: str) -> str:
        phs = extract_placeholders(line)
        # If line contains placeholders and all of them are disallowed, drop the line
        if phs and phs.issubset(phs - allowed):
            return ""
        # otherwise, selectively remove the disallowed placeholders tokens
        def repl_ph(m: re.Match) -> str:
            ph = m.group(0)
            return ph if ph in allowed else ""
        return PH_RE.sub(repl_ph, line)

    # operate per line to avoid breaking formatting
    new_lines = [repl_line(ln) for ln in (text or "").splitlines()]
    txt = "\n".join(l for l in new_lines if l.strip() != "")
    return dedupe_spaces(txt)

def append_missing_footer(text: str, missing: Iterable[str]) -> str:
    missing = list(missing)
    if not missing:
        return text
    # light, consistent footer sentence covering missing placeholders
    parts = []
    if "{{Online Company Portal Info}}" in missing or "{{Online Order Interaction}}" in missing:
        parts.append("your {{Online Company Portal Info}} → {{Online Order Interaction}}")
    if "{{Customer Support Hours}}" in missing or "{{Customer Support Phone Number}}" in missing:
        parts.append("{{Customer Support Hours}} at {{Customer Support Phone Number}}")
    if "{{Website URL}}" in missing:
        parts.append("{{Website URL}}")
    # ensure order number is present if required
    if "{{Order Number}}" in missing:
        parts.insert(0, "order {{Order Number}}")

    if not parts:
        return text

    footer = (
        "\nIf you need help, you can use "
        + ", ".join(parts[:-1])
        + ("" if len(parts) == 1 else ", or ")
        + parts[-1]
        + "."
    )
    return (text or "").rstrip() + footer

def constrain_by_intent(pred: str, user: str, intent: Optional[str]) -> str:
    """
    For cancel_order: enforce CANON_CANCEL (add missing, strip extras).
    For change_order: only allow CANON_CHANGE (strip extras).
    Otherwise: return pred unchanged.
    """
    if not pred:
        return pred

    pred_ph = extract_placeholders(pred)
    intent_norm = (intent or "").strip().lower()

    if intent_norm == "cancel_order":
        expected = set(CANON_CANCEL)
        extra = pred_ph - expected
        missing = expected - pred_ph
        txt = strip_unexpected_placeholders(pred, expected)
        return append_missing_footer(txt, missing)

    if intent_norm == "change_order":
        expected = set(CANON_CHANGE)
        return strip_unexpected_placeholders(pred, expected)

    # default: no change
    return pred
