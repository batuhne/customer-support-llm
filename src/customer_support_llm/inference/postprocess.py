"""Constrain model output placeholders based on intent."""

from __future__ import annotations

import re

PH_RE = re.compile(r"\{\{[^{}]+\}\}")

# per-intent expected placeholder sets (extend as needed)
INTENT_PLACEHOLDERS: dict[str, set[str]] = {
    "cancel_order": {
        "{{Online Company Portal Info}}",
        "{{Online Order Interaction}}",
        "{{Order Number}}",
        "{{Customer Support Phone Number}}",
        "{{Customer Support Hours}}",
        "{{Website URL}}",
    },
    "change_order": {"{{Order Number}}"},
    "change_shipping_address": {"{{Order Number}}"},
    "track_order": {"{{Order Number}}"},
    "track_refund": {"{{Order Number}}"},
    "get_refund": {"{{Order Number}}"},
    "check_cancellation_fee": {"{{Order Number}}"},
    "get_invoice": {"{{Order Number}}"},
    "check_invoice": {"{{Order Number}}"},
    "place_order": {"{{Website URL}}"},
    "create_account": {"{{Website URL}}"},
    "delete_account": {"{{Website URL}}"},
    "edit_account": {"{{Website URL}}"},
    "recover_password": {"{{Website URL}}"},
    "registration_problems": {"{{Website URL}}"},
    "switch_account": {"{{Website URL}}"},
    "contact_customer_service": {
        "{{Customer Support Phone Number}}",
        "{{Customer Support Hours}}",
    },
    "contact_human_agent": {
        "{{Customer Support Phone Number}}",
        "{{Customer Support Hours}}",
    },
    "payment_issue": {
        "{{Customer Support Phone Number}}",
        "{{Customer Support Hours}}",
    },
}

# backwards compat
CANON_CANCEL = INTENT_PLACEHOLDERS["cancel_order"]
CANON_CHANGE = INTENT_PLACEHOLDERS["change_order"]


def extract_placeholders(text: str) -> set[str]:
    return set(PH_RE.findall(text or ""))


def _dedupe_spaces(text: str) -> str:
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def strip_unexpected_placeholders(text: str, allowed: set[str]) -> str:
    """Remove placeholders not in the allowed set."""

    def _repl_line(line: str) -> str:
        phs = extract_placeholders(line)
        if phs and phs.isdisjoint(allowed):
            return ""

        def _repl_ph(m: re.Match) -> str:
            return m.group(0) if m.group(0) in allowed else ""

        return PH_RE.sub(_repl_ph, line)

    lines = [_repl_line(ln) for ln in (text or "").splitlines()]
    return _dedupe_spaces("\n".join(ln for ln in lines if ln.strip()))


def _append_missing_footer(text: str, missing: set[str]) -> str:
    if not missing:
        return text
    parts = []
    if "{{Online Company Portal Info}}" in missing or "{{Online Order Interaction}}" in missing:
        parts.append("your {{Online Company Portal Info}} → {{Online Order Interaction}}")
    if "{{Customer Support Hours}}" in missing or "{{Customer Support Phone Number}}" in missing:
        parts.append("{{Customer Support Hours}} at {{Customer Support Phone Number}}")
    if "{{Website URL}}" in missing:
        parts.append("{{Website URL}}")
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


def constrain_by_intent(pred: str, user: str, intent: str | None) -> str:
    if not pred:
        return pred

    norm = (intent or "").strip().lower()
    expected = INTENT_PLACEHOLDERS.get(norm)

    if expected is None:
        return pred

    txt = strip_unexpected_placeholders(pred, expected)

    if norm == "cancel_order":
        missing = expected - extract_placeholders(txt)
        return _append_missing_footer(txt, missing)

    return txt
