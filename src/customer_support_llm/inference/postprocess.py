"""Constrain model output placeholders based on intent.

INTENT_PLACEHOLDERS (>=15% frequency in gold) is the allowed set per intent;
anything not in it is stripped. INTENT_CORE_PLACEHOLDERS (>=35% frequency) is
the injection set; if missing from output, it's appended via a footer.

Both dicts are derived from data/raw/bitext.jsonl (26,872 rows, 27 intents).
"""

from __future__ import annotations

import re

PH_RE = re.compile(r"\{\{[^{}]+\}\}")

INTENT_PLACEHOLDERS: dict[str, set[str]] = {
    "cancel_order": {
        "{{Customer Support Hours}}",
        "{{Customer Support Phone Number}}",
        "{{Online Company Portal Info}}",
        "{{Online Order Interaction}}",
        "{{Order Number}}",
        "{{Website URL}}",
    },
    "change_order": {"{{Order Number}}"},
    "change_shipping_address": set(),
    "check_cancellation_fee": set(),
    "check_invoice": {
        "{{Client Last Name}}",
        "{{Invoice Number}}",
        "{{Salutation}}",
    },
    "check_payment_methods": set(),
    "check_refund_policy": {"{{Order Number}}"},
    "complaint": set(),
    "contact_customer_service": {
        "{{Customer Support Hours}}",
        "{{Customer Support Phone Number}}",
        "{{Website URL}}",
    },
    "contact_human_agent": set(),
    "create_account": {"{{Account Category}}", "{{Account Type}}"},
    "delete_account": {"{{Account Category}}", "{{Account Type}}"},
    "delivery_options": {
        "{{Date Range}}",
        "{{Delivery City}}",
        "{{Delivery Country}}",
        "{{Store Location}}",
    },
    "delivery_period": {"{{Order Number}}", "{{Tracking Number}}"},
    "edit_account": {
        "{{Account Category}}",
        "{{Account Type}}",
        "{{Online Company Portal Info}}",
    },
    "get_invoice": {
        "{{Client Last Name}}",
        "{{Invoice Number}}",
        "{{Person Name}}",
        "{{Salutation}}",
    },
    "get_refund": {"{{Refund Amount}}"},
    "newsletter_subscription": set(),
    "payment_issue": set(),
    "place_order": set(),
    "recover_password": {"{{Forgot Password}}", "{{Login Page URL}}"},
    "registration_problems": set(),
    "review": set(),
    "set_up_shipping_address": set(),
    "switch_account": {
        "{{Account Category}}",
        "{{Account Change}}",
        "{{Account Type}}",
        "{{Profile}}",
        "{{Settings}}",
        "{{Upgrade Account}}",
    },
    "track_order": {
        "{{Online Order Interaction}}",
        "{{Order Number}}",
        "{{Order Status}}",
    },
    "track_refund": {"{{Currency Symbol}}", "{{Refund Amount}}"},
}

INTENT_CORE_PLACEHOLDERS: dict[str, set[str]] = {
    "cancel_order": {
        "{{Customer Support Hours}}",
        "{{Customer Support Phone Number}}",
        "{{Online Company Portal Info}}",
        "{{Online Order Interaction}}",
        "{{Order Number}}",
        "{{Website URL}}",
    },
    "change_order": {"{{Order Number}}"},
    "change_shipping_address": set(),
    "check_cancellation_fee": set(),
    "check_invoice": {
        "{{Client Last Name}}",
        "{{Invoice Number}}",
        "{{Salutation}}",
    },
    "check_payment_methods": set(),
    "check_refund_policy": set(),
    "complaint": set(),
    "contact_customer_service": {
        "{{Customer Support Hours}}",
        "{{Customer Support Phone Number}}",
        "{{Website URL}}",
    },
    "contact_human_agent": set(),
    "create_account": {"{{Account Type}}"},
    "delete_account": {"{{Account Type}}"},
    "delivery_options": {"{{Date Range}}"},
    "delivery_period": {"{{Order Number}}", "{{Tracking Number}}"},
    "edit_account": set(),
    "get_invoice": {"{{Invoice Number}}"},
    "get_refund": set(),
    "newsletter_subscription": set(),
    "payment_issue": set(),
    "place_order": set(),
    "recover_password": {"{{Login Page URL}}"},
    "registration_problems": set(),
    "review": set(),
    "set_up_shipping_address": set(),
    "switch_account": {
        "{{Account Category}}",
        "{{Account Change}}",
        "{{Account Type}}",
        "{{Profile}}",
        "{{Settings}}",
        "{{Upgrade Account}}",
    },
    "track_order": {"{{Order Number}}"},
    "track_refund": {"{{Currency Symbol}}", "{{Refund Amount}}"},
}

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
