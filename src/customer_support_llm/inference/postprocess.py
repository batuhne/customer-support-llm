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


FOOTER_FRAGMENTS: dict[str, str] = {
    "{{Order Number}}": "order {{Order Number}}",
    "{{Tracking Number}}": "tracking number {{Tracking Number}}",
    "{{Invoice Number}}": "invoice {{Invoice Number}}",
    "{{Login Page URL}}": "the {{Login Page URL}}",
    "{{Website URL}}": "{{Website URL}}",
    "{{Customer Support Phone Number}}": "{{Customer Support Phone Number}}",
    "{{Customer Support Hours}}": "{{Customer Support Hours}}",
    "{{Online Order Interaction}}": "{{Online Order Interaction}}",
    "{{Online Company Portal Info}}": "your {{Online Company Portal Info}}",
    "{{Account Type}}": "{{Account Type}}",
    "{{Account Category}}": "{{Account Category}}",
    "{{Refund Amount}}": "{{Refund Amount}}",
    "{{Currency Symbol}}": "{{Currency Symbol}}",
    "{{Date Range}}": "{{Date Range}}",
    "{{Order Status}}": "{{Order Status}}",
    "{{Profile}}": "{{Profile}}",
    "{{Settings}}": "{{Settings}}",
}


def _join_natural(parts: list[str]) -> str:
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]} or {parts[1]}"
    return ", ".join(parts[:-1]) + ", or " + parts[-1]


def _append_missing_footer(text: str, missing: set[str]) -> str:
    if not missing:
        return text

    remaining = set(missing)
    parts: list[str] = []

    # Order Number reads better up front when present.
    if "{{Order Number}}" in remaining:
        parts.append(FOOTER_FRAGMENTS["{{Order Number}}"])
        remaining.discard("{{Order Number}}")

    # Combine hours+phone into one natural phrase when both are missing.
    if (
        "{{Customer Support Phone Number}}" in remaining
        and "{{Customer Support Hours}}" in remaining
    ):
        parts.append("{{Customer Support Hours}} at {{Customer Support Phone Number}}")
        remaining.discard("{{Customer Support Phone Number}}")
        remaining.discard("{{Customer Support Hours}}")

    for ph in sorted(remaining):
        parts.append(FOOTER_FRAGMENTS.get(ph, ph))

    footer = "\nIf you need help, you can use " + _join_natural(parts) + "."
    return text.rstrip() + footer


def constrain_by_intent(pred: str, user: str, intent: str | None) -> str:
    if not pred:
        return pred

    norm = (intent or "").strip().lower()
    expected = INTENT_PLACEHOLDERS.get(norm)
    if expected is None:
        return pred

    txt = strip_unexpected_placeholders(pred, expected)

    core = INTENT_CORE_PLACEHOLDERS.get(norm, set())
    if not core:
        return txt
    missing = core - extract_placeholders(txt)
    if not missing:
        return txt
    return _append_missing_footer(txt, missing)
