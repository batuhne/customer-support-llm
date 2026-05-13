"""Constrain model output placeholders based on intent."""

from __future__ import annotations

import re

PH_RE = re.compile(r"\{\{[^{}]+\}\}")

INTENT_RULES: dict[str, dict[str, set[str]]] = {
    "cancel_order": {
        "allowed": {
            "{{Customer Support Hours}}",
            "{{Customer Support Phone Number}}",
            "{{Online Company Portal Info}}",
            "{{Online Order Interaction}}",
            "{{Order Number}}",
            "{{Website URL}}",
        },
        "core": {
            "{{Customer Support Hours}}",
            "{{Customer Support Phone Number}}",
            "{{Online Company Portal Info}}",
            "{{Online Order Interaction}}",
            "{{Order Number}}",
            "{{Website URL}}",
        },
    },
    "change_order": {
        "allowed": {"{{Order Number}}"},
        "core": {"{{Order Number}}"},
    },
    "change_shipping_address": {"allowed": set(), "core": set()},
    "check_cancellation_fee": {"allowed": set(), "core": set()},
    "check_invoice": {
        "allowed": {
            "{{Client Last Name}}",
            "{{Invoice Number}}",
            "{{Salutation}}",
        },
        "core": {
            "{{Client Last Name}}",
            "{{Invoice Number}}",
            "{{Salutation}}",
        },
    },
    "check_payment_methods": {"allowed": set(), "core": set()},
    "check_refund_policy": {
        "allowed": {"{{Order Number}}"},
        "core": set(),
    },
    "complaint": {"allowed": set(), "core": set()},
    "contact_customer_service": {
        "allowed": {
            "{{Customer Support Hours}}",
            "{{Customer Support Phone Number}}",
            "{{Website URL}}",
        },
        "core": {
            "{{Customer Support Hours}}",
            "{{Customer Support Phone Number}}",
            "{{Website URL}}",
        },
    },
    "contact_human_agent": {"allowed": set(), "core": set()},
    "create_account": {
        "allowed": {"{{Account Category}}", "{{Account Type}}"},
        "core": {"{{Account Type}}"},
    },
    "delete_account": {
        "allowed": {"{{Account Category}}", "{{Account Type}}"},
        "core": {"{{Account Type}}"},
    },
    "delivery_options": {
        "allowed": {
            "{{Date Range}}",
            "{{Delivery City}}",
            "{{Delivery Country}}",
            "{{Store Location}}",
        },
        "core": {"{{Date Range}}"},
    },
    "delivery_period": {
        "allowed": {"{{Order Number}}", "{{Tracking Number}}"},
        "core": {"{{Order Number}}", "{{Tracking Number}}"},
    },
    "edit_account": {
        "allowed": {
            "{{Account Category}}",
            "{{Account Type}}",
            "{{Online Company Portal Info}}",
        },
        "core": set(),
    },
    "get_invoice": {
        "allowed": {
            "{{Client Last Name}}",
            "{{Invoice Number}}",
            "{{Person Name}}",
            "{{Salutation}}",
        },
        "core": {"{{Invoice Number}}"},
    },
    "get_refund": {
        "allowed": {"{{Refund Amount}}"},
        "core": set(),
    },
    "newsletter_subscription": {"allowed": set(), "core": set()},
    "payment_issue": {"allowed": set(), "core": set()},
    "place_order": {"allowed": set(), "core": set()},
    "recover_password": {
        "allowed": {"{{Forgot Password}}", "{{Login Page URL}}"},
        "core": {"{{Login Page URL}}"},
    },
    "registration_problems": {"allowed": set(), "core": set()},
    "review": {"allowed": set(), "core": set()},
    "set_up_shipping_address": {"allowed": set(), "core": set()},
    "switch_account": {
        "allowed": {
            "{{Account Category}}",
            "{{Account Change}}",
            "{{Account Type}}",
            "{{Profile}}",
            "{{Settings}}",
            "{{Upgrade Account}}",
        },
        "core": {
            "{{Account Category}}",
            "{{Account Change}}",
            "{{Account Type}}",
            "{{Profile}}",
            "{{Settings}}",
            "{{Upgrade Account}}",
        },
    },
    "track_order": {
        "allowed": {
            "{{Online Order Interaction}}",
            "{{Order Number}}",
            "{{Order Status}}",
        },
        "core": {"{{Order Number}}"},
    },
    "track_refund": {
        "allowed": {"{{Currency Symbol}}", "{{Refund Amount}}"},
        "core": {"{{Currency Symbol}}", "{{Refund Amount}}"},
    },
}

for _intent, _rule in INTENT_RULES.items():
    if not _rule["core"] <= _rule["allowed"]:
        raise ValueError(
            f"INTENT_RULES[{_intent!r}]: core {_rule['core'] - _rule['allowed']} "
            f"is not a subset of allowed"
        )

INTENT_PLACEHOLDERS: dict[str, set[str]] = {k: v["allowed"] for k, v in INTENT_RULES.items()}
INTENT_CORE_PLACEHOLDERS: dict[str, set[str]] = {k: v["core"] for k, v in INTENT_RULES.items()}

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

    if "{{Order Number}}" in remaining:
        parts.append(FOOTER_FRAGMENTS["{{Order Number}}"])
        remaining.discard("{{Order Number}}")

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
    rule = INTENT_RULES.get(norm)
    if rule is None:
        return pred

    txt = strip_unexpected_placeholders(pred, rule["allowed"])

    core = rule["core"]
    if not core:
        return txt
    missing = core - extract_placeholders(txt)
    if not missing:
        return txt
    return _append_missing_footer(txt, missing)
