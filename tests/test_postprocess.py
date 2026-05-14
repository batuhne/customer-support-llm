import pytest

from customer_support_llm.inference.postprocess import (
    CANON_CANCEL,
    INTENT_CORE_PLACEHOLDERS,
    INTENT_PLACEHOLDERS,
    constrain_by_intent,
    extract_placeholders,
    strip_unexpected_placeholders,
)

ALL_INTENTS = [
    "cancel_order",
    "change_order",
    "change_shipping_address",
    "check_cancellation_fee",
    "check_invoice",
    "check_payment_methods",
    "check_refund_policy",
    "complaint",
    "contact_customer_service",
    "contact_human_agent",
    "create_account",
    "delete_account",
    "delivery_options",
    "delivery_period",
    "edit_account",
    "get_invoice",
    "get_refund",
    "newsletter_subscription",
    "payment_issue",
    "place_order",
    "recover_password",
    "registration_problems",
    "review",
    "set_up_shipping_address",
    "switch_account",
    "track_order",
    "track_refund",
]


class TestIntentDictCoverage:
    def test_all_27_intents_present(self):
        assert set(INTENT_PLACEHOLDERS.keys()) == set(ALL_INTENTS)
        assert set(INTENT_CORE_PLACEHOLDERS.keys()) == set(ALL_INTENTS)

    @pytest.mark.parametrize("intent", ALL_INTENTS)
    def test_core_is_subset_of_allowed(self, intent):
        assert INTENT_CORE_PLACEHOLDERS[intent] <= INTENT_PLACEHOLDERS[intent]

    def test_check_invoice_uses_invoice_number(self):
        assert "{{Invoice Number}}" in INTENT_PLACEHOLDERS["check_invoice"]
        assert "{{Invoice Number}}" in INTENT_CORE_PLACEHOLDERS["check_invoice"]
        assert "{{Order Number}}" not in INTENT_PLACEHOLDERS["check_invoice"]

    def test_recover_password_uses_login_page(self):
        assert "{{Login Page URL}}" in INTENT_PLACEHOLDERS["recover_password"]
        assert "{{Login Page URL}}" in INTENT_CORE_PLACEHOLDERS["recover_password"]

    def test_switch_account_uses_account_type(self):
        assert "{{Account Type}}" in INTENT_PLACEHOLDERS["switch_account"]
        assert "{{Account Type}}" in INTENT_CORE_PLACEHOLDERS["switch_account"]

    @pytest.mark.parametrize(
        "intent",
        [
            "change_shipping_address",
            "check_cancellation_fee",
            "newsletter_subscription",
            "review",
            "place_order",
            "set_up_shipping_address",
        ],
    )
    def test_no_placeholder_intents_have_empty_sets(self, intent):
        assert INTENT_PLACEHOLDERS[intent] == set()
        assert INTENT_CORE_PLACEHOLDERS[intent] == set()


class TestExtractPlaceholders:
    def test_basic(self):
        assert extract_placeholders("{{Order Number}}") == {"{{Order Number}}"}

    def test_empty(self):
        assert extract_placeholders("") == set()


class TestStripUnexpected:
    def test_removes_disallowed(self):
        text = "Use {{Order Number}} and {{Random Thing}}"
        result = strip_unexpected_placeholders(text, {"{{Order Number}}"})
        assert "{{Order Number}}" in result
        assert "{{Random Thing}}" not in result

    def test_keeps_all_allowed(self):
        text = "Use {{Order Number}}"
        result = strip_unexpected_placeholders(text, {"{{Order Number}}"})
        assert "{{Order Number}}" in result

    def test_drops_line_with_only_disallowed(self):
        text = "Line 1\n{{Bad Placeholder}}\nLine 3"
        result = strip_unexpected_placeholders(text, set())
        assert "Bad Placeholder" not in result
        assert "Line 1" in result
        assert "Line 3" in result


class TestConstrainByIntent:
    def test_cancel_order_adds_missing(self):
        pred = "I'll cancel order {{Order Number}}."
        result = constrain_by_intent(pred, "cancel my order", "cancel_order")
        for ph in CANON_CANCEL:
            assert ph in result

    def test_change_order_strips_extras(self):
        pred = "Changed {{Order Number}} and {{Website URL}}"
        result = constrain_by_intent(pred, "change order", "change_order")
        assert "{{Order Number}}" in result
        assert "{{Website URL}}" not in result

    def test_unknown_intent_unchanged(self):
        pred = "Here is {{Random}} placeholder"
        result = constrain_by_intent(pred, "help me", "some_unknown_intent")
        assert result == pred

    def test_none_intent_unchanged(self):
        pred = "Some text {{Order Number}}"
        result = constrain_by_intent(pred, "question", None)
        assert result == pred

    def test_empty_pred(self):
        assert constrain_by_intent("", "question", "cancel_order") == ""

    def test_case_insensitive_intent(self):
        pred = "Cancel {{Order Number}}"
        result = constrain_by_intent(pred, "cancel", "CANCEL_ORDER")
        for ph in CANON_CANCEL:
            assert ph in result

    def test_empty_set_intent_strips_all_placeholders(self):
        pred = "Your shipping address is updated.\nReference: {{Order Number}}"
        result = constrain_by_intent(pred, "change shipping", "change_shipping_address")
        assert "{{Order Number}}" not in result
        assert "Your shipping address is updated." in result

    def test_empty_set_intent_differs_from_unknown(self):
        pred = "Anything {{Random Thing}}"
        empty_set_result = constrain_by_intent(pred, "q", "change_shipping_address")
        unknown_result = constrain_by_intent(pred, "q", "totally_unknown_intent")
        assert "{{Random Thing}}" not in empty_set_result
        assert "{{Random Thing}}" in unknown_result

    def test_recover_password_injects_login_page_url(self):
        pred = "Sure, I can help you reset your password."
        result = constrain_by_intent(pred, "reset password", "recover_password")
        assert "{{Login Page URL}}" in result

    def test_change_order_injects_missing_order_number(self):
        pred = "Got it, I will change that for you."
        result = constrain_by_intent(pred, "change order", "change_order")
        assert "{{Order Number}}" in result

    def test_no_footer_when_all_core_placeholders_present(self):
        pred = (
            "Cancelling {{Order Number}}. Reach {{Customer Support Hours}} at "
            "{{Customer Support Phone Number}}, visit {{Website URL}} via your "
            "{{Online Company Portal Info}} and {{Online Order Interaction}}."
        )
        result = constrain_by_intent(pred, "cancel", "cancel_order")
        assert "If you need help, you can use" not in result

    def test_switch_account_injects_multiple_core_placeholders(self):
        pred = "I can switch that for you."
        result = constrain_by_intent(pred, "switch", "switch_account")
        for ph in ["{{Account Type}}", "{{Settings}}", "{{Profile}}"]:
            assert ph in result
