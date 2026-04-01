from customer_support_llm.inference.postprocess import (
    CANON_CANCEL,
    constrain_by_intent,
    extract_placeholders,
    strip_unexpected_placeholders,
)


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
