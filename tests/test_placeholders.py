import pytest

from customer_support_llm.evaluation.placeholders import (
    assert_placeholders_intact,
    extract_placeholders,
    same_placeholders,
    validate_placeholders,
)


class TestExtract:
    def test_basic(self):
        text = "Order {{Order Number}} confirmed via {{Website URL}}."
        result = extract_placeholders(text)
        assert result == {"{{Order Number}}", "{{Website URL}}"}

    def test_empty_string(self):
        assert extract_placeholders("") == set()

    def test_none(self):
        assert extract_placeholders(None) == set()

    def test_no_placeholders(self):
        assert extract_placeholders("Just a regular sentence.") == set()

    def test_with_dashes_underscores(self):
        text = "Call {{Support-Phone}} or use {{web_url}}"
        assert extract_placeholders(text) == {"{{Support-Phone}}", "{{web_url}}"}

    def test_duplicate_placeholders(self):
        text = "{{Order Number}} and {{Order Number}} again"
        assert extract_placeholders(text) == {"{{Order Number}}"}


class TestValidate:
    def test_well_formed(self):
        assert validate_placeholders("Hello {{Order Number}}") == []

    def test_malformed_single_brace(self):
        result = validate_placeholders("Hello {Order Number}")
        assert "Order Number" in result

    def test_empty(self):
        assert validate_placeholders("") == []

    def test_mixed(self):
        text = "{{Good}} and {Bad}"
        result = validate_placeholders(text)
        assert "Bad" in result
        assert len(result) == 1


class TestSame:
    def test_identical(self):
        text = "Order {{Order Number}} done."
        assert same_placeholders(text, text) is True

    def test_different(self):
        pred = "Order {{Order Number}} done."
        gold = "Order {{Order Number}} at {{Website URL}}."
        assert same_placeholders(pred, gold) is False

    def test_both_empty(self):
        assert same_placeholders("hello", "world") is True

    def test_pred_extra(self):
        pred = "{{Order Number}} {{Website URL}}"
        gold = "{{Order Number}}"
        assert same_placeholders(pred, gold) is False


class TestAssert:
    def test_match_passes(self):
        assert_placeholders_intact("{{Order Number}}", "{{Order Number}}")

    def test_mismatch_raises(self):
        with pytest.raises(ValueError, match="Placeholder mismatch"):
            assert_placeholders_intact("{{Order Number}}", "{{Website URL}}")
