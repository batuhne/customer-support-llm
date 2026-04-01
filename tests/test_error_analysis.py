from customer_support_llm.evaluation.error_analysis import classify_error


class TestClassifyError:
    def test_acceptable(self):
        gold = "Your order {{Order Number}} has been cancelled."
        pred = "Order {{Order Number}} is now cancelled."
        errors = classify_error(pred, gold)
        assert errors == ["acceptable"]

    def test_hallucinated_placeholder(self):
        gold = "Your order is cancelled."
        pred = "Your order {{Order Number}} is cancelled."
        errors = classify_error(pred, gold)
        assert "hallucinated_placeholder" in errors

    def test_missing_placeholder(self):
        gold = "Order {{Order Number}} cancelled."
        pred = "Order cancelled."
        errors = classify_error(pred, gold)
        assert "missing_placeholder" in errors

    def test_too_short(self):
        gold = "A long response with many words about the order."
        pred = "Ok."
        errors = classify_error(pred, gold)
        assert "too_short" in errors

    def test_generation_error(self):
        errors = classify_error("[ERROR] timeout", "some gold text")
        assert "generation_error" in errors

    def test_off_topic(self):
        gold = "Your refund will arrive in 5 days."
        pred = "The weather is nice today."
        errors = classify_error(pred, gold)
        assert "off_topic" in errors
