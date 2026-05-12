from customer_support_llm.evaluation.breakdown import prf, run_breakdown


class TestPRF:
    def test_perfect_match(self):
        prec, rec, f1, tp, fp, fn = prf({"a", "b"}, {"a", "b"})
        assert tp == 2
        assert fp == 0
        assert fn == 0
        assert f1 == 1.0

    def test_no_overlap(self):
        prec, rec, f1, tp, fp, fn = prf({"a"}, {"b"})
        assert tp == 0
        assert fp == 1
        assert fn == 1
        assert f1 == 0.0

    def test_partial(self):
        prec, rec, f1, tp, fp, fn = prf({"a", "c"}, {"a", "b"})
        assert tp == 1
        assert fp == 1
        assert fn == 1

    def test_empty_sets(self):
        prec, rec, f1, tp, fp, fn = prf(set(), set())
        assert tp == 0
        assert fp == 0
        assert fn == 0
        # No placeholders expected, none predicted = perfect row, not a failure.
        assert prec == 1.0
        assert rec == 1.0
        assert f1 == 1.0

    def test_empty_pred_nonempty_gold(self):
        prec, rec, f1, tp, fp, fn = prf(set(), {"a"})
        assert tp == 0
        assert fn == 1
        assert rec == 0.0
        assert f1 == 0.0

    def test_nonempty_pred_empty_gold(self):
        prec, rec, f1, tp, fp, fn = prf({"a"}, set())
        assert tp == 0
        assert fp == 1
        assert prec == 0.0
        assert f1 == 0.0


class TestRunBreakdown:
    def test_runs_on_fixture(self, sample_predictions_path):
        output = run_breakdown(sample_predictions_path)
        assert "OVERALL" in output
        assert "Precision/Recall" in output
