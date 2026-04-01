import json

from customer_support_llm.evaluation.evaluate import (
    load_predictions,
    placeholder_score,
)


class TestLoadPredictions:
    def test_loads_fixture(self, sample_predictions_path):
        preds, refs = load_predictions(sample_predictions_path)
        assert len(preds) == 3
        assert len(refs) == 3
        assert all(isinstance(p, str) for p in preds)

    def test_empty_file_raises(self, tmp_path):
        p = tmp_path / "empty.jsonl"
        p.write_text("")
        try:
            load_predictions(str(p))
            assert False, "Should have raised ValueError"
        except ValueError:
            pass

    def test_skips_missing_fields(self, tmp_path):
        p = tmp_path / "partial.jsonl"
        lines = [
            json.dumps({"prediction": "hello", "gold": "world"}),
            json.dumps({"prediction": "", "gold": "world"}),
            json.dumps({"prediction": "hi", "gold": ""}),
        ]
        p.write_text("\n".join(lines))
        preds, refs = load_predictions(str(p))
        assert len(preds) == 1


class TestPlaceholderScore:
    def test_perfect(self):
        preds = ["{{Order Number}} done", "{{Website URL}} here"]
        refs = ["{{Order Number}} ok", "{{Website URL}} there"]
        assert placeholder_score(preds, refs) == 1.0

    def test_zero(self):
        preds = ["no placeholders", "also none"]
        refs = ["{{Order Number}}", "{{Website URL}}"]
        assert placeholder_score(preds, refs) == 0.0

    def test_partial(self):
        preds = ["{{Order Number}}", "missing"]
        refs = ["{{Order Number}}", "{{Website URL}}"]
        assert placeholder_score(preds, refs) == 0.5

    def test_empty(self):
        assert placeholder_score([], []) == 0.0
