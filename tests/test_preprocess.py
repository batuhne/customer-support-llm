import json

from customer_support_llm.data.preprocess import (
    Example,
    apply_template,
    load_rows_from_local,
    stratified_split,
    to_messages,
    write_jsonl,
)


class TestToMessages:
    def test_structure(self):
        ex = Example("How do I cancel?", "Visit our portal.", "ORDER", "cancel_order")
        msgs = to_messages(ex, "You are helpful.")
        assert len(msgs) == 3
        assert msgs[0]["role"] == "system"
        assert msgs[1]["role"] == "user"
        assert msgs[2]["role"] == "assistant"
        assert msgs[1]["content"] == "How do I cancel?"
        assert msgs[2]["content"] == "Visit our portal."


class TestStratifiedSplit:
    def _make_rows(self, n=100):
        intents = ["cancel_order", "change_order", "track_refund", "reset_password"]
        return [Example(f"q{i}", f"a{i}", "CAT", intents[i % len(intents)]) for i in range(n)]

    def test_ratio_counts(self):
        rows = self._make_rows(100)
        train, val, test = stratified_split(rows, (0.8, 0.1, 0.1), seed=42)
        assert len(train) + len(val) + len(test) == 100
        assert len(train) >= 70  # roughly 80%

    def test_bad_ratios(self):
        rows = self._make_rows(20)
        try:
            stratified_split(rows, (0.5, 0.5, 0.5), seed=42)
            assert False, "Should have raised ValueError"
        except ValueError:
            pass

    def test_small_dataset(self):
        rows = self._make_rows(10)
        train, val, test = stratified_split(rows, (0.8, 0.1, 0.1), seed=42)
        assert len(train) + len(val) + len(test) == 10


class TestLoadFromLocal:
    def test_loads_fixture(self, sample_data_path):
        rows = load_rows_from_local(sample_data_path)
        assert len(rows) == 5
        assert all(isinstance(r, Example) for r in rows)
        assert rows[0].intent == "cancel_order"

    def test_empty_file_raises(self, tmp_path):
        p = tmp_path / "empty.jsonl"
        p.write_text("")
        try:
            load_rows_from_local(str(p))
            assert False, "Should have raised RuntimeError"
        except RuntimeError:
            pass


class TestWriteJsonl:
    def test_roundtrip(self, tmp_path):
        records = [{"a": 1, "b": "hello"}, {"a": 2, "b": "world"}]
        path = str(tmp_path / "out.jsonl")
        write_jsonl(path, records)

        loaded = []
        with open(path) as f:
            for line in f:
                loaded.append(json.loads(line))
        assert loaded == records


class TestApplyTemplate:
    def test_chat_schema(self):
        rows = [Example("q1", "a1", "CAT", "intent1")]
        result = apply_template(rows, None, "system prompt", "chat", None)
        assert len(result) == 1
        assert "messages" in result[0]
        assert result[0]["meta"]["intent"] == "intent1"

    def test_text_schema_no_tokenizer(self):
        rows = [Example("q1", "a1", "CAT", "intent1")]
        result = apply_template(rows, None, "system prompt", "text", None)
        assert len(result) == 1
        assert "text" in result[0]
        assert "q1" in result[0]["text"]
