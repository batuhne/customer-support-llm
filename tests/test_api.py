"""API schema and endpoint tests (model loading mocked)."""

import sys
import types
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from customer_support_llm.api.schemas import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    Choice,
    HealthResponse,
)


class TestSchemas:
    def test_chat_request_defaults(self):
        req = ChatRequest(messages=[ChatMessage(role="user", content="hi")])
        assert req.max_tokens == 256
        assert req.temperature == 0.0
        assert req.stream is False
        assert req.intent is None

    def test_chat_request_accepts_intent(self):
        req = ChatRequest(
            messages=[ChatMessage(role="user", content="cancel my order")],
            intent="cancel_order",
        )
        assert req.intent == "cancel_order"

    def test_chat_response_structure(self):
        resp = ChatResponse(
            choices=[Choice(message=ChatMessage(role="assistant", content="hello"))]
        )
        assert resp.choices[0].message.content == "hello"
        assert resp.object == "chat.completion"

    def test_health_response(self):
        h = HealthResponse(status="ok", model="test", adapter=None)
        assert h.status == "ok"

    def test_chat_request_validation(self):
        try:
            ChatRequest(messages=[ChatMessage(role="user", content="hi")], temperature=5.0)
            assert False, "Should reject temp > 2.0"
        except Exception:
            pass


@pytest.fixture
def mock_app(monkeypatch):
    """Patch the model + tokenizer + mlx_lm.generate so the endpoint can run offline."""
    fake_tokenizer = MagicMock()
    fake_tokenizer.apply_chat_template.return_value = "<prompt>"

    fake_mlx = types.ModuleType("mlx_lm")
    fake_mlx.generate = lambda *args, **kwargs: "I'll help you with that."
    fake_mlx.load = lambda *args, **kwargs: (MagicMock(), fake_tokenizer)
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx)

    fake_sample_utils = types.ModuleType("mlx_lm.sample_utils")
    fake_sample_utils.make_sampler = lambda **kwargs: None
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", fake_sample_utils)

    from customer_support_llm.api import app as app_module

    app_module.app.state.model = MagicMock()
    app_module.app.state.tokenizer = fake_tokenizer
    app_module.app.state.adapter_path = None
    return app_module.app


class TestPostprocessingApplied:
    def test_intent_triggers_footer_injection(self, mock_app):
        with TestClient(mock_app) as client:
            r = client.post(
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "reset my password"}],
                    "intent": "recover_password",
                },
            )
        assert r.status_code == 200
        content = r.json()["choices"][0]["message"]["content"]
        assert "{{Login Page URL}}" in content

    def test_no_intent_leaves_response_alone(self, mock_app):
        with TestClient(mock_app) as client:
            r = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hello"}]},
            )
        assert r.status_code == 200
        assert r.json()["choices"][0]["message"]["content"] == "I'll help you with that."
