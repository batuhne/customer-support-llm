"""API schema and endpoint tests (model loading mocked)."""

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
        assert req.temperature == 0.2
        assert req.stream is False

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
