"""FastAPI server for customer support LLM inference."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from customer_support_llm.api.schemas import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    Choice,
    HealthResponse,
    StreamChoice,
    StreamChunk,
    StreamDelta,
)
from customer_support_llm.config import settings
from customer_support_llm.inference.postprocess import constrain_by_intent

log = logging.getLogger(__name__)

_model = None
_tokenizer = None
_adapter_path: str | None = None


def _load_model():
    global _model, _tokenizer, _adapter_path
    from mlx_lm import load

    adapter = os.environ.get("ADAPTER_PATH", str(settings.adapter_dir))
    model_id = os.environ.get("MODEL_ID", settings.model_id)

    if os.path.isdir(adapter):
        log.info("Loading model %s with adapter %s", model_id, adapter)
        _model, _tokenizer = load(model_id, adapter_path=adapter)
        _adapter_path = adapter
    else:
        log.info("Loading model %s (no adapter)", model_id)
        _model, _tokenizer = load(model_id)
        _adapter_path = None

    log.info("Model loaded")


@asynccontextmanager
async def lifespan(app: FastAPI):
    await asyncio.to_thread(_load_model)
    yield


app = FastAPI(
    title="Customer Support LLM",
    version="0.2.0",
    lifespan=lifespan,
)


def _build_prompt(messages: list[ChatMessage]) -> str:
    formatted = [{"role": m.role, "content": m.content} for m in messages]
    has_system = any(m.role == "system" for m in messages)
    if not has_system:
        formatted.insert(0, {"role": "system", "content": settings.system_prompt})
    return _tokenizer.apply_chat_template(
        formatted,
        tokenize=False,
        add_generation_prompt=True,
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok" if _model is not None else "not_loaded",
        model=settings.model_id,
        adapter=_adapter_path,
    )


def _last_user_message(messages: list[ChatMessage]) -> str:
    for m in reversed(messages):
        if m.role == "user":
            return m.content
    return ""


@app.post("/v1/chat/completions", response_model=ChatResponse)
async def chat_completions(req: ChatRequest):
    if _model is None:
        raise HTTPException(503, "Model not loaded")

    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    prompt = _build_prompt(req.messages)
    user_text = _last_user_message(req.messages)

    if req.stream:
        return _stream_response(prompt, req, user_text)

    text = await run_in_threadpool(
        generate,
        _model,
        _tokenizer,
        prompt=prompt,
        max_tokens=req.max_tokens,
        sampler=make_sampler(temp=req.temperature),
    )
    text = constrain_by_intent(text, user_text, req.intent)

    return ChatResponse(
        choices=[Choice(message=ChatMessage(role="assistant", content=text))],
    )


def _stream_response(prompt: str, req: ChatRequest, user_text: str) -> StreamingResponse:
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    async def generate_chunks():
        text = await run_in_threadpool(
            generate,
            _model,
            _tokenizer,
            prompt=prompt,
            max_tokens=req.max_tokens,
            sampler=make_sampler(temp=req.temperature),
        )
        text = constrain_by_intent(text, user_text, req.intent)
        # Postprocessing needs the full text to strip and inject placeholders,
        # so real token streaming via stream_generate would bypass it. We
        # generate fully, then chunk for SSE presentation only.
        words = text.split(" ")
        for i, word in enumerate(words):
            token = word if i == 0 else " " + word
            chunk = StreamChunk(
                choices=[StreamChoice(delta=StreamDelta(content=token))],
            )
            yield f"data: {json.dumps(chunk.model_dump())}\n\n"

        final = StreamChunk(
            choices=[StreamChoice(delta=StreamDelta(), finish_reason="stop")],
        )
        yield f"data: {json.dumps(final.model_dump())}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate_chunks(),
        media_type="text/event-stream",
    )
