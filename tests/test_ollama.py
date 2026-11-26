"""Offline end-to-end tests for the Ollama integration.

These use the real `ollama` client and the real OpenInference instrumentor, wired up
through traceroot's registry. Only the HTTP layer is replaced (httpx.MockTransport),
so no Ollama server is needed.
"""

import asyncio
import importlib.util
import json

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from traceroot.instrumentation.registry import Integration, initialize_integrations

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("ollama") is None
    or importlib.util.find_spec("openinference.instrumentation.ollama") is None,
    reason="ollama or openinference-instrumentation-ollama not installed",
)

MODEL = "llama3.2:1b"
PROMPT_TOKENS = 26
COMPLETION_TOKENS = 3


def _final_chunk(content: str) -> dict:
    return {
        "model": MODEL,
        "created_at": "2026-11-26T12:00:00Z",
        "message": {"role": "assistant", "content": content},
        "done": True,
        "done_reason": "stop",
        "total_duration": 1,
        "load_duration": 1,
        "prompt_eval_count": PROMPT_TOKENS,
        "prompt_eval_duration": 1,
        "eval_count": COMPLETION_TOKENS,
        "eval_duration": 1,
    }


def _handler(request):
    import httpx

    assert request.url.path == "/api/chat"
    body = json.loads(request.content)
    if not body.get("stream"):
        return httpx.Response(200, json=_final_chunk("Hello there!"))
    pieces = ["Hello", " there", "!"]
    lines = [
        json.dumps(
            {
                "model": MODEL,
                "created_at": "2026-11-26T12:00:00Z",
                "message": {"role": "assistant", "content": p},
                "done": False,
            }
        )
        for p in pieces
    ]
    lines.append(json.dumps(_final_chunk("")))
    return httpx.Response(
        200,
        content=("\n".join(lines) + "\n").encode(),
        headers={"content-type": "application/x-ndjson"},
    )


@pytest.fixture
def ollama_spans():
    """Instrument Ollama via traceroot's registry; yield the exporter; undo afterwards."""
    from openinference.instrumentation.ollama import OllamaInstrumentor

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    assert initialize_integrations(provider, [Integration.OLLAMA]) == [Integration.OLLAMA]
    try:
        yield exporter
    finally:
        OllamaInstrumentor().uninstrument()


def _assert_llm_span(exporter, output_text: str):
    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = dict(spans[0].attributes)
    assert attrs["openinference.span.kind"] == "LLM"
    assert attrs["llm.provider"] == "ollama"
    assert attrs["llm.model_name"] == MODEL
    assert attrs["llm.input_messages.0.message.content"] == "Say hello"
    assert attrs["llm.output_messages.0.message.content"] == output_text
    assert attrs["llm.token_count.prompt"] == PROMPT_TOKENS
    assert attrs["llm.token_count.completion"] == COMPLETION_TOKENS
    assert attrs["llm.token_count.total"] == PROMPT_TOKENS + COMPLETION_TOKENS


def _messages():
    return [{"role": "user", "content": "Say hello"}]


def test_ollama_chat_creates_llm_span(ollama_spans):
    import httpx
    import ollama

    client = ollama.Client(host="http://ollama.test", transport=httpx.MockTransport(_handler))
    response = client.chat(model=MODEL, messages=_messages())

    assert response.message.content == "Hello there!"
    _assert_llm_span(ollama_spans, "Hello there!")


def test_ollama_streamed_chat_creates_one_llm_span(ollama_spans):
    import httpx
    import ollama

    client = ollama.Client(host="http://ollama.test", transport=httpx.MockTransport(_handler))
    text = "".join(
        c.message.content for c in client.chat(model=MODEL, messages=_messages(), stream=True)
    )

    assert text == "Hello there!"
    _assert_llm_span(ollama_spans, "Hello there!")


def test_ollama_async_chat_creates_llm_span(ollama_spans):
    import httpx
    import ollama

    async def run():
        client = ollama.AsyncClient(
            host="http://ollama.test", transport=httpx.MockTransport(_handler)
        )
        return await client.chat(model=MODEL, messages=_messages())

    response = asyncio.run(run())

    assert response.message.content == "Hello there!"
    _assert_llm_span(ollama_spans, "Hello there!")
