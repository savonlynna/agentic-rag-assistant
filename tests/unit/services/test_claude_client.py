"""Tests for the Claude client (Anthropic SDK mocked; no network)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel

from src.config import Settings
from src.services.llm.claude_client import ClaudeClient, ClaudeException, sources_from_chunks


class Verdict(BaseModel):
    score: int
    reason: str


def _settings(**kw):
    return Settings(anthropic_api_key="sk-test", anthropic_model="claude-haiku-5-5", **kw)


def _sdk():
    sdk = MagicMock()
    sdk.messages.create = AsyncMock()
    sdk.messages.parse = AsyncMock()
    sdk.models.retrieve = AsyncMock(return_value=SimpleNamespace(id="claude-haiku-5-5"))
    return sdk


def _text_response(text, stop="end_turn"):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason=stop)


def test_requires_api_key():
    with pytest.raises(ClaudeException, match="ANTHROPIC_API_KEY"):
        ClaudeClient(Settings(anthropic_api_key=""))


def test_non_claude_model_names_fall_back_to_configured_model():
    client = ClaudeClient(_settings(), client=_sdk())
    assert client.get_langchain_model("llama3.2:1b").model == "claude-haiku-5-5"
    assert client.get_langchain_model("claude-sonnet-5-5").model == "claude-sonnet-5-5"


@pytest.mark.asyncio
async def test_structured_output_uses_parse_with_schema_and_low_effort():
    sdk = _sdk()
    sdk.messages.parse.return_value = SimpleNamespace(parsed_output=Verdict(score=90, reason="on topic"), stop_reason="end_turn")
    llm = ClaudeClient(_settings(), client=sdk).get_langchain_model()

    out = await llm.with_structured_output(Verdict).ainvoke("Is this in scope?")

    assert out == Verdict(score=90, reason="on topic")
    kwargs = sdk.messages.parse.call_args.kwargs
    assert kwargs["output_format"] is Verdict
    assert kwargs["output_config"] == {"effort": "low"}
    assert kwargs["model"] == "claude-haiku-5-5"
    assert kwargs["messages"] == [{"role": "user", "content": "Is this in scope?"}]
    assert "temperature" not in kwargs  # current models reject sampling params


@pytest.mark.asyncio
async def test_plain_invoke_returns_ai_message():
    sdk = _sdk()
    sdk.messages.create.return_value = _text_response("Refunds take 5 days [1].")
    msg = await ClaudeClient(_settings(), client=sdk).get_langchain_model().ainvoke("q")
    assert msg.content == "Refunds take 5 days [1]."


@pytest.mark.asyncio
async def test_refusal_raises():
    sdk = _sdk()
    sdk.messages.create.return_value = _text_response("", stop="refusal")
    with pytest.raises(ClaudeException, match="declined"):
        await ClaudeClient(_settings(), client=sdk).get_langchain_model().ainvoke("q")


@pytest.mark.asyncio
async def test_generate_rag_answer_shape():
    sdk = _sdk()
    sdk.messages.create.return_value = _text_response("Answer [1]")
    chunks = [
        {"arxiv_id": "refund-1", "title": "Refund Policy", "section_title": "Eligibility", "chunk_text": "..."},
        {"arxiv_id": "refund-1", "title": "Refund Policy", "section_title": "Eligibility", "chunk_text": "..."},
        {"arxiv_id": "hb-2", "title": "Handbook", "chunk_text": "..."},
    ]
    res = await ClaudeClient(_settings(), client=sdk).generate_rag_answer("q", chunks)
    assert res["answer"] == "Answer [1]"
    assert res["sources"] == ["Refund Policy — Eligibility", "Handbook"]


@pytest.mark.asyncio
async def test_stream_yields_ollama_shaped_chunks():
    sdk = _sdk()

    class FakeStream:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        @property
        async def text_stream(self):  # pragma: no cover - replaced below
            yield ""

        async def get_final_message(self):
            return _text_response("Hello world")

    stream = FakeStream()

    async def gen():
        for t in ["Hello", " world"]:
            yield t

    type(stream).text_stream = property(lambda self: gen())
    sdk.messages.stream = MagicMock(return_value=stream)

    out = [c async for c in ClaudeClient(_settings(), client=sdk).generate_rag_answer_stream("q", [])]
    assert out == [{"response": "Hello", "done": False}, {"response": " world", "done": False}, {"response": "", "done": True}]


@pytest.mark.asyncio
async def test_health_check():
    res = await ClaudeClient(_settings(), client=_sdk()).health_check()
    assert res["status"] == "healthy"


def test_sources_from_chunks_falls_back_to_id():
    assert sources_from_chunks([{"arxiv_id": "x-1"}]) == ["x-1"]
