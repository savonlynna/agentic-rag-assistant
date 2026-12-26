"""Claude (Anthropic) LLM client — drop-in alternative to OllamaClient.

Implements the same surface the rest of the app uses:

* ``health_check()``                       → /health endpoint
* ``generate_rag_answer()`` / ``_stream()`` → /ask and /stream endpoints
* ``get_langchain_model()``                → agent nodes, which call
  ``.ainvoke(prompt)`` and ``.with_structured_output(Model).ainvoke(prompt)``

Structured outputs use ``messages.parse(output_format=PydanticModel)``, so the
guardrail / grading / rewrite nodes get validated objects instead of parsing
free text. Calls go through the official ``anthropic`` SDK.
"""

from __future__ import annotations

import logging
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence, Type, TypeVar

import anthropic
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from src.config import Settings
from src.services.ollama.prompts import RAGPromptBuilder

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class ClaudeException(Exception):
    """Raised when a Claude call fails or is declined."""


def _to_messages(prompt: str | Sequence[BaseMessage]) -> tuple[Optional[str], List[dict]]:
    """Convert a plain prompt or LangChain messages into (system, messages)."""
    if isinstance(prompt, str):
        return None, [{"role": "user", "content": prompt}]

    system_parts: List[str] = []
    messages: List[dict] = []
    for msg in prompt:
        if isinstance(msg, SystemMessage):
            system_parts.append(str(msg.content))
        elif isinstance(msg, AIMessage):
            if msg.content:
                messages.append({"role": "assistant", "content": str(msg.content)})
        elif isinstance(msg, HumanMessage):
            messages.append({"role": "user", "content": str(msg.content)})
    if not messages:
        raise ClaudeException("No user message to send")
    return ("\n\n".join(system_parts) or None), messages


def _check_stop(response: Any) -> None:
    if getattr(response, "stop_reason", None) == "refusal":
        raise ClaudeException("Claude declined this request")


def _text_of(response: Any) -> str:
    return "".join(b.text for b in response.content if getattr(b, "type", None) == "text")


class _StructuredClaude:
    """Result of ``ClaudeChatModel.with_structured_output(Model)``."""

    def __init__(self, parent: "ClaudeChatModel", schema: Type[T]):
        self._parent = parent
        self._schema = schema

    async def ainvoke(self, prompt: str | Sequence[BaseMessage]) -> T:
        system, messages = _to_messages(prompt)
        kwargs: Dict[str, Any] = dict(
            model=self._parent.model,
            max_tokens=1024,
            messages=messages,
            output_format=self._schema,
            # Classification-style calls (guardrail, grading, rewrite) are short.
            output_config={"effort": "low"},
        )
        if system:
            kwargs["system"] = system
        response = await self._parent.client.messages.parse(**kwargs)
        _check_stop(response)
        if response.parsed_output is None:
            raise ClaudeException("Claude returned no structured output")
        return response.parsed_output


class ClaudeChatModel:
    """Minimal LangChain-style chat model backed by the Anthropic SDK."""

    def __init__(self, client: anthropic.AsyncAnthropic, model: str, max_tokens: int = 4096):
        self.client = client
        self.model = model
        self.max_tokens = max_tokens

    def with_structured_output(self, schema: Type[T]) -> _StructuredClaude:
        return _StructuredClaude(self, schema)

    async def ainvoke(self, prompt: str | Sequence[BaseMessage]) -> AIMessage:
        system, messages = _to_messages(prompt)
        kwargs: Dict[str, Any] = dict(model=self.model, max_tokens=self.max_tokens, messages=messages)
        if system:
            kwargs["system"] = system
        response = await self.client.messages.create(**kwargs)
        _check_stop(response)
        return AIMessage(content=_text_of(response))


class ClaudeClient:
    """Async Claude client with the same public methods as ``OllamaClient``."""

    def __init__(self, settings: Settings, client: Optional[anthropic.AsyncAnthropic] = None):
        if client is None and not settings.anthropic_api_key:
            raise ClaudeException("ANTHROPIC_API_KEY is not set (required when LLM_PROVIDER=anthropic)")
        self.default_model = settings.anthropic_model
        self.client = client or anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key, timeout=120.0)
        self.prompt_builder = RAGPromptBuilder()

    def _model(self, requested: Optional[str]) -> str:
        # Requests and configs written for Ollama pass names like "llama3.2:1b";
        # anything that isn't a Claude model id falls back to the configured one.
        return requested if requested and requested.startswith("claude-") else self.default_model

    def get_langchain_model(self, model: Optional[str] = None, temperature: float = 0.0) -> ClaudeChatModel:
        # `temperature` is accepted for interface compatibility. Current Claude
        # models reject non-default sampling parameters, so it is not sent.
        return ClaudeChatModel(self.client, self._model(model))

    async def health_check(self) -> Dict[str, Any]:
        try:
            info = await self.client.models.retrieve(self.default_model)
            return {"status": "healthy", "message": "Claude API reachable", "version": info.id}
        except anthropic.AuthenticationError as e:
            raise ClaudeException(f"Claude API key rejected: {e}") from e
        except anthropic.APIConnectionError as e:
            raise ClaudeException(f"Cannot reach the Claude API: {e}") from e
        except anthropic.APIError as e:
            raise ClaudeException(f"Claude health check failed: {e}") from e

    async def generate_rag_answer(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        model: Optional[str] = None,
        use_structured_output: bool = False,
    ) -> Dict[str, Any]:
        prompt = self.prompt_builder.create_rag_prompt(query, chunks)
        try:
            response = await self.client.messages.create(
                model=self._model(model),
                max_tokens=4096,
                messages=[{"role": "user", "content": prompt}],
            )
        except anthropic.APIError as e:
            raise ClaudeException(f"Failed to generate RAG answer: {e}") from e
        _check_stop(response)
        return {
            "answer": _text_of(response),
            "sources": sources_from_chunks(chunks),
            "confidence": "medium",
            "citations": [c.get("arxiv_id") for c in chunks if c.get("arxiv_id")][:5],
        }

    async def generate_rag_answer_stream(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        model: Optional[str] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Yield Ollama-shaped chunks ({"response": text} … {"done": True})."""
        prompt = self.prompt_builder.create_rag_prompt(query, chunks)
        try:
            async with self.client.messages.stream(
                model=self._model(model),
                max_tokens=4096,
                messages=[{"role": "user", "content": prompt}],
            ) as stream:
                async for text in stream.text_stream:
                    yield {"response": text, "done": False}
                final = await stream.get_final_message()
                _check_stop(final)
        except anthropic.APIError as e:
            raise ClaudeException(f"Failed to stream RAG answer: {e}") from e
        yield {"response": "", "done": True}


def sources_from_chunks(chunks: List[Dict[str, Any]]) -> List[str]:
    """Human-readable, de-duplicated source labels: "Title — Section"."""
    seen, out = set(), []
    for c in chunks:
        title = c.get("title") or c.get("arxiv_id") or "Untitled document"
        section = c.get("section_title") or c.get("section_name")
        label = f"{title} — {section}" if section else title
        if label not in seen:
            seen.add(label)
            out.append(label)
    return out
