"""Shared fixtures for the agent tests.

Upstream's agent tests referenced these fixtures but the conftest was never
committed, so 22 tests errored at setup. The LLM mock follows the interface the
nodes actually call: ``get_langchain_model(...)`` → ``.ainvoke()`` and
``.with_structured_output(Model).ainvoke()``.
"""

from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.services.agents.context import Context

HITS = [
    {
        "arxiv_id": "refund-policy-1a2b3c4d",
        "title": "Refund Policy",
        "section_title": "Eligibility",
        "chunk_text": "Unused items can be returned within 30 days of delivery for a full refund.",
        "score": 0.95,
    },
    {
        "arxiv_id": "refund-policy-1a2b3c4d",
        "title": "Refund Policy",
        "section_title": "Processing time",
        "chunk_text": "Refunds are issued to the original payment method within 5 business days.",
        "score": 0.81,
    },
]


@pytest.fixture
def search_hits():
    return [dict(h) for h in HITS]


@pytest.fixture
def mock_opensearch_client(search_hits):
    client = Mock()
    client.search_unified = Mock(return_value={"total": len(search_hits), "hits": search_hits})
    return client


@pytest.fixture
def mock_jina_embeddings_client():
    client = Mock()
    client.embed_query = AsyncMock(return_value=[0.1] * 1024)
    client.embed_passages = AsyncMock(side_effect=lambda texts, batch_size=50: [[0.1] * 1024 for _ in texts])
    return client


def make_llm(text: str = "", structured=None):
    """Fake chat model: plain ``ainvoke`` returns ``text``, structured returns ``structured``."""
    llm = Mock()
    llm.ainvoke = AsyncMock(return_value=AIMessage(content=text))
    structured_llm = Mock()
    structured_llm.ainvoke = AsyncMock(return_value=structured)
    llm.with_structured_output = Mock(return_value=structured_llm)
    return llm


@pytest.fixture
def mock_ollama_client():
    client = Mock()
    client.get_langchain_model = Mock(return_value=make_llm("Default answer."))
    return client


@pytest.fixture
def test_context(mock_ollama_client, mock_opensearch_client, mock_jina_embeddings_client):
    return Context(
        ollama_client=mock_ollama_client,
        opensearch_client=mock_opensearch_client,
        embeddings_client=mock_jina_embeddings_client,
        langfuse_tracer=None,
        trace=None,
        langfuse_enabled=False,
        model_name="claude-haiku-5-5",
        temperature=0.0,
        top_k=3,
        max_retrieval_attempts=2,
        guardrail_threshold=60,
    )


@pytest.fixture
def sample_human_message():
    return HumanMessage(content="How long do refunds take?")


@pytest.fixture
def sample_ai_message():
    return AIMessage(content="Refunds take up to 5 business days [2].")


@pytest.fixture
def sample_tool_message():
    docs = [
        Document(
            page_content=h["chunk_text"],
            metadata={"ref": i, "doc_id": h["arxiv_id"], "title": h["title"], "section": h["section_title"], "score": h["score"]},
        )
        for i, h in enumerate(HITS, start=1)
    ]
    content = "\n\n".join(f"[{d.metadata['ref']}] {d.metadata['title']} — {d.metadata['section']}\n{d.page_content}" for d in docs)
    return ToolMessage(content=content, artifact=docs, name="retrieve_documents", tool_call_id="retrieve_1")
