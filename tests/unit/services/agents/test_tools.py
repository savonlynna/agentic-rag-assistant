"""Tests for the knowledge-base retriever tool."""

from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.documents import Document
from langchain_core.messages import ToolMessage

from src.services.agents.tools import create_retriever_tool, format_context


def _call(query: str) -> dict:
    """Invoke like LangGraph's ToolNode does, so the artifact is returned too."""
    return {"name": "retrieve_documents", "args": {"query": query}, "id": "call_1", "type": "tool_call"}


@pytest.mark.asyncio
async def test_tool_returns_numbered_excerpts_and_artifact(mock_opensearch_client, mock_jina_embeddings_client):
    tool = create_retriever_tool(mock_opensearch_client, mock_jina_embeddings_client, top_k=2, use_hybrid=True)
    assert tool.name == "retrieve_documents"
    assert "knowledge base" in tool.description

    msg = await tool.ainvoke(_call("refund time"))

    assert isinstance(msg, ToolMessage)
    assert msg.content.startswith("[1] Refund Policy — Eligibility\nUnused items")
    assert "[2] Refund Policy — Processing time" in msg.content
    docs = msg.artifact
    assert all(isinstance(d, Document) for d in docs)
    assert [d.metadata["ref"] for d in docs] == [1, 2]
    assert docs[0].metadata["doc_id"] == "refund-policy-1a2b3c4d"
    assert docs[0].metadata["search_mode"] == "hybrid"

    mock_jina_embeddings_client.embed_query.assert_awaited_once_with("refund time")
    kwargs = mock_opensearch_client.search_unified.call_args.kwargs
    assert kwargs["size"] == 2 and kwargs["use_hybrid"] is True and kwargs["query"] == "refund time"


@pytest.mark.asyncio
async def test_tool_falls_back_to_bm25_when_embeddings_fail(mock_opensearch_client, mock_jina_embeddings_client):
    mock_jina_embeddings_client.embed_query = AsyncMock(side_effect=RuntimeError("no JINA_API_KEY"))
    tool = create_retriever_tool(mock_opensearch_client, mock_jina_embeddings_client, use_hybrid=True)

    msg = await tool.ainvoke(_call("refund"))

    kwargs = mock_opensearch_client.search_unified.call_args.kwargs
    assert kwargs["use_hybrid"] is False and kwargs["query_embedding"] is None
    assert msg.artifact[0].metadata["search_mode"] == "bm25"


@pytest.mark.asyncio
async def test_tool_with_no_results(mock_opensearch_client, mock_jina_embeddings_client):
    mock_opensearch_client.search_unified = Mock(return_value={"hits": []})
    tool = create_retriever_tool(mock_opensearch_client, mock_jina_embeddings_client)

    msg = await tool.ainvoke(_call("nothing"))

    assert msg.content == "No matching documents found."
    assert msg.artifact == []


def test_format_context_without_section():
    docs = [Document(page_content="Body", metadata={"ref": 1, "title": "Handbook", "section": ""})]
    assert format_context(docs) == "[1] Handbook\nBody"
