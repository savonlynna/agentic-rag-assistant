"""Runs the real LangGraph workflow end to end with a scripted fake LLM.

Proves the pieces fit: guardrail → retrieve → tool → grade → generate, and
that the cited excerpts come back in the service result (upstream always
returned an empty source list).
"""

from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage

from src.services.agents.agentic_rag import AgenticRAGService
from src.services.agents.config import GraphConfig
from src.services.agents.models import GradeDocuments, GuardrailScoring


class ScriptedLLM:
    """Returns a fixed object per structured-output schema, and fixed answer text."""

    def __init__(self, by_schema, answer):
        self.by_schema = by_schema
        self.answer = answer
        self.prompts = []

    def with_structured_output(self, schema):
        llm = Mock()
        llm.ainvoke = AsyncMock(return_value=self.by_schema[schema])
        return llm

    async def ainvoke(self, prompt):
        self.prompts.append(prompt)
        return AIMessage(content=self.answer)


def _service(llm, opensearch, embeddings):
    llm_client = Mock()
    llm_client.get_langchain_model = Mock(return_value=llm)
    return AgenticRAGService(
        opensearch_client=opensearch,
        ollama_client=llm_client,
        embeddings_client=embeddings,
        langfuse_tracer=None,
        graph_config=GraphConfig(model="claude-haiku-5-5", top_k=2),
    )


@pytest.mark.asyncio
async def test_in_scope_question_returns_cited_answer(mock_opensearch_client, mock_jina_embeddings_client):
    llm = ScriptedLLM(
        {
            GuardrailScoring: GuardrailScoring(score=92, reason="Refund policy question"),
            GradeDocuments: GradeDocuments(binary_score="yes", reasoning="Covers refund timing"),
        },
        answer="Refunds are issued within 5 business days [2].",
    )
    service = _service(llm, mock_opensearch_client, mock_jina_embeddings_client)

    result = await service.ask(query="How long do refunds take?")

    assert result["answer"] == "Refunds are issued within 5 business days [2]."
    assert [s["ref"] for s in result["sources"]] == [1, 2]
    assert result["sources"][1]["section"] == "Processing time"
    assert result["retrieval_attempts"] == 1
    # The answer prompt contained the numbered excerpts.
    assert "[2] Refund Policy — Processing time" in llm.prompts[-1]


@pytest.mark.asyncio
async def test_out_of_scope_question_skips_retrieval(mock_opensearch_client, mock_jina_embeddings_client):
    llm = ScriptedLLM({GuardrailScoring: GuardrailScoring(score=5, reason="Weather question")}, answer="unused")
    service = _service(llm, mock_opensearch_client, mock_jina_embeddings_client)

    result = await service.ask(query="What's the weather in Paris?")

    assert "knowledge base" in result["answer"]
    assert result["sources"] == []
    mock_opensearch_client.search_unified.assert_not_called()


@pytest.mark.asyncio
async def test_collections_and_top_k_reach_the_search(mock_opensearch_client, mock_jina_embeddings_client):
    llm = ScriptedLLM(
        {
            GuardrailScoring: GuardrailScoring(score=90, reason="HR question"),
            GradeDocuments: GradeDocuments(binary_score="yes", reasoning="Relevant"),
        },
        answer="New employees get 20 days [1].",
    )
    service = _service(llm, mock_opensearch_client, mock_jina_embeddings_client)

    await service.ask(query="How many vacation days?", categories=["HR"], top_k=4)

    kwargs = mock_opensearch_client.search_unified.call_args.kwargs
    assert kwargs["categories"] == ["hr"]
    assert kwargs["size"] == 4

    # The scope is reset after the request: the next one searches everything.
    await service.ask(query="How many vacation days?")
    kwargs = mock_opensearch_client.search_unified.call_args.kwargs
    assert kwargs["categories"] is None
    assert kwargs["size"] == 2
