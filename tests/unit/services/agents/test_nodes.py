"""Tests for agentic RAG node functions using Runtime[Context] pattern."""

import pytest
from unittest.mock import AsyncMock, Mock
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.runtime import Runtime

from src.services.agents.nodes import (
    ainvoke_retrieve_step,
    ainvoke_grade_documents_step,
    ainvoke_rewrite_query_step,
    ainvoke_generate_answer_step,
    ainvoke_out_of_scope_step,
    continue_after_guardrail,
)
from src.services.agents.nodes.utils import get_latest_query, get_latest_context
from src.services.agents.models import GuardrailScoring, GradeDocuments
from src.services.agents.nodes.rewrite_query_node import QueryRewriteOutput
from tests.unit.services.agents.conftest import make_llm
from src.services.agents.state import AgentState


class TestGuardrailNode:
    """Tests for guardrail validation node."""

    def test_continue_after_guardrail_pass(self, test_context):
        """Test routing decision after guardrail pass."""
        state: AgentState = {
            "messages": [],
            "retrieval_attempts": 0,
            "guardrail_result": GuardrailScoring(score=75, reason="Pass"),
        }
        runtime = Mock(spec=Runtime)
        runtime.context = test_context

        result = continue_after_guardrail(state, runtime)

        assert result == "continue"

    def test_continue_after_guardrail_fail(self, test_context):
        """Test routing decision after guardrail fail."""
        state: AgentState = {
            "messages": [],
            "retrieval_attempts": 0,
            "guardrail_result": GuardrailScoring(score=30, reason="Fail"),
        }
        runtime = Mock(spec=Runtime)
        runtime.context = test_context

        result = continue_after_guardrail(state, runtime)

        assert result == "out_of_scope"


class TestRetrieveNode:
    """Tests for document retrieval node."""

    @pytest.mark.asyncio
    async def test_retrieve_creates_tool_call(self, test_context, sample_human_message):
        """Test retrieve node creates tool call."""
        state: AgentState = {
            "messages": [sample_human_message],
            "retrieval_attempts": 0,
        }
        runtime = Mock(spec=Runtime)
        runtime.context = test_context

        result = await ainvoke_retrieve_step(state, runtime)

        assert "retrieval_attempts" in result
        assert result["retrieval_attempts"] == 1
        assert "messages" in result
        assert isinstance(result["messages"][0], AIMessage)
        assert len(result["messages"][0].tool_calls) > 0
        assert result["messages"][0].tool_calls[0]["name"] == "retrieve_documents"

    @pytest.mark.asyncio
    async def test_retrieve_max_attempts_reached(self, test_context, sample_human_message):
        """Test retrieve node when max attempts reached."""
        state: AgentState = {
            "messages": [sample_human_message],
            "retrieval_attempts": 2,  # Already at max
        }
        runtime = Mock(spec=Runtime)
        runtime.context = test_context

        result = await ainvoke_retrieve_step(state, runtime)

        assert "messages" in result
        assert isinstance(result["messages"][0], AIMessage)
        # Check that message indicates failure to find papers
        content_lower = result["messages"][0].content.lower()
        assert "apologize" in content_lower or "unable" in content_lower or "couldn't find" in content_lower


class TestGradeDocumentsNode:
    """Tests for document grading node."""

    @pytest.mark.asyncio
    async def test_grade_documents_relevant(self, test_context, sample_human_message, sample_tool_message):
        """Relevant excerpts route to generation and become citations."""
        test_context.ollama_client.get_langchain_model = Mock(
            return_value=make_llm(structured=GradeDocuments(binary_score="yes", reasoning="Covers refund timing"))
        )
        state: AgentState = {"messages": [sample_human_message, sample_tool_message], "retrieval_attempts": 1}
        runtime = Mock(spec=Runtime)
        runtime.context = test_context

        result = await ainvoke_grade_documents_step(state, runtime)

        assert result["routing_decision"] == "generate_answer"
        assert result["grading_results"][0].is_relevant is True
        sources = result["relevant_sources"]
        assert [s.ref for s in sources] == [1, 2]
        assert sources[1].title == "Refund Policy"
        assert sources[1].section == "Processing time"
        assert sources[0].doc_id == "refund-policy-1a2b3c4d"

    @pytest.mark.asyncio
    async def test_grade_documents_not_relevant(self, test_context, sample_human_message, sample_tool_message):
        """Irrelevant excerpts route to query rewriting and produce no citations."""
        test_context.ollama_client.get_langchain_model = Mock(
            return_value=make_llm(structured=GradeDocuments(binary_score="no", reasoning="Off topic"))
        )
        state: AgentState = {"messages": [sample_human_message, sample_tool_message], "retrieval_attempts": 1}
        runtime = Mock(spec=Runtime)
        runtime.context = test_context

        result = await ainvoke_grade_documents_step(state, runtime)

        assert result["routing_decision"] == "rewrite_query"
        assert "relevant_sources" not in result


class TestRewriteQueryNode:
    """Tests for query rewriting node."""

    @pytest.mark.asyncio
    async def test_rewrite_query_success(self, test_context, sample_human_message):
        """The rewritten query replaces the question for the next retrieval."""
        test_context.ollama_client.get_langchain_model = Mock(
            return_value=make_llm(
                structured=QueryRewriteOutput(rewritten_query="refund processing time policy", reasoning="Use policy terms")
            )
        )
        state: AgentState = {"messages": [sample_human_message], "retrieval_attempts": 1}
        runtime = Mock(spec=Runtime)
        runtime.context = test_context

        result = await ainvoke_rewrite_query_step(state, runtime)

        assert isinstance(result["messages"][0], HumanMessage)
        assert result["rewritten_query"] == "refund processing time policy"
        assert result["messages"][0].content == "refund processing time policy"

    @pytest.mark.asyncio
    async def test_rewrite_query_fallback_on_llm_error(self, test_context, sample_human_message):
        """If the LLM fails, the node still returns an expanded query instead of crashing."""
        broken = make_llm()
        broken.with_structured_output.return_value.ainvoke = AsyncMock(side_effect=RuntimeError("down"))
        test_context.ollama_client.get_langchain_model = Mock(return_value=broken)
        state: AgentState = {"messages": [sample_human_message], "retrieval_attempts": 1}
        runtime = Mock(spec=Runtime)
        runtime.context = test_context

        result = await ainvoke_rewrite_query_step(state, runtime)

        assert result["rewritten_query"].startswith("How long do refunds take?")


class TestGenerateAnswerNode:
    """Tests for answer generation node."""

    @pytest.mark.asyncio
    async def test_generate_answer_success(self, test_context, sample_human_message, sample_tool_message):
        """The answer prompt contains the numbered excerpts and the LLM text is returned."""
        llm = make_llm("Refunds are issued within 5 business days [2].")
        test_context.ollama_client.get_langchain_model = Mock(return_value=llm)
        state: AgentState = {"messages": [sample_human_message, sample_tool_message], "retrieval_attempts": 1}
        runtime = Mock(spec=Runtime)
        runtime.context = test_context

        result = await ainvoke_generate_answer_step(state, runtime)

        assert isinstance(result["messages"][0], AIMessage)
        assert result["messages"][0].content == "Refunds are issued within 5 business days [2]."
        prompt = llm.ainvoke.call_args.args[0]
        assert "[2] Refund Policy — Processing time" in prompt
        assert "How long do refunds take?" in prompt


class TestOutOfScopeNode:
    """Tests for out-of-scope handling node."""

    @pytest.mark.asyncio
    async def test_out_of_scope_response(self, test_context, sample_human_message):
        """Out-of-scope questions get the knowledge-base message with example questions."""
        state: AgentState = {"messages": [sample_human_message], "retrieval_attempts": 0}
        runtime = Mock(spec=Runtime)
        runtime.context = test_context

        result = await ainvoke_out_of_scope_step(state, runtime)

        assert isinstance(result["messages"][0], AIMessage)
        assert "knowledge base" in result["messages"][0].content


class TestNodeUtils:
    """Tests for node utility functions."""

    def test_get_latest_query(self, sample_human_message, sample_ai_message):
        """Test extracting latest query from messages."""
        messages = [sample_human_message, sample_ai_message]
        query = get_latest_query(messages)

        assert query == "How long do refunds take?"

    def test_get_latest_query_with_multiple_human_messages(self):
        """Test extracting latest query with multiple human messages."""
        messages = [
            HumanMessage(content="First query"),
            AIMessage(content="First response"),
            HumanMessage(content="Second query"),
        ]
        query = get_latest_query(messages)

        assert query == "Second query"

    def test_get_latest_context(self, sample_tool_message):
        """Test extracting tool message context."""
        messages = [HumanMessage(content="Query"), sample_tool_message]
        context = get_latest_context(messages)

        assert context is not None
        assert "[1] Refund Policy — Eligibility" in context

    def test_get_latest_context_no_tool_messages(self, sample_human_message):
        """Test extracting context when no tool messages exist."""
        messages = [sample_human_message]
        context = get_latest_context(messages)

        assert context == ""
