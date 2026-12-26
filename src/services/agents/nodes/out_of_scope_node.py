import logging
from typing import Dict, List

from langchain_core.messages import AIMessage

from ..prompts import OUT_OF_SCOPE_MESSAGE
from langgraph.runtime import Runtime

from ..context import Context
from ..state import AgentState
from .utils import get_latest_query

logger = logging.getLogger(__name__)


async def ainvoke_out_of_scope_step(
    state: AgentState,
    runtime: Runtime[Context],
) -> Dict[str, List[AIMessage]]:
    """Handle out-of-scope queries with a helpful message.

    This node responds to queries that are outside the domain of
    the company knowledge base with a short message and example questions.

    :param state: Current agent state
    :param runtime: Runtime context (not used in this node)
    :returns: Dictionary with messages containing the out-of-scope response
    """
    logger.info("NODE: out_of_scope")

    question = get_latest_query(state["messages"])

    response_text = OUT_OF_SCOPE_MESSAGE

    logger.info("Responding with out-of-scope message")

    return {"messages": [AIMessage(content=response_text)]}
