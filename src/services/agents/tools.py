import logging
from contextvars import ContextVar
from typing import Any, Dict, List, Tuple

from langchain_core.documents import Document
from langchain_core.tools import tool

from src.services.embeddings.jina_client import JinaEmbeddingsClient
from src.services.opensearch.client import OpenSearchClient

logger = logging.getLogger(__name__)

# Per-request search scope ({"categories": [...], "top_k": n}). The tool is built
# once with the graph, so request options travel through this ContextVar, which
# asyncio copies into the tasks LangGraph starts for the tool call.
search_scope: ContextVar[Dict[str, Any]] = ContextVar("search_scope", default={})


def format_context(documents: List[Document]) -> str:
    """Render retrieved chunks as numbered excerpts the LLM can cite as [n]."""
    blocks = []
    for doc in documents:
        m = doc.metadata
        heading = m["title"] + (f" — {m['section']}" if m.get("section") else "")
        blocks.append(f"[{m['ref']}] {heading}\n{doc.page_content}")
    return "\n\n".join(blocks)


def create_retriever_tool(
    opensearch_client: OpenSearchClient,
    embeddings_client: JinaEmbeddingsClient,
    top_k: int = 3,
    use_hybrid: bool = True,
):
    """Create the knowledge-base retriever tool.

    The tool returns ``(content, artifact)``: ``content`` is the numbered
    excerpt text the LLM reads; ``artifact`` is the list of Documents with
    metadata, which the grading node turns into citations for the API response.

    :param opensearch_client: Existing OpenSearch service
    :param embeddings_client: Existing Jina embeddings service (optional key)
    :param top_k: Number of chunks to retrieve
    :param use_hybrid: Use hybrid search (BM25 + vector) when embeddings work
    """

    @tool(response_format="content_and_artifact")
    async def retrieve_documents(query: str) -> Tuple[str, List[Document]]:
        """Search the company knowledge base (policies, handbook, product docs, FAQs).

        :param query: What to look for
        :returns: Numbered excerpts with their source documents
        """
        logger.info(f"Retrieving documents for query: {query[:100]}...")

        # Hybrid search needs a query embedding. Without a Jina key (or if the
        # embedding call fails) fall back to BM25 instead of failing the request.
        query_embedding = None
        hybrid = use_hybrid
        if use_hybrid:
            try:
                query_embedding = await embeddings_client.embed_query(query)
            except Exception as e:
                logger.warning(f"Embedding failed, falling back to BM25: {e}")
                hybrid = False

        scope = search_scope.get()
        search_results = opensearch_client.search_unified(
            query=query,
            query_embedding=query_embedding,
            size=scope.get("top_k") or top_k,
            categories=scope.get("categories") or None,
            use_hybrid=hybrid,
        )

        documents = []
        for ref, hit in enumerate(search_results.get("hits", []), start=1):
            documents.append(
                Document(
                    page_content=hit["chunk_text"],
                    metadata={
                        "ref": ref,
                        "doc_id": hit["arxiv_id"],  # legacy field name, holds our document id
                        "title": hit.get("title", "") or hit["arxiv_id"],
                        "section": hit.get("section_name", "") or hit.get("section_title", "") or "",
                        "score": hit.get("score", 0.0),
                        "search_mode": "hybrid" if hybrid else "bm25",
                    },
                )
            )

        logger.info(f"Retrieved {len(documents)} excerpts ({'hybrid' if hybrid else 'bm25'})")
        content = format_context(documents) if documents else "No matching documents found."
        return content, documents

    return retrieve_documents
