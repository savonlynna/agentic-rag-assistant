from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient
from src.main import app


@pytest.fixture(scope="session")
def anyio_backend() -> str:
    """Async backend for testing."""
    return "asyncio"


@pytest.fixture
async def client():
    """HTTP client for API testing with every external service mocked.

    ``src.main`` imports the factory functions by name, so they are patched
    where ``main`` looks them up. (Upstream patched the factory modules, which
    had no effect: startup tried real Postgres/OpenSearch/Redis connections
    and hung on their timeouts.)
    """
    opensearch = MagicMock()
    opensearch.health_check.return_value = True
    opensearch.setup_indices.return_value = {"hybrid_index": False}
    opensearch.client.count.return_value = {"count": 0}

    llm = MagicMock()
    llm.health_check = AsyncMock(return_value={"status": "healthy", "message": "mocked LLM"})

    database = MagicMock()
    session = MagicMock()
    database.get_session.return_value.__enter__.return_value = session
    database.get_session.return_value.__exit__.return_value = None

    with (
        patch("src.main.make_database", return_value=database),
        patch("src.main.make_opensearch_client", return_value=opensearch),
        patch("src.main.make_arxiv_client", return_value=MagicMock()),
        patch("src.main.make_pdf_parser_service", return_value=MagicMock()),
        patch("src.main.make_embeddings_service", return_value=MagicMock()),
        patch("src.main.make_llm_client", return_value=llm),
        patch("src.main.make_langfuse_tracer", return_value=MagicMock(client=None)),
        patch("src.main.make_cache_client", return_value=None),
        patch("src.main.make_telegram_service", return_value=None),
    ):
        async with LifespanManager(app) as manager:
            async with AsyncClient(transport=ASGITransport(app=manager.app), base_url="http://test") as client:
                yield client
