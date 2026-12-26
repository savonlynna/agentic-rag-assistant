"""API tests for document upload/list/delete, /info and the web UI mount."""

from unittest.mock import patch

import pytest

POLICY = b"# Refund Policy\n\n## Eligibility\nUnused items can be returned within 30 days.\n\n## FAQ\nGifts: store credit.\n"


@pytest.mark.anyio
async def test_upload_markdown_indexes_sections(client):
    with patch("opensearchpy.helpers.bulk", return_value=(2, [])) as bulk:
        r = await client.post(
            "/api/v1/documents",
            files={"file": ("refund-policy.md", POLICY, "text/markdown")},
            data={"collection": "Support"},
        )
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["title"] == "Refund Policy"
    assert body["collection"] == "support"
    assert body["chunks_indexed"] == 2
    assert body["vector_search"] is False  # embeddings mocked as unavailable → BM25 only
    sections = [a["_source"]["section_title"] for a in bulk.call_args.args[1]]
    assert sections == ["Eligibility", "FAQ"]


@pytest.mark.anyio
async def test_upload_rejects_unsupported_type(client):
    r = await client.post("/api/v1/documents", files={"file": ("sheet.xlsx", b"x", "application/octet-stream")})
    assert r.status_code == 415
    assert "Unsupported" in r.json()["detail"]


@pytest.mark.anyio
async def test_upload_rejects_empty_file(client):
    r = await client.post("/api/v1/documents", files={"file": ("empty.txt", b"   ", "text/plain")})
    assert r.status_code == 422


@pytest.mark.anyio
async def test_upload_rejects_oversized_file(client):
    big = b"a " * (21 * 1024 * 1024 // 2)
    r = await client.post("/api/v1/documents", files={"file": ("big.txt", big, "text/plain")})
    assert r.status_code == 413


@pytest.mark.anyio
async def test_list_documents(client):
    from src.main import app

    app.state.opensearch_client.index_name = "kb-chunks"
    app.state.opensearch_client.client.search.return_value = {
        "aggregations": {"docs": {"buckets": [{
            "key": "refund-policy-1a2b3c4d", "doc_count": 2,
            "meta": {"hits": {"hits": [{"_source": {"title": "Refund Policy", "categories": ["support"]}}]}},
        }]}}
    }
    r = await client.get("/api/v1/documents")
    assert r.status_code == 200
    assert r.json()["documents"] == [{
        "doc_id": "refund-policy-1a2b3c4d", "title": "Refund Policy", "collection": "support",
        "chunks": 2, "indexed_at": None,
    }]


@pytest.mark.anyio
async def test_delete_document(client):
    from src.main import app

    app.state.opensearch_client.delete_paper_chunks.return_value = True
    r = await client.delete("/api/v1/documents/refund-policy-1a2b3c4d")
    assert r.status_code == 200
    app.state.opensearch_client.delete_paper_chunks.assert_called_with("refund-policy-1a2b3c4d")


@pytest.mark.anyio
async def test_info_and_web_ui(client):
    info = (await client.get("/api/v1/info")).json()
    assert set(info) == {"company", "llm_provider", "model"}
    page = await client.get("/")
    assert page.status_code == 200
    assert "Ask anything that's in your documents." in page.text
    assert (await client.get("/app.js")).status_code == 200
