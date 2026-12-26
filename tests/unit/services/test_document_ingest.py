"""Tests for company-document ingestion (OpenSearch and embeddings mocked)."""

from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import pytest

from src.services.documents.ingest import DocumentIngestor, make_doc_id, parse_markdown, title_from_filename

POLICY_MD = """# Refund Policy

Applies to all orders placed on our website.

## Eligibility
Unused items can be returned within 30 days of delivery.

## FAQ
Can I return a gift? Yes, with the gift receipt.
"""


def test_parse_markdown_sections_keep_short_headings():
    doc = parse_markdown(POLICY_MD, "fallback")
    assert doc.title == "Refund Policy"
    assert [h for h, _ in doc.sections] == ["", "Eligibility", "FAQ"]  # "FAQ" survives (upstream filter dropped it)
    assert doc.sections[2][1].startswith("Can I return a gift?")


def test_parse_markdown_without_h1_uses_fallback():
    doc = parse_markdown("## Only section\nText", "Fallback title")
    assert doc.title == "Fallback title"
    assert doc.sections == [("Only section", "Text")]


def test_doc_id_is_stable_and_content_based():
    a = make_doc_id("Refund Policy v2.md", b"same")
    assert a == make_doc_id("Refund Policy v2.md", b"same")
    assert a != make_doc_id("Refund Policy v2.md", b"changed")
    assert a.startswith("refund-policy-v2-")


def test_title_from_filename():
    assert title_from_filename("employee_handbook-2026.pdf") == "Employee handbook 2026"


def _ingestor(embed_side_effect=None):
    os_client = Mock()
    os_client.index_name = "kb-chunks"
    os_client.delete_paper_chunks = Mock(return_value=True)
    emb = Mock()
    emb.embed_passages = AsyncMock(
        side_effect=embed_side_effect or (lambda texts, batch_size=50: [[0.5] * 4 for _ in texts])
    )
    return DocumentIngestor(os_client, emb), os_client


@pytest.mark.asyncio
async def test_ingest_markdown_indexes_one_chunk_per_section(tmp_path: Path):
    f = tmp_path / "refund.md"
    f.write_text(POLICY_MD, encoding="utf-8")
    ingestor, os_client = _ingestor()

    with patch("opensearchpy.helpers.bulk", return_value=(3, [])) as bulk:
        res = await ingestor.ingest(f, "refund.md", collection="support")

    assert res["title"] == "Refund Policy" and res["chunks_indexed"] == 3 and res["vector_search"] is True
    os_client.delete_paper_chunks.assert_called_once_with(res["doc_id"])  # re-upload replaces
    actions = bulk.call_args.args[1]
    sources = [a["_source"] for a in actions]
    assert [s["section_title"] for s in sources] == ["", "Eligibility", "FAQ"]
    assert all(s["arxiv_id"] == res["doc_id"] and s["categories"] == ["support"] for s in sources)
    assert all(len(s["embedding"]) == 4 for s in sources)
    assert [s["chunk_index"] for s in sources] == [0, 1, 2]


@pytest.mark.asyncio
async def test_ingest_without_embeddings_is_bm25_only(tmp_path: Path):
    f = tmp_path / "notes.txt"
    f.write_text("Office hours are 9 to 5, Monday to Friday.", encoding="utf-8")
    ingestor, _ = _ingestor(embed_side_effect=RuntimeError("no JINA_API_KEY"))

    with patch("opensearchpy.helpers.bulk", return_value=(1, [])) as bulk:
        res = await ingestor.ingest(f, "notes.txt")

    assert res["vector_search"] is False
    src = bulk.call_args.args[1][0]["_source"]
    assert "embedding" not in src and src["embedding_model"] == "none"


@pytest.mark.asyncio
async def test_unsupported_and_empty_files(tmp_path: Path):
    ingestor, _ = _ingestor()
    bad = tmp_path / "sheet.xlsx"
    bad.write_bytes(b"x")
    with pytest.raises(ValueError, match="Unsupported"):
        await ingestor.ingest(bad, "sheet.xlsx")
    empty = tmp_path / "empty.md"
    empty.write_text("# Title only\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No readable text"):
        await ingestor.ingest(empty, "empty.md")
