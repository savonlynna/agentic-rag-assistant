"""Ingest company documents (PDF, Markdown, plain text) into the hybrid index.

Upstream indexed arXiv papers through ``HybridIndexer.index_paper``, whose
section filter is tuned for papers (it drops short headings such as "FAQ" and
anything that looks like author metadata). Company documents are chunked here
per section instead, so every chunk keeps the heading it came from and
citations can say *which part* of a policy was used.

Index compatibility: chunks are written to the same OpenSearch index and field
names as upstream (the document id lives in the ``arxiv_id`` keyword field), so
the existing BM25 / hybrid search code works unchanged.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.services.indexing.text_chunker import TextChunker

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".markdown", ".txt"}
_HEADING = re.compile(r"^(#{1,3})\s+(.+?)\s*#*\s*$")


@dataclass
class ParsedDocument:
    title: str
    sections: List[Tuple[str, str]]  # (heading, text); heading may be ""

    @property
    def full_text(self) -> str:
        return "\n\n".join(t for _, t in self.sections)


def make_doc_id(filename: str, content: bytes) -> str:
    """Stable id: readable slug + content hash, so re-uploading the same file replaces it."""
    stem = Path(filename).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "-", stem).strip("-")[:48] or "document"
    return f"{slug}-{hashlib.sha256(content).hexdigest()[:8]}"


def parse_markdown(text: str, fallback_title: str) -> ParsedDocument:
    """Split Markdown on #, ## and ### headings. The first H1 becomes the title."""
    title: Optional[str] = None
    sections: List[Tuple[str, str]] = []
    heading, buf = "", []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            sections.append((heading, body))

    for line in text.splitlines():
        m = _HEADING.match(line)
        if m:
            level, name = len(m.group(1)), m.group(2).strip()
            if level == 1 and title is None:
                title = name
                # Text under the H1 before any H2 is an intro section.
                flush()
                heading, buf = "", []
                continue
            flush()
            heading, buf = name, []
        else:
            buf.append(line)
    flush()
    return ParsedDocument(title=title or fallback_title, sections=sections)


def parse_text(text: str, fallback_title: str) -> ParsedDocument:
    body = text.strip()
    return ParsedDocument(title=fallback_title, sections=[("", body)] if body else [])


def title_from_filename(filename: str) -> str:
    return re.sub(r"[_\-]+", " ", Path(filename).stem).strip().capitalize() or "Untitled document"


class DocumentIngestor:
    """Parse → chunk per section → embed (optional) → index."""

    def __init__(self, opensearch_client, embeddings_client, pdf_parser=None, chunker: Optional[TextChunker] = None):
        self.opensearch = opensearch_client
        self.embeddings = embeddings_client
        self.pdf_parser = pdf_parser
        self.chunker = chunker or TextChunker(chunk_size=350, overlap_size=60, min_chunk_size=40)

    async def parse(self, path: Path, filename: str) -> ParsedDocument:
        ext = Path(filename).suffix.lower()
        fallback = title_from_filename(filename)
        if ext in (".md", ".markdown"):
            return parse_markdown(path.read_text(encoding="utf-8", errors="replace"), fallback)
        if ext == ".txt":
            return parse_text(path.read_text(encoding="utf-8", errors="replace"), fallback)
        if ext == ".pdf":
            if self.pdf_parser is None:
                raise ValueError("PDF parsing is not available on this server")
            content = await self.pdf_parser.parse_pdf(path)
            sections = [(s.title or "", s.content) for s in (content.sections or []) if s.content.strip()]
            if not sections and content.raw_text.strip():
                sections = [("", content.raw_text)]
            return ParsedDocument(title=fallback, sections=sections)
        raise ValueError(f"Unsupported file type '{ext}'. Upload PDF, Markdown or TXT.")

    def chunk(self, doc: ParsedDocument, doc_id: str) -> List[Dict[str, Any]]:
        """One or more chunks per section, each tagged with its section heading."""
        out: List[Dict[str, Any]] = []
        for heading, text in doc.sections:
            for c in self.chunker.chunk_text(text, doc_id, doc_id):
                out.append(
                    {
                        "chunk_text": c.text,
                        "section_title": heading,
                        "chunk_word_count": c.metadata.word_count,
                        "start_char": c.metadata.start_char,
                        "end_char": c.metadata.end_char,
                    }
                )
        for i, c in enumerate(out):
            c["chunk_index"] = i
        return out

    async def ingest(self, path: Path, filename: str, collection: str = "general") -> Dict[str, Any]:
        content = path.read_bytes()
        doc_id = make_doc_id(filename, content)
        doc = await self.parse(path, filename)
        chunks = self.chunk(doc, doc_id)
        if not chunks:
            raise ValueError("No readable text found in this file")

        # Embeddings are optional: without a Jina key the document is still
        # searchable with BM25; it just isn't part of vector search.
        vectors: Optional[List[List[float]]] = None
        try:
            vectors = await self.embeddings.embed_passages(texts=[c["chunk_text"] for c in chunks], batch_size=50)
            if len(vectors) != len(chunks):
                logger.warning("Embedding count mismatch; indexing without vectors")
                vectors = None
        except Exception as e:
            logger.warning(f"Embeddings unavailable ({e}); indexing {doc_id} for BM25 only")

        summary = " ".join(doc.full_text.split()[:60])
        now = datetime.now(timezone.utc).isoformat()
        self.opensearch.delete_paper_chunks(doc_id)  # re-upload replaces

        actions = []
        for i, c in enumerate(chunks):
            source = {
                **c,
                "arxiv_id": doc_id,
                "paper_id": doc_id,
                "title": doc.title,
                "authors": "",
                "abstract": summary,
                "categories": [collection],
                "published_date": now,
                "embedding_model": "jina-embeddings-v3" if vectors else "none",
            }
            if vectors:
                source["embedding"] = vectors[i]
            actions.append({"_index": self.opensearch.index_name, "_source": source})

        from opensearchpy import helpers

        success, failed = helpers.bulk(self.opensearch.client, actions, refresh=True)
        logger.info(f"Indexed {doc_id}: {success} chunks, {len(failed) if isinstance(failed, list) else failed} failed")
        return {
            "doc_id": doc_id,
            "title": doc.title,
            "collection": collection,
            "sections": len(doc.sections),
            "chunks_indexed": success,
            "vector_search": bool(vectors),
        }

    def list_documents(self, size: int = 200) -> List[Dict[str, Any]]:
        body = {
            "size": 0,
            "aggs": {
                "docs": {
                    "terms": {"field": "arxiv_id", "size": size},
                    "aggs": {"meta": {"top_hits": {"size": 1, "_source": ["title", "categories", "published_date"]}}},
                }
            },
        }
        res = self.opensearch.client.search(index=self.opensearch.index_name, body=body)
        out = []
        for b in res["aggregations"]["docs"]["buckets"]:
            src = b["meta"]["hits"]["hits"][0]["_source"]
            out.append(
                {
                    "doc_id": b["key"],
                    "title": src.get("title", b["key"]),
                    "collection": (src.get("categories") or ["general"])[0],
                    "chunks": b["doc_count"],
                    "indexed_at": src.get("published_date"),
                }
            )
        return out
