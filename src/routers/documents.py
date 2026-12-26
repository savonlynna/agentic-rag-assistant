"""Knowledge-base document management: upload, list, delete."""

import logging
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from src.dependencies import EmbeddingsDep, OpenSearchDep, PDFParserDep, SettingsDep
from src.services.documents.ingest import SUPPORTED_EXTENSIONS, DocumentIngestor

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", status_code=201)
async def upload_document(
    settings: SettingsDep,
    opensearch: OpenSearchDep,
    embeddings: EmbeddingsDep,
    pdf_parser: PDFParserDep,
    file: UploadFile = File(..., description="PDF, Markdown or TXT file"),
    collection: str = Form("general", description="Group name, e.g. hr, support, product"),
):
    """Add a document to the knowledge base. Re-uploading the same file replaces it."""
    name = file.filename or "document.txt"
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(415, f"Unsupported file type '{ext}'. Upload PDF, Markdown or TXT.")

    data = await file.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File is larger than {settings.max_upload_mb} MB.")
    if not data.strip():
        raise HTTPException(422, "The file is empty.")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{ext}"
        path.write_bytes(data)
        ingestor = DocumentIngestor(opensearch, embeddings, pdf_parser)
        try:
            return await ingestor.ingest(path, name, collection=collection.strip().lower() or "general")
        except ValueError as e:
            raise HTTPException(422, str(e))
        except Exception as e:
            logger.exception("Document ingestion failed")
            raise HTTPException(500, f"Could not index the document: {e}")


@router.get("")
async def list_documents(opensearch: OpenSearchDep, embeddings: EmbeddingsDep):
    """Documents currently in the knowledge base, with chunk counts."""
    return {"documents": DocumentIngestor(opensearch, embeddings).list_documents()}


@router.delete("/{doc_id}")
async def delete_document(doc_id: str, opensearch: OpenSearchDep):
    """Remove a document and all its chunks."""
    if not opensearch.delete_paper_chunks(doc_id):
        raise HTTPException(500, "Could not delete the document.")
    return {"deleted": doc_id}
