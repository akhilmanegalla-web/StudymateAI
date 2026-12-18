"""Document lifecycle orchestration across filesystem, SQLite, and ChromaDB."""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from config.settings import Settings
from src.database import DatabaseManager
from src.embeddings import EmbeddingError, EmbeddingService
from src.pdf_processing import PDFProcessingError, extract_pdf_from_bytes
from src.text_chunking import chunk_document_pages
from src.vector_store import VectorStore, VectorStoreError

logger = logging.getLogger("studymate.document_manager")


@dataclass
class DocumentIngestResult:
    """Outcome of uploading and indexing a single PDF document."""

    document_id: str
    filename: str
    status: str  # 'processed', 'needs_ocr', 'duplicate', 'failed'
    message: str
    num_pages: int = 0
    readable_pages: int = 0
    chunk_count: int = 0
    is_duplicate: bool = False


def _sanitize_filename(filename: str) -> str:
    base = Path(filename).name
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return safe or "document.pdf"


class DocumentManager:
    """Coordinates PDF validation, chunking, embedding, and atomic deletion."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager,
        vector_store: VectorStore,
        embedding_service: EmbeddingService,
    ) -> None:
        self.settings = settings
        self.db = db
        self.vector_store = vector_store
        self.embedding_service = embedding_service

    def ingest_pdf(
        self,
        filename: str,
        data: bytes,
        progress_callback: Callable[[float, str], None] | None = None,
    ) -> DocumentIngestResult:
        """Validate, extract, chunk, embed, and persist an uploaded PDF."""

        def report(pct: float, msg: str) -> None:
            if progress_callback:
                progress_callback(pct, msg)

        report(0.10, f"Validating {filename}...")
        try:
            extraction = extract_pdf_from_bytes(
                filename, data, max_bytes=self.settings.max_upload_bytes
            )
        except PDFProcessingError as exc:
            return DocumentIngestResult(
                document_id="",
                filename=filename,
                status="failed",
                message=str(exc),
            )

        # Duplicate detection by SHA-256 hash
        existing = self.db.get_document_by_hash(extraction.file_hash)
        if existing:
            return DocumentIngestResult(
                document_id=existing["id"],
                filename=existing["filename"],
                status="duplicate",
                message=(
                    f"'{filename}' matches already uploaded document '{existing['filename']}' "
                    f"(Status: {existing['status']})."
                ),
                num_pages=int(existing.get("num_pages", 0)),
                readable_pages=int(existing.get("readable_pages", 0)),
                chunk_count=int(existing.get("chunk_count", 0)),
                is_duplicate=True,
            )

        document_id = str(uuid.uuid4())
        safe_name = _sanitize_filename(filename)
        stored_path = self.settings.upload_dir / f"{document_id}_{safe_name}"
        stored_path.parent.mkdir(parents=True, exist_ok=True)
        stored_path.write_bytes(data)

        page_dicts = [
            {
                "page_number": p.page_number,
                "text": p.text,
                "char_count": p.char_count,
                "is_empty": p.is_empty,
            }
            for p in extraction.pages
        ]

        # Handle scanned / unreadable PDFs gracefully
        if extraction.needs_ocr:
            self.db.save_document_record(
                document_id=document_id,
                filename=filename,
                file_hash=extraction.file_hash,
                file_size_bytes=extraction.file_size_bytes,
                file_path=str(stored_path),
                num_pages=extraction.num_pages,
                readable_pages=extraction.readable_pages,
                chunk_count=0,
                status="needs_ocr",
                error_message=extraction.warning_message,
                metadata=extraction.metadata,
                pages=page_dicts,
            )
            report(1.0, "OCR required for scanned PDF.")
            return DocumentIngestResult(
                document_id=document_id,
                filename=filename,
                status="needs_ocr",
                message=extraction.warning_message,
                num_pages=extraction.num_pages,
                readable_pages=extraction.readable_pages,
                chunk_count=0,
            )

        report(0.35, f"Chunking {extraction.readable_pages} readable page(s)...")
        chunks = chunk_document_pages(
            document_id=document_id,
            document_name=filename,
            pages=extraction.pages,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )

        if not chunks:
            msg = f"No indexable text chunks could be created from '{filename}'."
            self.db.save_document_record(
                document_id=document_id,
                filename=filename,
                file_hash=extraction.file_hash,
                file_size_bytes=extraction.file_size_bytes,
                file_path=str(stored_path),
                num_pages=extraction.num_pages,
                readable_pages=extraction.readable_pages,
                chunk_count=0,
                status="failed",
                error_message=msg,
                metadata=extraction.metadata,
                pages=page_dicts,
            )
            return DocumentIngestResult(
                document_id=document_id,
                filename=filename,
                status="failed",
                message=msg,
                num_pages=extraction.num_pages,
                readable_pages=extraction.readable_pages,
            )

        try:
            report(0.60, f"Generating embeddings for {len(chunks)} chunks...")
            embeddings = self.embedding_service.embed_documents([c.text for c in chunks])

            report(0.85, "Storing vectors in ChromaDB...")
            self.vector_store.add_chunks(chunks, embeddings)
        except (EmbeddingError, VectorStoreError) as exc:
            # Clean up partial state on failure
            try:
                self.vector_store.delete_document_chunks(document_id)
            except Exception:
                pass
            self.db.save_document_record(
                document_id=document_id,
                filename=filename,
                file_hash=extraction.file_hash,
                file_size_bytes=extraction.file_size_bytes,
                file_path=str(stored_path),
                num_pages=extraction.num_pages,
                readable_pages=extraction.readable_pages,
                chunk_count=0,
                status="failed",
                error_message=str(exc),
                metadata=extraction.metadata,
                pages=page_dicts,
            )
            return DocumentIngestResult(
                document_id=document_id,
                filename=filename,
                status="failed",
                message=str(exc),
                num_pages=extraction.num_pages,
                readable_pages=extraction.readable_pages,
            )

        self.db.save_document_record(
            document_id=document_id,
            filename=filename,
            file_hash=extraction.file_hash,
            file_size_bytes=extraction.file_size_bytes,
            file_path=str(stored_path),
            num_pages=extraction.num_pages,
            readable_pages=extraction.readable_pages,
            chunk_count=len(chunks),
            status="processed",
            error_message=extraction.warning_message,
            metadata=extraction.metadata,
            pages=page_dicts,
        )
        report(1.0, f"Successfully indexed '{filename}'!")

        status_msg = (
            f"Indexed '{filename}': {extraction.readable_pages}/{extraction.num_pages} pages, "
            f"{len(chunks)} chunks."
        )
        if extraction.warning_message:
            status_msg += f" Note: {extraction.warning_message}"

        return DocumentIngestResult(
            document_id=document_id,
            filename=filename,
            status="processed",
            message=status_msg,
            num_pages=extraction.num_pages,
            readable_pages=extraction.readable_pages,
            chunk_count=len(chunks),
        )

    def delete_document(self, document_id: str) -> bool:
        """Delete a document from ChromaDB, disk storage, and SQLite."""
        doc = self.db.get_document(document_id)
        if not doc:
            return False

        self.vector_store.delete_document_chunks(document_id)

        file_path = Path(doc.get("file_path") or "")
        if file_path.exists() and file_path.is_file():
            try:
                file_path.unlink()
            except OSError as exc:
                logger.warning("Could not remove uploaded file %s: %s", file_path, exc)

        self.db.delete_document(document_id)
        return True
