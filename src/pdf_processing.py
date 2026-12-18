"""PDF validation and page-level text extraction using PyMuPDF (fitz)."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf  # PyMuPDF

logger = logging.getLogger("studymate.pdf_processing")

MIN_READABLE_PAGE_CHARS = 20
MIN_READABLE_DOC_CHARS = 50


class PDFProcessingError(Exception):
    """Raised when a PDF cannot be validated or extracted."""


@dataclass
class ExtractedPage:
    """Text and diagnostics for a single PDF page."""

    page_number: int
    text: str
    char_count: int
    is_empty: bool


@dataclass
class PDFExtractionResult:
    """Complete result of validating and extracting a PDF document."""

    filename: str
    file_hash: str
    file_size_bytes: int
    num_pages: int
    readable_pages: int
    empty_pages: list[int] = field(default_factory=list)
    pages: list[ExtractedPage] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    needs_ocr: bool = False
    warning_message: str = ""


def compute_sha256(data: bytes) -> str:
    """Compute SHA-256 hex digest of raw file bytes."""
    return hashlib.sha256(data).hexdigest()


def validate_pdf_bytes(filename: str, data: bytes, max_bytes: int) -> None:
    """Validate uploaded filename, size, and PDF header signature."""
    if not filename or not filename.lower().endswith(".pdf"):
        raise PDFProcessingError(
            f"Unsupported file type for '{filename}'. Please upload a valid .pdf document."
        )
    if not data:
        raise PDFProcessingError(f"'{filename}' is empty (0 bytes).")
    if len(data) > max_bytes:
        max_mb = max_bytes // (1024 * 1024)
        raise PDFProcessingError(
            f"'{filename}' exceeds the maximum allowed upload size of {max_mb} MB."
        )
    if not data.lstrip().startswith(b"%PDF-"):
        raise PDFProcessingError(
            f"'{filename}' does not appear to be a valid PDF file (invalid header)."
        )


def extract_pdf_from_bytes(
    filename: str, data: bytes, max_bytes: int = 50 * 1024 * 1024
) -> PDFExtractionResult:
    """Validate and extract page-level text and metadata from PDF bytes."""
    validate_pdf_bytes(filename, data, max_bytes)
    file_hash = compute_sha256(data)

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        logger.warning("Failed to open PDF '%s': %s", filename, exc)
        raise PDFProcessingError(
            f"Could not open '{filename}'. The file may be corrupted or not a valid PDF."
        ) from exc

    try:
        if doc.is_encrypted and doc.needs_pass:
            raise PDFProcessingError(
                f"'{filename}' is password-protected. Please unlock the PDF before uploading."
            )

        num_pages = len(doc)
        if num_pages == 0:
            raise PDFProcessingError(f"'{filename}' contains 0 pages.")

        raw_meta = doc.metadata or {}
        clean_meta: dict[str, Any] = {
            k: str(v).strip()
            for k, v in raw_meta.items()
            if v is not None and str(v).strip()
        }

        pages: list[ExtractedPage] = []
        empty_pages: list[int] = []
        total_chars = 0

        for idx in range(num_pages):
            page_num = idx + 1
            try:
                page = doc.load_page(idx)
                raw_text = page.get_text("text") or ""
            except Exception as exc:
                logger.warning("Error reading page %d of '%s': %s", page_num, filename, exc)
                raw_text = ""

            normalized = "\n".join(
                line.rstrip() for line in raw_text.replace("\r\n", "\n").splitlines()
            ).strip()
            char_count = len(normalized)
            is_empty = char_count < MIN_READABLE_PAGE_CHARS
            if is_empty:
                empty_pages.append(page_num)

            total_chars += char_count
            pages.append(
                ExtractedPage(
                    page_number=page_num,
                    text=normalized,
                    char_count=char_count,
                    is_empty=is_empty,
                )
            )

        readable_pages = num_pages - len(empty_pages)
        needs_ocr = readable_pages == 0 or total_chars < MIN_READABLE_DOC_CHARS
        warning_message = ""
        if needs_ocr:
            warning_message = (
                f"No selectable text could be extracted from '{filename}' "
                f"({num_pages} page(s)). This appears to be a scanned or image-based PDF; "
                "OCR support is needed before it can be indexed for Q&A."
            )
        elif empty_pages:
            preview = ", ".join(str(p) for p in empty_pages[:10])
            suffix = "..." if len(empty_pages) > 10 else ""
            warning_message = (
                f"{len(empty_pages)} page(s) had little or no extractable text "
                f"(Pages: {preview}{suffix})."
            )

        clean_meta["empty_pages"] = empty_pages
        clean_meta["total_chars"] = total_chars

        return PDFExtractionResult(
            filename=filename,
            file_hash=file_hash,
            file_size_bytes=len(data),
            num_pages=num_pages,
            readable_pages=readable_pages,
            empty_pages=empty_pages,
            pages=pages,
            metadata=clean_meta,
            needs_ocr=needs_ocr,
            warning_message=warning_message,
        )
    finally:
        doc.close()


def extract_pdf_from_path(
    pdf_path: Path | str, max_bytes: int = 50 * 1024 * 1024
) -> PDFExtractionResult:
    """Read a PDF file from disk and extract its pages and metadata."""
    path = Path(pdf_path)
    if not path.exists() or not path.is_file():
        raise PDFProcessingError(f"File not found: {path}")
    data = path.read_bytes()
    return extract_pdf_from_bytes(path.name, data, max_bytes=max_bytes)
