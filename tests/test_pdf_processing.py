"""Tests for PDF validation, PyMuPDF extraction, and page-preserving chunking."""

from __future__ import annotations

import pymupdf
import pytest

from src.pdf_processing import PDFProcessingError, extract_pdf_from_bytes
from src.text_chunking import chunk_document_pages


def _make_pdf_bytes(pages_text: list[str], encrypt_password: str | None = None) -> bytes:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=11)
    if encrypt_password:
        return doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw=encrypt_password,
            user_pw=encrypt_password,
        )
    return doc.tobytes()


def test_valid_pdf_extraction_and_page_metadata():
    pdf_bytes = _make_pdf_bytes(
        [
            "Page one introduces TCP three-way handshake and reliable byte streams.",
            "Page two covers linked lists, nodes, and pointer traversal in memory.",
        ]
    )
    res = extract_pdf_from_bytes("networking_notes.pdf", pdf_bytes)

    assert res.num_pages == 2
    assert res.readable_pages == 2
    assert res.needs_ocr is False
    assert [p.page_number for p in res.pages] == [1, 2]
    assert "TCP three-way handshake" in res.pages[0].text
    assert "linked lists" in res.pages[1].text

    chunks = chunk_document_pages(
        document_id="doc-1",
        document_name="networking_notes.pdf",
        pages=res.pages,
        chunk_size=120,
        chunk_overlap=20,
    )
    assert len(chunks) >= 2
    assert chunks[0].page_number == 1
    assert chunks[-1].page_number == 2
    assert all(c.document_name == "networking_notes.pdf" for c in chunks)


def test_scanned_or_empty_text_pdf_flags_needs_ocr():
    pdf_bytes = _make_pdf_bytes(["", ""])
    res = extract_pdf_from_bytes("scanned_slides.pdf", pdf_bytes)

    assert res.num_pages == 2
    assert res.readable_pages == 0
    assert res.needs_ocr is True
    assert "OCR" in res.warning_message


def test_invalid_pdf_inputs_raise_clear_errors():
    with pytest.raises(PDFProcessingError, match="Unsupported file type"):
        extract_pdf_from_bytes("notes.txt", b"hello world")

    with pytest.raises(PDFProcessingError, match="empty"):
        extract_pdf_from_bytes("empty.pdf", b"")

    with pytest.raises(PDFProcessingError, match="valid PDF"):
        extract_pdf_from_bytes("fake.pdf", b"not a pdf header at all")

    with pytest.raises(PDFProcessingError, match="maximum allowed upload size"):
        extract_pdf_from_bytes("big.pdf", b"%PDF-1.4" + b"0" * 500, max_bytes=100)


def test_password_protected_pdf_raises_error():
    pdf_bytes = _make_pdf_bytes(["Secret study notes"], encrypt_password="secret123")
    with pytest.raises(PDFProcessingError, match="password-protected"):
        extract_pdf_from_bytes("locked.pdf", pdf_bytes)
