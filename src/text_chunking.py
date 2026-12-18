"""Page-preserving text chunking utilities for RAG indexing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from src.pdf_processing import ExtractedPage


@dataclass
class TextChunk:
    """A single text chunk with preserved document and page provenance."""

    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    chunk_index: int
    text: str
    char_count: int

    def to_metadata(self) -> dict[str, str | int]:
        """Return ChromaDB-compatible metadata dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "page_number": int(self.page_number),
            "chunk_index": int(self.chunk_index),
        }


def _find_split_point(text: str, start: int, target_end: int) -> int:
    """Find a clean boundary (paragraph, sentence, or whitespace) near target_end."""
    if target_end >= len(text):
        return len(text)

    window_start = max(start + (target_end - start) // 2, start)
    segment = text[window_start:target_end]

    for sep in ("\n\n", "\n", ". ", "? ", "! ", "; ", " "):
        idx = segment.rfind(sep)
        if idx != -1:
            return window_start + idx + len(sep)

    return target_end


def split_text_with_overlap(
    text: str, chunk_size: int = 1000, chunk_overlap: int = 200
) -> list[str]:
    """Split a block of text into overlapping chunks along natural boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []

    chunk_size = max(100, chunk_size)
    chunk_overlap = max(0, min(chunk_overlap, chunk_size // 2))

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        target_end = min(start + chunk_size, text_len)
        end = _find_split_point(cleaned, start, target_end)
        if end <= start:
            end = target_end

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        # Advance past leading whitespace for cleaner chunks
        while next_start < text_len and cleaned[next_start].isspace():
            next_start += 1
        start = next_start

    return chunks


def chunk_document_pages(
    *,
    document_id: str,
    document_name: str,
    pages: Iterable[ExtractedPage | dict],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[TextChunk]:
    """Chunk each readable page independently so page numbers are never lost."""
    result: list[TextChunk] = []
    global_idx = 0

    for page in pages:
        if isinstance(page, ExtractedPage):
            page_num = page.page_number
            text = page.text
            is_empty = page.is_empty
        else:
            page_num = int(page["page_number"])
            text = str(page.get("text_content") or page.get("text") or "")
            is_empty = bool(page.get("is_empty", False))

        if is_empty or not text.strip():
            continue

        pieces = split_text_with_overlap(
            text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        for piece in pieces:
            chunk_id = f"{document_id}_p{page_num}_c{global_idx}"
            result.append(
                TextChunk(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    document_name=document_name,
                    page_number=page_num,
                    chunk_index=global_idx,
                    text=piece,
                    char_count=len(piece),
                )
            )
            global_idx += 1

    return result
