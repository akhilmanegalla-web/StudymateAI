"""Tests for ChromaDB retrieval, threshold filtering, and citation grounding."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from config.prompts import INSUFFICIENT_CONTEXT_MESSAGE
from src.retrieval import RetrievalService
from src.text_chunking import TextChunk
from src.vector_store import VectorStore


class _DeterministicEmbedder:
    """Offline deterministic 4D embedding stub aligned to topic keywords."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._vec(query)

    @staticmethod
    def _vec(text: str) -> list[float]:
        low = text.lower()
        if "tcp" in low or "handshake" in low or "network" in low:
            return [0.95, 0.05, 0.0, 0.0]
        if "linked list" in low or "pointer" in low or "node" in low:
            return [0.05, 0.95, 0.0, 0.0]
        if "binary search" in low:
            return [0.0, 0.05, 0.95, 0.0]
        return [0.0, 0.0, 0.05, 0.95]


class _FakeLLM:
    def __init__(self, payload: dict):
        self.payload = payload
        self.called = False

    def generate_json(self, **kwargs):
        self.called = True
        return self.payload


def _seed_store(tmp_path: Path) -> tuple[VectorStore, _DeterministicEmbedder]:
    store = VectorStore(tmp_path / "chroma")
    embedder = _DeterministicEmbedder()
    chunks = [
        TextChunk(
            chunk_id="d1_p3_c0",
            document_id="doc-net",
            document_name="Networks.pdf",
            page_number=3,
            chunk_index=0,
            text="TCP uses a three-way handshake (SYN, SYN-ACK, ACK) to establish reliable connections.",
            char_count=86,
        ),
        TextChunk(
            chunk_id="d2_p7_c0",
            document_id="doc-dsa",
            document_name="DSA.pdf",
            page_number=7,
            chunk_index=0,
            text="A linked list stores elements in nodes connected by pointers rather than contiguous memory.",
            char_count=90,
        ),
    ]
    vectors = embedder.embed_documents([c.text for c in chunks])
    store.add_chunks(chunks, vectors)
    return store, embedder


def test_retrieval_and_citation_grounding_strips_fabricated_sources(tmp_path: Path):
    store, embedder = _seed_store(tmp_path)
    fake_llm = _FakeLLM(
        {
            "sufficient_context": True,
            "answer": "TCP establishes a connection using SYN, SYN-ACK, and ACK [Networks.pdf, Page 3].",
            "simple_explanation": "Like knocking, getting a reply, and saying hello.",
            "citations_used": [
                {"document_name": "Networks.pdf", "page_number": 3},
                {"document_name": "Invented.pdf", "page_number": 99},
            ],
            "follow_up_questions": ["What happens during TCP teardown?"],
        }
    )
    service = RetrievalService(
        embedding_service=embedder,  # type: ignore[arg-type]
        vector_store=store,
        llm_service=fake_llm,  # type: ignore[arg-type]
        top_k=4,
        similarity_threshold=0.70,
    )

    qa = service.answer_question("Explain the working of TCP.")
    assert qa.sufficient_context is True
    assert "three-way handshake" in qa.answer or "SYN" in qa.answer
    assert len(qa.citations) == 1
    assert qa.citations[0]["document_name"] == "Networks.pdf"
    assert qa.citations[0]["page_number"] == 3


def test_unsupported_question_returns_insufficient_context_without_llm(tmp_path: Path):
    store, embedder = _seed_store(tmp_path)
    fake_llm = _FakeLLM({"sufficient_context": True, "answer": "Should not be called"})
    service = RetrievalService(
        embedding_service=embedder,  # type: ignore[arg-type]
        vector_store=store,
        llm_service=fake_llm,  # type: ignore[arg-type]
        top_k=4,
        similarity_threshold=0.75,
    )

    qa = service.answer_question("Explain photosynthesis in plants.")
    assert qa.sufficient_context is False
    assert fake_llm.called is False
    assert INSUFFICIENT_CONTEXT_MESSAGE in qa.answer
    assert qa.citations == []


def test_document_scoping_and_vector_deletion(tmp_path: Path):
    store, embedder = _seed_store(tmp_path)
    service = RetrievalService(
        embedding_service=embedder,  # type: ignore[arg-type]
        vector_store=store,
        llm_service=_FakeLLM({}),  # type: ignore[arg-type]
        top_k=4,
        similarity_threshold=0.5,
    )

    res = service.retrieve("linked list", document_id="doc-dsa")
    assert len(res.chunks) == 1
    assert res.chunks[0].document_name == "DSA.pdf"

    deleted = store.delete_document_chunks("doc-dsa")
    assert deleted == 1
    assert store.count_chunks("doc-dsa") == 0
    assert store.count_chunks() == 1
