"""Grounded Retrieval-Augmented Generation (RAG) pipeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from config.prompts import INSUFFICIENT_CONTEXT_MESSAGE, RAG_QA_SYSTEM_PROMPT
from src.embeddings import EmbeddingService
from src.llm_service import LLMService, LLMServiceError
from src.vector_store import RetrievedChunk, VectorStore

logger = logging.getLogger("studymate.retrieval")


@dataclass
class RetrievalResult:
    """Result of semantic retrieval and threshold filtering."""

    query: str
    chunks: list[RetrievedChunk]
    all_candidates: list[RetrievedChunk]
    max_similarity: float
    has_sufficient_context: bool


@dataclass
class QAResponse:
    """Structured grounded answer with verified source citations."""

    answer: str
    simple_explanation: str = ""
    citations: list[dict[str, Any]] = field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    follow_up_questions: list[str] = field(default_factory=list)
    sufficient_context: bool = True


class RetrievalService:
    """Orchestrates query embedding, ChromaDB similarity search, and grounded Q&A."""

    def __init__(
        self,
        *,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        llm_service: LLMService,
        top_k: int = 6,
        similarity_threshold: float = 0.35,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.llm_service = llm_service
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

    def retrieve(
        self,
        query: str,
        *,
        document_id: str | None = None,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
    ) -> RetrievalResult:
        """Retrieve relevant chunks above the configured similarity threshold."""
        k = top_k if top_k is not None else self.top_k
        threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else self.similarity_threshold
        )

        query_vec = self.embedding_service.embed_query(query)
        candidates = self.vector_store.query(
            query_embedding=query_vec, top_k=k, document_id=document_id
        )
        filtered = [c for c in candidates if c.similarity >= threshold]
        max_sim = max((c.similarity for c in candidates), default=0.0)

        return RetrievalResult(
            query=query,
            chunks=filtered,
            all_candidates=candidates,
            max_similarity=max_sim,
            has_sufficient_context=len(filtered) > 0,
        )

    def answer_question(
        self,
        question: str,
        *,
        document_id: str | None = None,
        chat_history: list[dict[str, Any]] | None = None,
    ) -> QAResponse:
        """Answer a student question strictly grounded in retrieved PDF passages."""
        clean_q = (question or "").strip()
        if not clean_q:
            raise ValueError("Please enter a question.")

        retrieval = self.retrieve(clean_q, document_id=document_id)
        if not retrieval.has_sufficient_context:
            return QAResponse(
                answer=(
                    f"{INSUFFICIENT_CONTEXT_MESSAGE}\n\n"
                    "Try uploading a document covering this topic, selecting **All Documents**, "
                    "or rephrasing your question with terms from your notes."
                ),
                simple_explanation="",
                citations=[],
                retrieved_chunks=[],
                follow_up_questions=[],
                sufficient_context=False,
            )

        context_blocks: list[str] = []
        valid_sources: dict[tuple[str, int], RetrievedChunk] = {}
        for idx, chunk in enumerate(retrieval.chunks, start=1):
            key = (chunk.document_name, int(chunk.page_number))
            valid_sources.setdefault(key, chunk)
            context_blocks.append(
                f"[Passage {idx} | Document: {chunk.document_name} | Page: {chunk.page_number} | Relevance: {chunk.similarity:.2f}]\n"
                f"{chunk.text}"
            )

        history_text = ""
        if chat_history:
            recent = chat_history[-6:]
            lines = []
            for msg in recent:
                role = "Student" if msg.get("role") == "user" else "StudyMate"
                lines.append(f"{role}: {str(msg.get('content', ''))[:400]}")
            history_text = "\n<recent_conversation>\n" + "\n".join(lines) + "\n</recent_conversation>\n"

        user_prompt = (
            f"{history_text}"
            f"<retrieved_context>\n"
            + "\n\n---\n\n".join(context_blocks)
            + f"\n</retrieved_context>\n\nStudent Question: {clean_q}"
        )

        try:
            data = self.llm_service.generate_json(
                system_prompt=RAG_QA_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.15,
            )
        except LLMServiceError:
            raise
        except Exception as exc:
            logger.error("Unexpected error in RAG generation: %s", exc)
            raise LLMServiceError("Failed to generate an answer from the retrieved context.") from exc

        if not isinstance(data, dict):
            raise LLMServiceError("Unexpected response format from AI assistant.")

        sufficient = bool(data.get("sufficient_context", True))
        answer_text = str(data.get("answer") or "").strip()
        if not sufficient or not answer_text or INSUFFICIENT_CONTEXT_MESSAGE.lower() in answer_text.lower():
            return QAResponse(
                answer=INSUFFICIENT_CONTEXT_MESSAGE,
                simple_explanation="",
                citations=[],
                retrieved_chunks=retrieval.chunks,
                follow_up_questions=[],
                sufficient_context=False,
            )

        # Anti-hallucination guard: only keep citations whose (document_name, page_number) were actually retrieved
        verified_citations: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, int]] = set()
        for raw_cit in data.get("citations_used") or []:
            if not isinstance(raw_cit, dict):
                continue
            doc_name = str(raw_cit.get("document_name", "")).strip()
            try:
                page_num = int(raw_cit.get("page_number", 0))
            except (TypeError, ValueError):
                continue
            key = (doc_name, page_num)
            if key in valid_sources and key not in seen_keys:
                seen_keys.add(key)
                chunk = valid_sources[key]
                verified_citations.append(
                    {
                        "document_name": doc_name,
                        "page_number": page_num,
                        "similarity": round(chunk.similarity, 3),
                        "excerpt": chunk.text[:300] + ("..." if len(chunk.text) > 300 else ""),
                    }
                )

        # If model cited inline without populating citations_used, surface top retrieved pages accurately
        if not verified_citations:
            for chunk in retrieval.chunks[:3]:
                key = (chunk.document_name, int(chunk.page_number))
                if key not in seen_keys:
                    seen_keys.add(key)
                    verified_citations.append(
                        {
                            "document_name": chunk.document_name,
                            "page_number": int(chunk.page_number),
                            "similarity": round(chunk.similarity, 3),
                            "excerpt": chunk.text[:300] + ("..." if len(chunk.text) > 300 else ""),
                        }
                    )

        follow_ups = [
            str(q).strip()
            for q in (data.get("follow_up_questions") or [])
            if str(q).strip()
        ][:3]

        return QAResponse(
            answer=answer_text,
            simple_explanation=str(data.get("simple_explanation") or "").strip(),
            citations=verified_citations,
            retrieved_chunks=retrieval.chunks,
            follow_up_questions=follow_ups,
            sufficient_context=True,
        )
