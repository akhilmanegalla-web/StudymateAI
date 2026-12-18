"""AI flashcard generator from documents, topics, or summaries."""

from __future__ import annotations

import logging
from typing import Any

from config.prompts import FLASHCARD_SYSTEM_PROMPT
from src.database import DatabaseManager
from src.llm_service import LLMService
from src.retrieval import RetrievalService

logger = logging.getLogger("studymate.flashcards")


class FlashcardGenerationError(Exception):
    """Raised when flashcard generation fails."""


class FlashcardGenerator:
    """Generates and persists active-recall flashcards grounded in study materials."""

    def __init__(
        self,
        *,
        db: DatabaseManager,
        llm_service: LLMService,
        retrieval_service: RetrievalService | None = None,
    ) -> None:
        self.db = db
        self.llm_service = llm_service
        self.retrieval_service = retrieval_service

    def generate_flashcards(
        self,
        *,
        document_id: str,
        num_cards: int = 8,
        source_mode: str = "Entire Document",
        topic: str = "",
        summary_text: str = "",
        save: bool = True,
    ) -> list[dict[str, Any]]:
        """Generate validated flashcards from a document, topic, or summary."""
        doc = self.db.get_document(document_id)
        if not doc:
            raise FlashcardGenerationError("Selected document was not found.")
        if doc.get("status") != "processed":
            raise FlashcardGenerationError(
                f"Document '{doc.get('filename')}' is not processed yet."
            )

        pages = [
            p
            for p in self.db.get_document_pages(document_id)
            if not p.get("is_empty") and str(p.get("text_content", "")).strip()
        ]
        valid_pages = {int(p["page_number"]) for p in pages}

        study_text = self._gather_source_text(
            document_id=document_id,
            pages=pages,
            source_mode=source_mode,
            topic=topic,
            summary_text=summary_text,
        )
        if not study_text.strip():
            raise FlashcardGenerationError("No source content available to create flashcards.")

        focus_note = (
            f'Focus on the topic: "{topic.strip()}".'
            if source_mode == "Specific Topic" and topic.strip()
            else "Cover the most important concepts, terms, and definitions."
        )

        user_prompt = (
            f'Document: "{doc["filename"]}"\n'
            f"Number of flashcards: {num_cards}\n"
            f"{focus_note}\n\n"
            "Return valid JSON matching this schema:\n"
            "{\n"
            '  "flashcards": [\n'
            "    {\n"
            '      "front": "Concise question, term, or definition prompt",\n'
            '      "back": "Clear, accurate answer",\n'
            '      "explanation": "Brief supporting context or example from the document",\n'
            '      "topic": "Short topic label (2-4 words)",\n'
            '      "source_page": 1\n'
            "    }\n"
            "  ]\n"
            "}\n\n"
            f"Source Material:\n{study_text}"
        )

        raw = self.llm_service.generate_json(
            system_prompt=FLASHCARD_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.25,
        )

        cards = self._validate_cards(
            raw=raw,
            valid_pages=valid_pages,
            fallback_topic=topic.strip() or "General",
        )[:num_cards]

        if not cards:
            raise FlashcardGenerationError(
                "Could not extract valid flashcards from the AI response. Please try again."
            )

        if save:
            ids = self.db.save_flashcards(
                document_id=document_id,
                document_name=doc["filename"],
                cards=cards,
            )
            for card, cid in zip(cards, ids):
                card["id"] = cid
                card["document_name"] = doc["filename"]
                card["status"] = "new"

        return cards

    def _gather_source_text(
        self,
        *,
        document_id: str,
        pages: list[dict],
        source_mode: str,
        topic: str,
        summary_text: str,
        max_chars: int = 15000,
    ) -> str:
        if source_mode == "From Summary" and summary_text.strip():
            return summary_text.strip()[:max_chars]

        if source_mode == "Specific Topic" and topic.strip() and self.retrieval_service:
            try:
                res = self.retrieval_service.retrieve(
                    topic.strip(), document_id=document_id, top_k=10, similarity_threshold=0.2
                )
                if res.chunks:
                    return "\n\n".join(
                        f"[Page {c.page_number}]\n{c.text}" for c in res.chunks
                    )[:max_chars]
            except Exception as exc:
                logger.warning("Topic retrieval failed during flashcard generation: %s", exc)

        if not pages:
            return ""
        step = max(1, len(pages) // 12)
        blocks: list[str] = []
        total_len = 0
        for p in pages[::step]:
            block = f"[Page {p['page_number']}]\n{p['text_content'].strip()}"
            if total_len + len(block) > max_chars and blocks:
                break
            blocks.append(block)
            total_len += len(block)
        return "\n\n".join(blocks)

    @staticmethod
    def _validate_cards(
        *, raw: Any, valid_pages: set[int], fallback_topic: str
    ) -> list[dict[str, Any]]:
        if isinstance(raw, dict):
            candidates = raw.get("flashcards") or []
        elif isinstance(raw, list):
            candidates = raw
        else:
            return []

        cards: list[dict[str, Any]] = []
        for item in candidates:
            if not isinstance(item, dict):
                continue
            front = str(item.get("front") or "").strip()
            back = str(item.get("back") or "").strip()
            if not front or not back:
                continue

            try:
                page = int(item.get("source_page")) if item.get("source_page") is not None else None
            except (TypeError, ValueError):
                page = None
            if page is not None and valid_pages and page not in valid_pages:
                page = min(valid_pages, key=lambda vp: abs(vp - page))

            cards.append(
                {
                    "front": front,
                    "back": back,
                    "explanation": str(item.get("explanation") or "").strip(),
                    "topic": str(item.get("topic") or fallback_topic).strip() or fallback_topic,
                    "source_page": page,
                }
            )
        return cards
