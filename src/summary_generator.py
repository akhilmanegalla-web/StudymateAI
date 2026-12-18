"""Grounded smart summary and explanation generator."""

from __future__ import annotations

import logging
from typing import Callable

from config.prompts import (
    SECTION_MAP_PROMPT,
    SUMMARY_REDUCE_PROMPT,
    SUMMARY_SYSTEM_PROMPT,
)
from src.database import DatabaseManager
from src.llm_service import LLMService

logger = logging.getLogger("studymate.summaries")

SUMMARY_MODES = [
    "Topic-wise Summaries",
    "Simple Explanations",
    "Examples",
    "Key Revision Points",
    "Important Definitions",
    "Quick Revision Mode",
    "Comprehensive Study Pack",
]

EXPLANATION_LEVELS = ["Beginner", "Intermediate", "Advanced"]

MAX_SECTION_CHARS = 14000


class SummaryGenerationError(Exception):
    """Raised when summary generation cannot proceed."""


class SummaryGenerator:
    """Generates multi-mode, level-adjusted, page-cited summaries from stored PDFs."""

    def __init__(self, *, db: DatabaseManager, llm_service: LLMService) -> None:
        self.db = db
        self.llm_service = llm_service

    def generate_summary(
        self,
        *,
        document_id: str,
        mode: str = "Topic-wise Summaries",
        level: str = "Intermediate",
        save: bool = True,
        progress_callback: Callable[[float, str], None] | None = None,
    ) -> str:
        """Generate a grounded summary across all readable pages of a document."""
        doc = self.db.get_document(document_id)
        if not doc:
            raise SummaryGenerationError("Selected document was not found.")
        if doc.get("status") != "processed":
            raise SummaryGenerationError(
                f"Document '{doc.get('filename')}' is not ready for summarization (status: {doc.get('status')})."
            )

        pages = [
            p
            for p in self.db.get_document_pages(document_id)
            if not p.get("is_empty") and str(p.get("text_content", "")).strip()
        ]
        if not pages:
            raise SummaryGenerationError("No readable text pages were found for this document.")

        doc_name = doc["filename"]
        sections = self._group_pages_into_sections(pages, MAX_SECTION_CHARS)

        if progress_callback:
            progress_callback(0.15, f"Prepared {len(sections)} section(s) from {doc_name}...")

        if len(sections) == 1:
            page_range, content = sections[0]
            prompt = (
                f'Create a "{mode}" study output for "{doc_name}" (Pages {page_range}).\n'
                f"Explanation Level: {level}\n\n"
                f"Include clear Markdown formatting and cite exact `(Page X)` references throughout.\n\n"
                f"Document Content:\n{content}"
            )
            markdown = self.llm_service.generate_text(
                system_prompt=SUMMARY_SYSTEM_PROMPT,
                user_prompt=prompt,
                temperature=0.2,
            )
        else:
            section_notes: list[str] = []
            for idx, (page_range, content) in enumerate(sections, start=1):
                if progress_callback:
                    pct = 0.2 + 0.6 * (idx / len(sections))
                    progress_callback(
                        pct, f"Analyzing section {idx}/{len(sections)} (Pages {page_range})..."
                    )
                map_prompt = SECTION_MAP_PROMPT.format(
                    document_name=doc_name,
                    page_range=page_range,
                    level=level,
                    mode=mode,
                    content=content,
                )
                note = self.llm_service.generate_text(
                    system_prompt=SUMMARY_SYSTEM_PROMPT,
                    user_prompt=map_prompt,
                    temperature=0.2,
                )
                section_notes.append(f"### Section Pages {page_range}\n{note}")

            if progress_callback:
                progress_callback(0.88, "Synthesizing final study guide...")
            reduce_prompt = SUMMARY_REDUCE_PROMPT.format(
                document_name=doc_name,
                level=level,
                mode=mode,
                section_notes="\n\n".join(section_notes),
            )
            markdown = self.llm_service.generate_text(
                system_prompt=SUMMARY_SYSTEM_PROMPT,
                user_prompt=reduce_prompt,
                temperature=0.2,
            )

        if save:
            self.db.save_summary(
                document_id=document_id,
                document_name=doc_name,
                mode=mode,
                level=level,
                content_markdown=markdown,
            )

        if progress_callback:
            progress_callback(1.0, "Summary ready!")
        return markdown

    @staticmethod
    def _group_pages_into_sections(
        pages: list[dict], max_chars: int
    ) -> list[tuple[str, str]]:
        """Group sequential pages into character-bounded sections."""
        sections: list[tuple[str, str]] = []
        current_blocks: list[str] = []
        current_pages: list[int] = []
        current_len = 0

        for p in pages:
            pnum = int(p["page_number"])
            block = f"[Page {pnum}]\n{p['text_content'].strip()}"
            if current_blocks and current_len + len(block) > max_chars:
                p_range = (
                    f"{current_pages[0]}"
                    if len(current_pages) == 1
                    else f"{current_pages[0]}-{current_pages[-1]}"
                )
                sections.append((p_range, "\n\n".join(current_blocks)))
                current_blocks = []
                current_pages = []
                current_len = 0

            current_blocks.append(block)
            current_pages.append(pnum)
            current_len += len(block)

        if current_blocks:
            p_range = (
                f"{current_pages[0]}"
                if len(current_pages) == 1
                else f"{current_pages[0]}-{current_pages[-1]}"
            )
            sections.append((p_range, "\n\n".join(current_blocks)))

        return sections
