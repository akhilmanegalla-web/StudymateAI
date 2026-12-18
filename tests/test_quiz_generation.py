"""Tests for summary, quiz, and flashcard generation and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.database import DatabaseManager
from src.flashcard_generator import FlashcardGenerationError, FlashcardGenerator
from src.quiz_generator import QuizGenerationError, QuizGenerator
from src.summary_generator import SummaryGenerator


def _seed_doc(db: DatabaseManager, num_pages: int = 2) -> str:
    doc_id = "doc-cs-101"
    pages = [
        {
            "page_number": i,
            "text": f"Page {i} discusses binary search O(log n) and RAM vs ROM memory.",
            "char_count": 65,
            "is_empty": False,
        }
        for i in range(1, num_pages + 1)
    ]
    db.save_document_record(
        document_id=doc_id,
        filename="CS101.pdf",
        file_hash=f"hash-{num_pages}",
        file_size_bytes=2048,
        file_path="data/uploads/CS101.pdf",
        num_pages=num_pages,
        readable_pages=num_pages,
        chunk_count=num_pages,
        status="processed",
        pages=pages,
    )
    return doc_id


class _FakeSummaryLLM:
    def __init__(self):
        self.calls = 0

    def generate_text(self, **kwargs) -> str:
        self.calls += 1
        return f"## Summary Output #{self.calls}\n- Binary search runs in O(log n) (Page 1)."


class _FakeQuizLLM:
    def __init__(self, json_payload):
        self.json_payload = json_payload

    def generate_json(self, **kwargs):
        return self.json_payload


def test_summary_single_and_multisection_map_reduce(tmp_path: Path):
    db = DatabaseManager(tmp_path / "test.db")
    doc_id = _seed_doc(db, num_pages=2)
    llm = _FakeSummaryLLM()
    gen = SummaryGenerator(db=db, llm_service=llm)  # type: ignore[arg-type]

    md = gen.generate_summary(document_id=doc_id, mode="Topic-wise Summaries", level="Beginner")
    assert "Binary search" in md
    assert llm.calls == 1
    assert len(db.list_summaries(doc_id)) == 1


def test_quiz_generation_normalizes_letter_answers_and_saves_attempt(tmp_path: Path):
    db = DatabaseManager(tmp_path / "test.db")
    doc_id = _seed_doc(db, num_pages=2)
    payload = {
        "questions": [
            {
                "question": "What is the time complexity of binary search?",
                "options": ["O(1)", "O(log n)", "O(n)", "O(n^2)"],
                "correct_answer": "B",
                "explanation": "Binary search halves the search space each step.",
                "topic": "Binary Search",
                "source_page": 1,
            },
            {
                # Invalid question with only 2 options should be safely filtered out
                "question": "Broken question",
                "options": ["Yes", "No"],
                "correct_answer": "Yes",
            },
        ]
    }
    qgen = QuizGenerator(db=db, llm_service=_FakeQuizLLM(payload))  # type: ignore[arg-type]
    questions = qgen.generate_quiz(
        document_id=doc_id, num_questions=5, difficulty="Medium", question_type="Multiple Choice"
    )
    assert len(questions) == 1
    assert questions[0]["correct_answer"] == "O(log n)"

    result = qgen.grade_and_save_attempt(
        document_id=doc_id,
        document_name="CS101.pdf",
        topic="Binary Search",
        difficulty="Medium",
        question_type="Multiple Choice",
        questions=questions,
        user_answers={0: "O(n)"},
    )
    assert result["correct_count"] == 0
    assert result["score_percentage"] == 0.0
    assert "Binary Search" in result["weak_areas"]


def test_invalid_quiz_payload_raises_error(tmp_path: Path):
    db = DatabaseManager(tmp_path / "test.db")
    doc_id = _seed_doc(db)
    qgen = QuizGenerator(db=db, llm_service=_FakeQuizLLM({"unexpected": []}))  # type: ignore[arg-type]
    with pytest.raises(QuizGenerationError):
        qgen.generate_quiz(document_id=doc_id)


def test_flashcard_generation_and_invalid_payload(tmp_path: Path):
    db = DatabaseManager(tmp_path / "test.db")
    doc_id = _seed_doc(db)
    payload = {
        "flashcards": [
            {
                "front": "Define volatile memory (RAM).",
                "back": "Temporary working memory cleared when power is lost.",
                "explanation": "Unlike ROM, RAM does not retain data without power.",
                "topic": "Memory Systems",
                "source_page": 2,
            }
        ]
    }
    fgen = FlashcardGenerator(db=db, llm_service=_FakeQuizLLM(payload))  # type: ignore[arg-type]
    cards = fgen.generate_flashcards(document_id=doc_id, num_cards=4)
    assert len(cards) == 1
    stored = db.list_flashcards(document_id=doc_id)
    assert len(stored) == 1
    assert stored[0]["topic"] == "Memory Systems"

    bad_fgen = FlashcardGenerator(db=db, llm_service=_FakeQuizLLM({"flashcards": []}))  # type: ignore[arg-type]
    with pytest.raises(FlashcardGenerationError):
        bad_fgen.generate_flashcards(document_id=doc_id)
