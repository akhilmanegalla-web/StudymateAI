"""Tests for SQLite persistence, analytics, weak-topic detection, and cascading deletion."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from config.settings import Settings
from src.database import DatabaseManager
from src.document_manager import DocumentManager
from src.learning_analytics import LearningAnalytics
from src.vector_store import VectorStore


class _StubEmbedder:
    def embed_documents(self, texts):
        return [[0.5, 0.5, 0.0, 0.0] for _ in texts]

    def embed_query(self, query):
        return [0.5, 0.5, 0.0, 0.0]


def _sample_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    p = doc.new_page()
    p.insert_text((72, 72), text)
    return doc.tobytes()


def test_document_ingest_duplicate_and_clean_delete(tmp_path: Path):
    settings = Settings(
        gemini_api_key="test-key",
        data_dir=tmp_path / "data",
        sqlite_db_path=tmp_path / "data" / "studymate.db",
        chroma_db_path=tmp_path / "data" / "chroma",
        upload_dir=tmp_path / "data" / "uploads",
    )
    settings.ensure_directories()
    db = DatabaseManager(settings.sqlite_db_path)
    vs = VectorStore(settings.chroma_db_path)
    mgr = DocumentManager(
        settings=settings,
        db=db,
        vector_store=vs,
        embedding_service=_StubEmbedder(),  # type: ignore[arg-type]
    )

    pdf_bytes = _sample_pdf_bytes(
        "Network Layer protocols include IPv4, IPv6, ICMP, and routing algorithms."
    )
    first = mgr.ingest_pdf("net.pdf", pdf_bytes)
    assert first.status == "processed"
    assert first.chunk_count >= 1
    assert vs.count_chunks(first.document_id) == first.chunk_count

    dup = mgr.ingest_pdf("net_copy.pdf", pdf_bytes)
    assert dup.status == "duplicate"
    assert dup.is_duplicate is True

    assert mgr.delete_document(first.document_id) is True
    assert db.get_document(first.document_id) is None
    assert vs.count_chunks(first.document_id) == 0


def test_persistent_progress_and_weak_topic_analytics_across_restart(tmp_path: Path):
    db_path = tmp_path / "studymate.db"
    db1 = DatabaseManager(db_path)

    db1.save_document_record(
        document_id="d1",
        filename="OS_Notes.pdf",
        file_hash="abc123",
        file_size_bytes=1024,
        file_path="OS_Notes.pdf",
        num_pages=4,
        readable_pages=4,
        chunk_count=6,
        status="processed",
    )

    questions = [
        {
            "question": "Q1",
            "options": ["A", "B", "C", "D"],
            "correct_answer": "A",
            "explanation": "Expl 1",
            "topic": "Deadlocks",
            "source_page": 1,
        },
        {
            "question": "Q2",
            "options": ["A", "B", "C", "D"],
            "correct_answer": "B",
            "explanation": "Expl 2",
            "topic": "Deadlocks",
            "source_page": 2,
        },
        {
            "question": "Q3",
            "options": ["A", "B", "C", "D"],
            "correct_answer": "C",
            "explanation": "Expl 3",
            "topic": "Paging",
            "source_page": 3,
        },
    ]
    responses = [
        {"user_answer": "B", "is_correct": False, "score": 0.0, "feedback": ""},
        {"user_answer": "A", "is_correct": False, "score": 0.0, "feedback": ""},
        {"user_answer": "C", "is_correct": True, "score": 1.0, "feedback": ""},
    ]
    db1.save_quiz_attempt(
        document_id="d1",
        document_name="OS_Notes.pdf",
        topic="OS",
        difficulty="Medium",
        question_type="Multiple Choice",
        questions=questions,
        responses=responses,
    )

    card_ids = db1.save_flashcards(
        document_id="d1",
        document_name="OS_Notes.pdf",
        cards=[
            {"front": "What is Coffman condition?", "back": "Mutual exclusion, hold and wait, no preemption, circular wait.", "topic": "Deadlocks", "source_page": 1}
        ],
    )
    db1.update_flashcard_status(card_ids[0], "needs_revision")

    # Simulate application restart with fresh DatabaseManager & LearningAnalytics instances
    db2 = DatabaseManager(db_path)
    analytics = LearningAnalytics(db2)
    snapshot = analytics.get_snapshot()

    assert snapshot.total_documents == 1
    assert snapshot.total_quizzes == 1
    assert round(snapshot.average_quiz_score, 1) == 33.3
    assert snapshot.revision_flashcards == 1
    assert any(t["topic_name"] == "Deadlocks" for t in snapshot.weak_topics)
    assert any(t["topic_name"] == "Paging" for t in snapshot.strong_topics)
    assert any("Deadlocks" in r for r in snapshot.recommendations)
