"""SQLite relational persistence layer for AI StudyMate."""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

logger = logging.getLogger("studymate.database")


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class DatabaseManager:
    """Manages SQLite schema initialization, transactions, and CRUD operations."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_schema()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a transactional SQLite connection with foreign keys enabled."""
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize_schema(self) -> None:
        """Create all relational tables and indexes if they do not exist."""
        schema_sql = """
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            file_hash TEXT NOT NULL UNIQUE,
            file_size_bytes INTEGER NOT NULL,
            file_path TEXT NOT NULL,
            num_pages INTEGER NOT NULL DEFAULT 0,
            readable_pages INTEGER NOT NULL DEFAULT 0,
            chunk_count INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL,
            error_message TEXT DEFAULT '',
            metadata_json TEXT DEFAULT '{}',
            uploaded_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS document_pages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id TEXT NOT NULL,
            page_number INTEGER NOT NULL,
            text_content TEXT NOT NULL,
            char_count INTEGER NOT NULL,
            is_empty INTEGER NOT NULL DEFAULT 0,
            UNIQUE(document_id, page_number),
            FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS topics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            document_id TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE SET NULL
        );

        CREATE TABLE IF NOT EXISTS quiz_attempts (
            id TEXT PRIMARY KEY,
            document_id TEXT,
            document_name TEXT NOT NULL,
            topic TEXT DEFAULT '',
            difficulty TEXT NOT NULL,
            question_type TEXT NOT NULL,
            total_questions INTEGER NOT NULL,
            correct_count INTEGER NOT NULL,
            score_percentage REAL NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE SET NULL
        );

        CREATE TABLE IF NOT EXISTS quiz_questions (
            id TEXT PRIMARY KEY,
            attempt_id TEXT NOT NULL,
            question_index INTEGER NOT NULL,
            question_text TEXT NOT NULL,
            question_type TEXT NOT NULL,
            options_json TEXT DEFAULT '[]',
            correct_answer TEXT NOT NULL,
            explanation TEXT NOT NULL,
            evaluation_criteria TEXT DEFAULT '',
            topic TEXT NOT NULL,
            source_page INTEGER,
            FOREIGN KEY (attempt_id) REFERENCES quiz_attempts(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS question_responses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            attempt_id TEXT NOT NULL,
            question_id TEXT NOT NULL,
            user_answer TEXT NOT NULL,
            is_correct INTEGER NOT NULL,
            score REAL NOT NULL,
            feedback TEXT DEFAULT '',
            answered_at TEXT NOT NULL,
            FOREIGN KEY (attempt_id) REFERENCES quiz_attempts(id) ON DELETE CASCADE,
            FOREIGN KEY (question_id) REFERENCES quiz_questions(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS topic_performance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            topic_id INTEGER NOT NULL,
            topic_name TEXT NOT NULL UNIQUE,
            attempts_count INTEGER NOT NULL DEFAULT 0,
            correct_count INTEGER NOT NULL DEFAULT 0,
            incorrect_count INTEGER NOT NULL DEFAULT 0,
            accuracy_percentage REAL NOT NULL DEFAULT 0.0,
            last_practiced_at TEXT NOT NULL,
            FOREIGN KEY (topic_id) REFERENCES topics(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS flashcards (
            id TEXT PRIMARY KEY,
            document_id TEXT,
            document_name TEXT NOT NULL,
            topic TEXT NOT NULL,
            front TEXT NOT NULL,
            back TEXT NOT NULL,
            explanation TEXT DEFAULT '',
            source_page INTEGER,
            created_at TEXT NOT NULL,
            FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS flashcard_progress (
            flashcard_id TEXT PRIMARY KEY,
            status TEXT NOT NULL DEFAULT 'new',
            review_count INTEGER NOT NULL DEFAULT 0,
            last_reviewed_at TEXT,
            FOREIGN KEY (flashcard_id) REFERENCES flashcards(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            document_id TEXT,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            simple_explanation TEXT DEFAULT '',
            citations_json TEXT DEFAULT '[]',
            follow_ups_json TEXT DEFAULT '[]',
            created_at TEXT NOT NULL,
            FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE SET NULL
        );

        CREATE TABLE IF NOT EXISTS summaries (
            id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL,
            document_name TEXT NOT NULL,
            mode TEXT NOT NULL,
            level TEXT NOT NULL,
            content_markdown TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS learning_activities (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            activity_type TEXT NOT NULL,
            title TEXT NOT NULL,
            details TEXT DEFAULT '',
            document_id TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE SET NULL
        );

        CREATE INDEX IF NOT EXISTS idx_doc_pages_doc_id ON document_pages(document_id);
        CREATE INDEX IF NOT EXISTS idx_quiz_questions_attempt ON quiz_questions(attempt_id);
        CREATE INDEX IF NOT EXISTS idx_question_responses_attempt ON question_responses(attempt_id);
        CREATE INDEX IF NOT EXISTS idx_flashcards_doc ON flashcards(document_id);
        CREATE INDEX IF NOT EXISTS idx_chat_session ON chat_history(session_id);
        CREATE INDEX IF NOT EXISTS idx_activities_created ON learning_activities(created_at);
        """
        with self.connection() as conn:
            conn.executescript(schema_sql)

    # ------------------------------------------------------------------
    # Documents & Pages
    # ------------------------------------------------------------------
    def get_document_by_hash(self, file_hash: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = ?", (file_hash,)
            ).fetchone()
            return self._row_to_dict(row)

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
            return self._row_to_dict(row)

    def list_documents(self, status: str | None = None) -> list[dict[str, Any]]:
        with self.connection() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM documents WHERE status = ? ORDER BY uploaded_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM documents ORDER BY uploaded_at DESC"
                ).fetchall()
            return [dict(r) for r in rows]

    def save_document_record(
        self,
        *,
        document_id: str,
        filename: str,
        file_hash: str,
        file_size_bytes: int,
        file_path: str,
        num_pages: int,
        readable_pages: int,
        chunk_count: int,
        status: str,
        error_message: str = "",
        metadata: dict[str, Any] | None = None,
        pages: list[dict[str, Any]] | None = None,
    ) -> None:
        now = utc_now_iso()
        meta_json = json.dumps(metadata or {})
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, filename, file_hash, file_size_bytes, file_path,
                    num_pages, readable_pages, chunk_count, status,
                    error_message, metadata_json, uploaded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    num_pages = excluded.num_pages,
                    readable_pages = excluded.readable_pages,
                    chunk_count = excluded.chunk_count,
                    status = excluded.status,
                    error_message = excluded.error_message,
                    metadata_json = excluded.metadata_json
                """,
                (
                    document_id,
                    filename,
                    file_hash,
                    file_size_bytes,
                    file_path,
                    num_pages,
                    readable_pages,
                    chunk_count,
                    status,
                    error_message,
                    meta_json,
                    now,
                ),
            )
            if pages:
                conn.execute(
                    "DELETE FROM document_pages WHERE document_id = ?", (document_id,)
                )
                conn.executemany(
                    """
                    INSERT INTO document_pages (
                        document_id, page_number, text_content, char_count, is_empty
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            document_id,
                            int(p["page_number"]),
                            p["text"],
                            int(p["char_count"]),
                            1 if p.get("is_empty") else 0,
                        )
                        for p in pages
                    ],
                )
            if status == "processed":
                conn.execute(
                    """
                    INSERT INTO learning_activities (
                        activity_type, title, details, document_id, created_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        "upload",
                        f"Uploaded {filename}",
                        f"{readable_pages}/{num_pages} readable pages, {chunk_count} chunks indexed",
                        document_id,
                        now,
                    ),
                )

    def get_document_pages(self, document_id: str) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT page_number, text_content, char_count, is_empty
                FROM document_pages
                WHERE document_id = ?
                ORDER BY page_number ASC
                """,
                (document_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_document(self, document_id: str) -> dict[str, Any] | None:
        doc = self.get_document(document_id)
        if not doc:
            return None
        with self.connection() as conn:
            conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        return doc

    # ------------------------------------------------------------------
    # Chat History
    # ------------------------------------------------------------------
    def add_chat_message(
        self,
        *,
        session_id: str,
        role: str,
        content: str,
        document_id: str | None = None,
        simple_explanation: str = "",
        citations: list[dict[str, Any]] | None = None,
        follow_ups: list[str] | None = None,
    ) -> int:
        now = utc_now_iso()
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO chat_history (
                    session_id, document_id, role, content,
                    simple_explanation, citations_json, follow_ups_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    document_id,
                    role,
                    content,
                    simple_explanation,
                    json.dumps(citations or []),
                    json.dumps(follow_ups or []),
                    now,
                ),
            )
            if role == "user":
                conn.execute(
                    """
                    INSERT INTO learning_activities (
                        activity_type, title, details, document_id, created_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        "question",
                        "Asked AI Study Assistant",
                        content[:120],
                        document_id,
                        now,
                    ),
                )
            return int(cur.lastrowid)

    def get_chat_history(self, session_id: str) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM chat_history
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()
            result = []
            for r in rows:
                item = dict(r)
                item["citations"] = json.loads(item.get("citations_json") or "[]")
                item["follow_ups"] = json.loads(item.get("follow_ups_json") or "[]")
                result.append(item)
            return result

    def clear_chat_history(self, session_id: str) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM chat_history WHERE session_id = ?", (session_id,))

    def count_questions_asked(self) -> int:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM chat_history WHERE role = 'user'"
            ).fetchone()
            return int(row["cnt"]) if row else 0

    # ------------------------------------------------------------------
    # Summaries
    # ------------------------------------------------------------------
    def save_summary(
        self,
        *,
        document_id: str,
        document_name: str,
        mode: str,
        level: str,
        content_markdown: str,
    ) -> str:
        summary_id = str(uuid.uuid4())
        now = utc_now_iso()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO summaries (
                    id, document_id, document_name, mode, level, content_markdown, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (summary_id, document_id, document_name, mode, level, content_markdown, now),
            )
            conn.execute(
                """
                INSERT INTO learning_activities (
                    activity_type, title, details, document_id, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    "summary",
                    f"Generated {mode}",
                    f"{document_name} ({level} level)",
                    document_id,
                    now,
                ),
            )
        return summary_id

    def list_summaries(self, document_id: str | None = None) -> list[dict[str, Any]]:
        with self.connection() as conn:
            if document_id:
                rows = conn.execute(
                    "SELECT * FROM summaries WHERE document_id = ? ORDER BY created_at DESC",
                    (document_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM summaries ORDER BY created_at DESC"
                ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Quizzes & Topic Performance
    # ------------------------------------------------------------------
    def _ensure_topic(
        self, conn: sqlite3.Connection, topic_name: str, document_id: str | None, now: str
    ) -> int:
        clean_name = topic_name.strip() or "General"
        row = conn.execute(
            "SELECT id FROM topics WHERE LOWER(name) = LOWER(?)", (clean_name,)
        ).fetchone()
        if row:
            return int(row["id"])
        cur = conn.execute(
            "INSERT INTO topics (name, document_id, created_at) VALUES (?, ?, ?)",
            (clean_name, document_id, now),
        )
        return int(cur.lastrowid)

    def save_quiz_attempt(
        self,
        *,
        document_id: str | None,
        document_name: str,
        topic: str,
        difficulty: str,
        question_type: str,
        questions: list[dict[str, Any]],
        responses: list[dict[str, Any]],
    ) -> str:
        """Persist a completed quiz attempt, its questions, responses, and topic metrics."""
        attempt_id = str(uuid.uuid4())
        now = utc_now_iso()
        total_questions = len(questions)
        correct_count = sum(1 for r in responses if r.get("is_correct"))
        score_pct = round((correct_count / total_questions) * 100.0, 2) if total_questions else 0.0

        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO quiz_attempts (
                    id, document_id, document_name, topic, difficulty, question_type,
                    total_questions, correct_count, score_percentage, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    attempt_id,
                    document_id,
                    document_name,
                    topic,
                    difficulty,
                    question_type,
                    total_questions,
                    correct_count,
                    score_pct,
                    now,
                ),
            )

            for idx, (q, resp) in enumerate(zip(questions, responses), start=1):
                q_id = str(uuid.uuid4())
                q_topic = (q.get("topic") or topic or "General").strip()
                conn.execute(
                    """
                    INSERT INTO quiz_questions (
                        id, attempt_id, question_index, question_text, question_type,
                        options_json, correct_answer, explanation, evaluation_criteria,
                        topic, source_page
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        q_id,
                        attempt_id,
                        idx,
                        q["question"],
                        question_type,
                        json.dumps(q.get("options") or []),
                        q["correct_answer"],
                        q.get("explanation", ""),
                        q.get("evaluation_criteria", ""),
                        q_topic,
                        q.get("source_page"),
                    ),
                )
                is_correct = 1 if resp.get("is_correct") else 0
                conn.execute(
                    """
                    INSERT INTO question_responses (
                        attempt_id, question_id, user_answer, is_correct, score, feedback, answered_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        attempt_id,
                        q_id,
                        str(resp.get("user_answer", "")),
                        is_correct,
                        float(resp.get("score", float(is_correct))),
                        resp.get("feedback", ""),
                        now,
                    ),
                )

                # Update topic_performance atomically
                topic_id = self._ensure_topic(conn, q_topic, document_id, now)
                existing_tp = conn.execute(
                    "SELECT * FROM topic_performance WHERE topic_id = ?", (topic_id,)
                ).fetchone()
                if existing_tp:
                    new_attempts = int(existing_tp["attempts_count"]) + 1
                    new_correct = int(existing_tp["correct_count"]) + is_correct
                    new_incorrect = int(existing_tp["incorrect_count"]) + (1 - is_correct)
                    new_acc = round((new_correct / new_attempts) * 100.0, 2)
                    conn.execute(
                        """
                        UPDATE topic_performance
                        SET attempts_count = ?, correct_count = ?, incorrect_count = ?,
                            accuracy_percentage = ?, last_practiced_at = ?
                        WHERE topic_id = ?
                        """,
                        (new_attempts, new_correct, new_incorrect, new_acc, now, topic_id),
                    )
                else:
                    acc = 100.0 if is_correct else 0.0
                    conn.execute(
                        """
                        INSERT INTO topic_performance (
                            topic_id, topic_name, attempts_count, correct_count,
                            incorrect_count, accuracy_percentage, last_practiced_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (topic_id, q_topic, 1, is_correct, 1 - is_correct, acc, now),
                    )

            conn.execute(
                """
                INSERT INTO learning_activities (
                    activity_type, title, details, document_id, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    "quiz",
                    f"Completed {difficulty} Quiz ({score_pct:.0f}%)",
                    f"{document_name}: {correct_count}/{total_questions} correct",
                    document_id,
                    now,
                ),
            )
        return attempt_id

    def list_quiz_attempts(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM quiz_attempts ORDER BY created_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_quiz_attempt_details(self, attempt_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            attempt = conn.execute(
                "SELECT * FROM quiz_attempts WHERE id = ?", (attempt_id,)
            ).fetchone()
            if not attempt:
                return None
            rows = conn.execute(
                """
                SELECT q.*, r.user_answer, r.is_correct, r.score, r.feedback
                FROM quiz_questions q
                JOIN question_responses r ON r.question_id = q.id
                WHERE q.attempt_id = ?
                ORDER BY q.question_index ASC
                """,
                (attempt_id,),
            ).fetchall()
            items = []
            for r in rows:
                d = dict(r)
                d["options"] = json.loads(d.get("options_json") or "[]")
                items.append(d)
            result = dict(attempt)
            result["items"] = items
            return result

    def list_topic_performance(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM topic_performance
                ORDER BY accuracy_percentage ASC, incorrect_count DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Flashcards
    # ------------------------------------------------------------------
    def save_flashcards(
        self,
        *,
        document_id: str | None,
        document_name: str,
        cards: list[dict[str, Any]],
    ) -> list[str]:
        now = utc_now_iso()
        ids: list[str] = []
        with self.connection() as conn:
            for c in cards:
                card_id = str(uuid.uuid4())
                ids.append(card_id)
                conn.execute(
                    """
                    INSERT INTO flashcards (
                        id, document_id, document_name, topic, front, back,
                        explanation, source_page, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        card_id,
                        document_id,
                        document_name,
                        c.get("topic", "General"),
                        c["front"],
                        c["back"],
                        c.get("explanation", ""),
                        c.get("source_page"),
                        now,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO flashcard_progress (
                        flashcard_id, status, review_count, last_reviewed_at
                    ) VALUES (?, 'new', 0, NULL)
                    """,
                    (card_id,),
                )
            if cards:
                conn.execute(
                    """
                    INSERT INTO learning_activities (
                        activity_type, title, details, document_id, created_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        "flashcard_create",
                        f"Created {len(cards)} flashcards",
                        f"From {document_name}",
                        document_id,
                        now,
                    ),
                )
        return ids

    def list_flashcards(
        self, document_id: str | None = None, status_filter: str | None = None
    ) -> list[dict[str, Any]]:
        query = """
            SELECT f.*, COALESCE(p.status, 'new') AS status,
                   COALESCE(p.review_count, 0) AS review_count,
                   p.last_reviewed_at
            FROM flashcards f
            LEFT JOIN flashcard_progress p ON p.flashcard_id = f.id
        """
        clauses: list[str] = []
        params: list[Any] = []
        if document_id:
            clauses.append("f.document_id = ?")
            params.append(document_id)
        if status_filter:
            clauses.append("COALESCE(p.status, 'new') = ?")
            params.append(status_filter)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += (
            " ORDER BY CASE COALESCE(p.status, 'new') "
            "WHEN 'needs_revision' THEN 0 WHEN 'new' THEN 1 ELSE 2 END, f.created_at DESC"
        )
        with self.connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def update_flashcard_status(self, flashcard_id: str, status: str) -> None:
        if status not in {"new", "understood", "needs_revision"}:
            raise ValueError(f"Invalid flashcard status: {status}")
        now = utc_now_iso()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO flashcard_progress (
                    flashcard_id, status, review_count, last_reviewed_at
                ) VALUES (?, ?, 1, ?)
                ON CONFLICT(flashcard_id) DO UPDATE SET
                    status = excluded.status,
                    review_count = flashcard_progress.review_count + 1,
                    last_reviewed_at = excluded.last_reviewed_at
                """,
                (flashcard_id, status, now),
            )
            card = conn.execute(
                "SELECT topic, document_id FROM flashcards WHERE id = ?", (flashcard_id,)
            ).fetchone()
            if card:
                label = "Mastered flashcard" if status == "understood" else "Marked flashcard for revision"
                conn.execute(
                    """
                    INSERT INTO learning_activities (
                        activity_type, title, details, document_id, created_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    ("flashcard_review", label, card["topic"], card["document_id"], now),
                )

    def delete_flashcard(self, flashcard_id: str) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM flashcards WHERE id = ?", (flashcard_id,))

    # ------------------------------------------------------------------
    # Activities
    # ------------------------------------------------------------------
    def list_recent_activities(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM learning_activities ORDER BY created_at DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
        return dict(row) if row is not None else None
