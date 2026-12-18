"""AI quiz generation, validation, and grading service."""

from __future__ import annotations

import logging
import re
from typing import Any

from config.prompts import QUIZ_GENERATION_SYSTEM_PROMPT, SHORT_ANSWER_EVAL_PROMPT
from src.database import DatabaseManager
from src.llm_service import LLMService, LLMServiceError
from src.retrieval import RetrievalService

logger = logging.getLogger("studymate.quiz")


class QuizGenerationError(Exception):
    """Raised when quiz generation or validation fails."""


class QuizGenerator:
    """Generates grounded MCQ and Short Answer quizzes and evaluates student attempts."""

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

    def generate_quiz(
        self,
        *,
        document_id: str,
        topic: str = "",
        num_questions: int = 5,
        difficulty: str = "Medium",
        question_type: str = "Multiple Choice",
    ) -> list[dict[str, Any]]:
        """Generate validated quiz questions grounded in the selected document."""
        doc = self.db.get_document(document_id)
        if not doc:
            raise QuizGenerationError("Selected document was not found.")
        if doc.get("status") != "processed":
            raise QuizGenerationError(
                f"Document '{doc.get('filename')}' is not processed for quizzes yet."
            )

        context_text, valid_pages = self._build_study_context(
            document_id=document_id, topic=topic
        )
        if not context_text.strip():
            raise QuizGenerationError("No readable content found to generate quiz questions.")

        topic_clause = (
            f'Focus specifically on the topic: "{topic.strip()}".'
            if topic.strip()
            else "Cover key concepts evenly across the provided study material."
        )

        if question_type == "Multiple Choice":
            schema_desc = """Return a JSON object:
{
  "questions": [
    {
      "question": "Clear question text",
      "options": ["Option A text", "Option B text", "Option C text", "Option D text"],
      "correct_answer": "Exact text of the single correct option (must match one of the 4 options)",
      "explanation": "Why the answer is correct based on the document",
      "topic": "Short topic label (2-4 words)",
      "source_page": 1
    }
  ]
}"""
        else:
            schema_desc = """Return a JSON object:
{
  "questions": [
    {
      "question": "Clear short-answer question",
      "correct_answer": "Concise expected answer from the document",
      "evaluation_criteria": "Key concepts or points required for full credit",
      "explanation": "Brief explanation referencing the document",
      "topic": "Short topic label (2-4 words)",
      "source_page": 1
    }
  ]
}"""

        user_prompt = (
            f'Document: "{doc["filename"]}"\n'
            f"Number of questions: {num_questions}\n"
            f"Difficulty: {difficulty}\n"
            f"Question type: {question_type}\n"
            f"{topic_clause}\n\n"
            f"{schema_desc}\n\n"
            f"Study Material:\n{context_text}"
        )

        raw = self.llm_service.generate_json(
            system_prompt=QUIZ_GENERATION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.3,
        )
        questions = self._validate_questions(
            raw=raw,
            question_type=question_type,
            valid_pages=valid_pages,
            fallback_topic=topic.strip() or "General",
        )
        if not questions:
            raise QuizGenerationError(
                "The AI response did not contain valid quiz questions. Please try again."
            )
        return questions[:num_questions]

    def grade_and_save_attempt(
        self,
        *,
        document_id: str,
        document_name: str,
        topic: str,
        difficulty: str,
        question_type: str,
        questions: list[dict[str, Any]],
        user_answers: dict[int, str],
    ) -> dict[str, Any]:
        """Evaluate all answers, persist the quiz attempt in SQLite, and return full feedback."""
        responses: list[dict[str, Any]] = []
        topic_stats: dict[str, dict[str, int]] = {}

        for idx, q in enumerate(questions):
            ans = str(user_answers.get(idx, "")).strip()
            if question_type == "Multiple Choice":
                is_correct = ans.lower() == str(q["correct_answer"]).strip().lower()
                score = 1.0 if is_correct else 0.0
                feedback = q.get("explanation", "")
            else:
                eval_res = self._evaluate_short_answer(q, ans)
                is_correct = bool(eval_res["is_correct"])
                score = float(eval_res["score"])
                feedback = str(eval_res["feedback"])

            responses.append(
                {
                    "user_answer": ans,
                    "is_correct": is_correct,
                    "score": score,
                    "feedback": feedback,
                }
            )

            q_topic = str(q.get("topic") or topic or "General").strip()
            bucket = topic_stats.setdefault(q_topic, {"correct": 0, "total": 0})
            bucket["total"] += 1
            if is_correct:
                bucket["correct"] += 1

        attempt_id = self.db.save_quiz_attempt(
            document_id=document_id,
            document_name=document_name,
            topic=topic,
            difficulty=difficulty,
            question_type=question_type,
            questions=questions,
            responses=responses,
        )

        total = len(questions)
        correct_count = sum(1 for r in responses if r["is_correct"])
        pct = round((correct_count / total) * 100.0, 2) if total else 0.0
        weak_areas = [
            t for t, st in topic_stats.items() if (st["correct"] / st["total"]) < 0.7
        ]

        return {
            "attempt_id": attempt_id,
            "total_questions": total,
            "correct_count": correct_count,
            "incorrect_count": total - correct_count,
            "score_percentage": pct,
            "responses": responses,
            "topic_stats": topic_stats,
            "weak_areas": weak_areas,
        }

    def _evaluate_short_answer(
        self, question: dict[str, Any], student_answer: str
    ) -> dict[str, Any]:
        if not student_answer:
            return {
                "is_correct": False,
                "score": 0.0,
                "feedback": "No answer was submitted.",
            }
        try:
            prompt = SHORT_ANSWER_EVAL_PROMPT.format(
                question=question["question"],
                expected_answer=question["correct_answer"],
                criteria=question.get("evaluation_criteria", ""),
                student_answer=student_answer,
            )
            res = self.llm_service.generate_json(
                system_prompt="Return concise, fair JSON grading for a student answer.",
                user_prompt=prompt,
                temperature=0.1,
            )
            if isinstance(res, dict) and "is_correct" in res:
                score = max(0.0, min(1.0, float(res.get("score", 0.0))))
                return {
                    "is_correct": bool(res["is_correct"]) or score >= 0.7,
                    "score": score,
                    "feedback": str(res.get("feedback") or question.get("explanation", "")),
                }
        except (LLMServiceError, ValueError, TypeError) as exc:
            logger.warning("Falling back to lexical short-answer grading: %s", exc)

        # Deterministic keyword-overlap fallback
        expected_tokens = {
            w for w in re.findall(r"[a-z0-9]+", question["correct_answer"].lower()) if len(w) > 3
        }
        student_tokens = {
            w for w in re.findall(r"[a-z0-9]+", student_answer.lower()) if len(w) > 3
        }
        overlap = (
            len(expected_tokens & student_tokens) / len(expected_tokens)
            if expected_tokens
            else 0.0
        )
        is_ok = overlap >= 0.45
        return {
            "is_correct": is_ok,
            "score": round(min(1.0, overlap), 2),
            "feedback": question.get("explanation")
            or f"Key concept overlap: {overlap * 100:.0f}%.",
        }

    def _build_study_context(
        self, *, document_id: str, topic: str, max_chars: int = 16000
    ) -> tuple[str, set[int]]:
        pages = [
            p
            for p in self.db.get_document_pages(document_id)
            if not p.get("is_empty") and str(p.get("text_content", "")).strip()
        ]
        valid_pages = {int(p["page_number"]) for p in pages}

        if topic.strip() and self.retrieval_service is not None:
            try:
                res = self.retrieval_service.retrieve(
                    topic.strip(), document_id=document_id, top_k=10, similarity_threshold=0.2
                )
                if res.chunks:
                    blocks = [
                        f"[Page {c.page_number}]\n{c.text}" for c in res.chunks
                    ]
                    return "\n\n".join(blocks)[:max_chars], valid_pages
            except Exception as exc:
                logger.warning("Topic retrieval fallback to page scan: %s", exc)

        # Sample evenly across readable pages so long docs are covered
        blocks: list[str] = []
        total_len = 0
        if not pages:
            return "", set()

        step = max(1, len(pages) // 12)
        sampled = pages[::step]
        for p in sampled:
            block = f"[Page {p['page_number']}]\n{p['text_content'].strip()}"
            if total_len + len(block) > max_chars and blocks:
                break
            blocks.append(block)
            total_len += len(block)
        return "\n\n".join(blocks), valid_pages

    @staticmethod
    def _validate_questions(
        *,
        raw: Any,
        question_type: str,
        valid_pages: set[int],
        fallback_topic: str,
    ) -> list[dict[str, Any]]:
        if isinstance(raw, dict):
            candidates = raw.get("questions") or []
        elif isinstance(raw, list):
            candidates = raw
        else:
            return []

        validated: list[dict[str, Any]] = []
        for item in candidates:
            if not isinstance(item, dict):
                continue
            q_text = str(item.get("question") or "").strip()
            correct = str(item.get("correct_answer") or "").strip()
            if not q_text or not correct:
                continue

            try:
                page = int(item.get("source_page")) if item.get("source_page") is not None else None
            except (TypeError, ValueError):
                page = None
            if page is not None and valid_pages and page not in valid_pages:
                page = min(valid_pages, key=lambda vp: abs(vp - page))

            topic_label = str(item.get("topic") or fallback_topic).strip() or fallback_topic
            explanation = str(item.get("explanation") or "").strip()

            if question_type == "Multiple Choice":
                raw_opts = item.get("options") or []
                options = [str(o).strip() for o in raw_opts if str(o).strip()]
                # Deduplicate preserving order
                dedup_opts = list(dict.fromkeys(options))
                if len(dedup_opts) != 4:
                    continue
                # Normalize letter answers like "A" / "B" / "Option A"
                matched_correct = QuizGenerator._resolve_mcq_answer(correct, dedup_opts)
                if not matched_correct:
                    continue
                validated.append(
                    {
                        "question": q_text,
                        "options": dedup_opts,
                        "correct_answer": matched_correct,
                        "explanation": explanation or f"Correct answer: {matched_correct}",
                        "topic": topic_label,
                        "source_page": page,
                    }
                )
            else:
                validated.append(
                    {
                        "question": q_text,
                        "options": [],
                        "correct_answer": correct,
                        "evaluation_criteria": str(
                            item.get("evaluation_criteria") or ""
                        ).strip(),
                        "explanation": explanation or f"Expected answer: {correct}",
                        "topic": topic_label,
                        "source_page": page,
                    }
                )
        return validated

    @staticmethod
    def _resolve_mcq_answer(correct: str, options: list[str]) -> str | None:
        for opt in options:
            if opt.lower() == correct.lower():
                return opt
        letter_map = {"a": 0, "b": 1, "c": 2, "d": 3}
        cleaned = re.sub(r"^option\s+", "", correct.strip().lower()).rstrip(".)")
        if cleaned in letter_map:
            return options[letter_map[cleaned]]
        return None
