"""Learning progress computation and personalized study recommendations."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from src.database import DatabaseManager


@dataclass
class DashboardSnapshot:
    """Aggregated real student metrics for Dashboard and Learning Analytics."""

    total_documents: int
    processed_documents: int
    questions_asked: int
    total_quizzes: int
    average_quiz_score: float
    total_flashcards: int
    mastered_flashcards: int
    revision_flashcards: int
    learning_progress_pct: float
    weak_topics: list[dict[str, Any]] = field(default_factory=list)
    strong_topics: list[dict[str, Any]] = field(default_factory=list)
    all_topics: list[dict[str, Any]] = field(default_factory=list)
    recommended_topics: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    quiz_attempts: list[dict[str, Any]] = field(default_factory=list)
    recent_activities: list[dict[str, Any]] = field(default_factory=list)
    daily_activity: list[dict[str, Any]] = field(default_factory=list)


class LearningAnalytics:
    """Derives real progress metrics, weak topics, and study recommendations from SQLite."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def get_snapshot(self) -> DashboardSnapshot:
        """Compute an up-to-date analytics snapshot strictly from persisted database state."""
        docs = self.db.list_documents()
        processed_docs = [d for d in docs if d.get("status") == "processed"]
        questions_asked = self.db.count_questions_asked()
        quiz_attempts = self.db.list_quiz_attempts()
        topic_perf = self.db.list_topic_performance()
        flashcards = self.db.list_flashcards()
        recent_activities = self.db.list_recent_activities(limit=25)

        total_quizzes = len(quiz_attempts)
        avg_score = (
            round(
                sum(float(a["score_percentage"]) for a in quiz_attempts) / total_quizzes,
                1,
            )
            if total_quizzes
            else 0.0
        )

        total_cards = len(flashcards)
        mastered_cards = sum(1 for c in flashcards if c.get("status") == "understood")
        revision_cards = sum(1 for c in flashcards if c.get("status") == "needs_revision")

        # Identify weak (<70% accuracy or repeated incorrect answers) and strong (>=75%) topics
        weak_topics = [
            t
            for t in topic_perf
            if float(t["accuracy_percentage"]) < 70.0 or int(t["incorrect_count"]) >= 2
            and float(t["accuracy_percentage"]) < 80.0
        ]
        weak_topics.sort(
            key=lambda t: (float(t["accuracy_percentage"]), -int(t["incorrect_count"]))
        )

        strong_topics = [
            t
            for t in topic_perf
            if float(t["accuracy_percentage"]) >= 75.0 and int(t["attempts_count"]) >= 1
        ]
        strong_topics.sort(
            key=lambda t: (-float(t["accuracy_percentage"]), -int(t["attempts_count"]))
        )

        # Composite real learning progress (0% if user has no activity)
        progress_components: list[float] = []
        if processed_docs:
            engaged_docs = {
                a.get("document_id") for a in quiz_attempts if a.get("document_id")
            }
            doc_engagement = min(100.0, (len(engaged_docs) / len(processed_docs)) * 100.0)
            progress_components.append(doc_engagement)
        if total_quizzes > 0:
            progress_components.append(avg_score)
        if total_cards > 0:
            progress_components.append((mastered_cards / total_cards) * 100.0)

        learning_progress_pct = (
            round(sum(progress_components) / len(progress_components), 1)
            if progress_components
            else 0.0
        )

        recommended_topics = [t["topic_name"] for t in weak_topics[:5]]
        recommendations = self._build_recommendations(
            processed_docs=processed_docs,
            quiz_attempts=quiz_attempts,
            weak_topics=weak_topics,
            strong_topics=strong_topics,
            revision_cards=revision_cards,
        )

        # Aggregate daily activity counts from real activity timestamps
        day_counter: Counter[str] = Counter()
        for act in self.db.list_recent_activities(limit=200):
            ts = str(act.get("created_at") or "")
            if len(ts) >= 10:
                day_counter[ts[:10]] += 1
        daily_activity = [
            {"date": day, "activities": count}
            for day, count in sorted(day_counter.items())
        ]

        return DashboardSnapshot(
            total_documents=len(docs),
            processed_documents=len(processed_docs),
            questions_asked=questions_asked,
            total_quizzes=total_quizzes,
            average_quiz_score=avg_score,
            total_flashcards=total_cards,
            mastered_flashcards=mastered_cards,
            revision_flashcards=revision_cards,
            learning_progress_pct=learning_progress_pct,
            weak_topics=weak_topics,
            strong_topics=strong_topics,
            all_topics=topic_perf,
            recommended_topics=recommended_topics,
            recommendations=recommendations,
            quiz_attempts=quiz_attempts,
            recent_activities=recent_activities,
            daily_activity=daily_activity,
        )

    @staticmethod
    def _build_recommendations(
        *,
        processed_docs: list[dict[str, Any]],
        quiz_attempts: list[dict[str, Any]],
        weak_topics: list[dict[str, Any]],
        strong_topics: list[dict[str, Any]],
        revision_cards: int,
    ) -> list[str]:
        recs: list[str] = []

        if not processed_docs:
            recs.append(
                "Upload your first study PDF in My Documents to unlock grounded Q&A, summaries, quizzes, and flashcards."
            )
            return recs

        for wt in weak_topics[:3]:
            recs.append(
                f"You need more practice with {wt['topic_name']} "
                f"({wt['accuracy_percentage']:.0f}% accuracy across {wt['attempts_count']} question(s))."
            )

        if revision_cards > 0:
            recs.append(
                f"You have {revision_cards} flashcard(s) marked for revision. Review them in the Flashcards arena."
            )

        # Trend analysis when at least 2 quizzes have been completed
        if len(quiz_attempts) >= 2:
            chronological = list(reversed(quiz_attempts))  # oldest -> newest
            mid = len(chronological) // 2
            early_avg = sum(float(a["score_percentage"]) for a in chronological[:mid]) / mid
            recent_avg = sum(float(a["score_percentage"]) for a in chronological[mid:]) / (
                len(chronological) - mid
            )
            delta = recent_avg - early_avg
            if delta >= 5.0:
                recs.append(
                    f"Your recent quiz average improved by {delta:.1f}% (from {early_avg:.0f}% to {recent_avg:.0f}%). Keep up the momentum!"
                )
            elif delta <= -5.0:
                recs.append(
                    f"Your recent quiz average dipped by {abs(delta):.1f}%. Revisit Smart Summaries before your next quiz."
                )

        if strong_topics and not weak_topics:
            top = strong_topics[0]
            recs.append(
                f"Strong mastery in {top['topic_name']} ({top['accuracy_percentage']:.0f}% accuracy). Try a Hard difficulty quiz next."
            )

        quizzed_doc_ids = {a.get("document_id") for a in quiz_attempts if a.get("document_id")}
        unquizzed = [d["filename"] for d in processed_docs if d["id"] not in quizzed_doc_ids]
        if unquizzed:
            recs.append(
                f"Take a diagnostic quiz on '{unquizzed[0]}' to measure your topic mastery."
            )

        if not recs:
            recs.append(
                "Ask questions in AI Study Assistant or generate a quiz to build your personalized study profile."
            )
        return recs
