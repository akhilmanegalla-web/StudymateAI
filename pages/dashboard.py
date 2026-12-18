"""Dashboard page displaying real learning metrics, charts, and quick actions."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.app_context import (
    StudyMateContext,
    navigate_to,
    render_kpi_card,
    render_page_header,
)


def render(ctx: StudyMateContext) -> None:
    render_page_header(
        "Student Dashboard",
        "Track your study materials, quiz mastery, weak topics, and personalized revision plan.",
    )

    snapshot = ctx.analytics.get_snapshot()

    # Quick Action Cards
    st.subheader("Quick Actions")
    qa_cols = st.columns(5)
    actions = [
        ("Upload Study Material", "Add PDFs to index", "My Documents", "qa_upload"),
        ("Ask AI", "Grounded Q&A & citations", "AI Study Assistant", "qa_ask"),
        ("Generate Summary", "Topic notes & revisions", "Smart Summaries", "qa_summary"),
        ("Start Quiz", "Test your understanding", "Quiz Arena", "qa_quiz"),
        ("Revise Flashcards", "Active recall practice", "Flashcards", "qa_flashcards"),
    ]
    for col, (label, desc, target, key) in zip(qa_cols, actions):
        with col:
            st.markdown(
                f'<div class="sm-card"><div class="sm-card-title">{label}</div>'
                f'<div style="font-size:0.82rem;opacity:0.75;">{desc}</div></div>',
                unsafe_allow_html=True,
            )
            if st.button(label, key=key, width="stretch"):
                navigate_to(target)

    st.markdown("---")

    # Real KPI Metrics
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card(
            "Uploaded PDFs",
            str(snapshot.total_documents),
            f"{snapshot.processed_documents} indexed & ready",
        )
    with k2:
        render_kpi_card(
            "Questions Asked",
            str(snapshot.questions_asked),
            "Grounded RAG queries",
        )
    with k3:
        render_kpi_card(
            "Quizzes Attempted",
            str(snapshot.total_quizzes),
            "Completed assessments",
        )
    with k4:
        avg_str = f"{snapshot.average_quiz_score:.1f}%" if snapshot.total_quizzes else "—"
        render_kpi_card(
            "Average Quiz Score",
            avg_str,
            "Across all attempts",
        )
    with k5:
        render_kpi_card(
            "Learning Progress",
            f"{snapshot.learning_progress_pct:.0f}%",
            f"{snapshot.mastered_flashcards}/{snapshot.total_flashcards} cards mastered",
        )

    st.markdown("")

    # New User Empty State
    if (
        snapshot.total_documents == 0
        and snapshot.total_quizzes == 0
        and snapshot.questions_asked == 0
    ):
        st.info(
            "### Welcome to AI StudyMate!\n"
            "Get started in 3 quick steps:\n"
            "1. Configure your **Gemini API Key** in **Settings** (or `.env`).\n"
            "2. Upload one or more lecture notes or textbooks in **My Documents**.\n"
            "3. Ask questions in **AI Study Assistant**, generate **Smart Summaries**, "
            "or test yourself in **Quiz Arena** and **Flashcards**."
        )
        return

    # Visual Analytics Row 1: Quiz Performance & Learning Activity
    c_left, c_right = st.columns(2)

    with c_left:
        st.subheader("Quiz Performance Trend")
        if snapshot.quiz_attempts:
            df_quiz = pd.DataFrame(list(reversed(snapshot.quiz_attempts)))
            df_quiz["attempt_num"] = range(1, len(df_quiz) + 1)
            fig = px.line(
                df_quiz,
                x="attempt_num",
                y="score_percentage",
                markers=True,
                hover_data=["document_name", "difficulty", "correct_count", "total_questions"],
                labels={"attempt_num": "Attempt #", "score_percentage": "Score (%)"},
            )
            fig.update_layout(
                yaxis_range=[0, 105],
                margin=dict(l=10, r=10, t=20, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=300,
            )
            fig.update_traces(line_color="#4F46E5", marker_size=8)
            st.plotly_chart(fig, width="stretch")
        else:
            st.caption("Complete a quiz in Quiz Arena to see your score trend here.")

    with c_right:
        st.subheader("Learning Activity")
        if snapshot.daily_activity:
            df_act = pd.DataFrame(snapshot.daily_activity)
            fig_act = px.bar(
                df_act,
                x="date",
                y="activities",
                labels={"date": "Date", "activities": "Study Actions"},
            )
            fig_act.update_layout(
                margin=dict(l=10, r=10, t=20, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=300,
            )
            fig_act.update_traces(marker_color="#0EA5E9")
            st.plotly_chart(fig_act, width="stretch")
        else:
            st.caption("Your daily study actions will appear here as you learn.")

    # Visual Analytics Row 2: Topic Performance & Recommendations
    c_topic, c_rec = st.columns([3, 2])

    with c_topic:
        st.subheader("Topic-wise Performance")
        if snapshot.all_topics:
            df_topics = pd.DataFrame(snapshot.all_topics)
            fig_topic = px.bar(
                df_topics,
                x="accuracy_percentage",
                y="topic_name",
                orientation="h",
                color="accuracy_percentage",
                color_continuous_scale=["#EF4444", "#F59E0B", "#10B981"],
                range_color=[0, 100],
                hover_data=["attempts_count", "correct_count", "incorrect_count"],
                labels={"accuracy_percentage": "Accuracy (%)", "topic_name": "Topic"},
            )
            fig_topic.update_layout(
                xaxis_range=[0, 105],
                margin=dict(l=10, r=10, t=20, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                coloraxis_showscale=False,
                height=max(260, len(df_topics) * 38),
            )
            st.plotly_chart(fig_topic, width="stretch")
        else:
            st.caption("Topic accuracy appears after you submit quizzes.")

    with c_rec:
        st.subheader("Weak Topics & Recommendations")
        if snapshot.weak_topics:
            for wt in snapshot.weak_topics[:4]:
                st.markdown(
                    f'<div class="sm-card">'
                    f'<span class="sm-badge sm-badge-warning">Needs Revision</span> '
                    f'<strong>{wt["topic_name"]}</strong><br/>'
                    f'<span style="font-size:0.84rem;opacity:0.8;">'
                    f'Accuracy: {wt["accuracy_percentage"]:.0f}% '
                    f'({wt["correct_count"]}/{wt["attempts_count"]} correct)</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No weak topics detected yet.")

        st.markdown("**Recommended Study Actions**")
        for rec in snapshot.recommendations:
            st.markdown(f"- {rec}")

    # Recent Learning History
    st.subheader("Recent Learning History")
    if snapshot.recent_activities:
        for act in snapshot.recent_activities[:8]:
            ts = str(act.get("created_at", ""))[:19].replace("T", " ")
            st.markdown(
                f"- **{act['title']}** — {act.get('details', '')} "
                f"<span style='opacity:0.65;font-size:0.8rem;'>({ts} UTC)</span>",
                unsafe_allow_html=True,
            )
    else:
        st.caption("No recent activity recorded yet.")
