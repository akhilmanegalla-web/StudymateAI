"""Learning Analytics - Deep performance tracking and quiz history review."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.app_context import StudyMateContext, render_kpi_card, render_page_header


def render(ctx: StudyMateContext) -> None:
    render_page_header(
        "Learning Analytics",
        "Connect quiz results, topic accuracy, and flashcard mastery to identify weak areas and track improvement.",
    )

    snapshot = ctx.analytics.get_snapshot()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Total Quizzes", str(snapshot.total_quizzes), "Completed sessions")
    with k2:
        avg_str = f"{snapshot.average_quiz_score:.1f}%" if snapshot.total_quizzes else "—"
        render_kpi_card("Average Score", avg_str, "Overall quiz accuracy")
    with k3:
        render_kpi_card("Strong Topics", str(len(snapshot.strong_topics)), "Accuracy ≥ 75%")
    with k4:
        render_kpi_card("Weak Topics", str(len(snapshot.weak_topics)), "Accuracy < 70%")

    st.markdown("")

    if snapshot.total_quizzes == 0 and snapshot.total_flashcards == 0:
        st.info(
            "Complete at least one quiz in **Quiz Arena** or study **Flashcards** to unlock detailed performance analytics."
        )
        return

    # Personalized Recommendations
    with st.container(border=True):
        st.subheader("Personalized Study Recommendations")
        for rec in snapshot.recommendations:
            st.markdown(f"- {rec}")

    # Topic mastery breakdown
    col_strong, col_weak = st.columns(2)
    with col_strong:
        st.subheader("Strong Topics")
        if snapshot.strong_topics:
            for st_item in snapshot.strong_topics:
                st.markdown(
                    f'<div class="sm-card">'
                    f'<span class="sm-badge sm-badge-success">Strong</span> '
                    f'<strong>{st_item["topic_name"]}</strong> — '
                    f'{st_item["accuracy_percentage"]:.1f}% '
                    f'({st_item["correct_count"]}/{st_item["attempts_count"]} correct)'
                    f"</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No strong topics recorded yet (≥75% accuracy).")

    with col_weak:
        st.subheader("Topics Needing Improvement")
        if snapshot.weak_topics:
            for wt_item in snapshot.weak_topics:
                st.markdown(
                    f'<div class="sm-card">'
                    f'<span class="sm-badge sm-badge-warning">Needs Practice</span> '
                    f'<strong>{wt_item["topic_name"]}</strong> — '
                    f'{wt_item["accuracy_percentage"]:.1f}% '
                    f'({wt_item["incorrect_count"]} incorrect of {wt_item["attempts_count"]})'
                    f"</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No weak topics detected.")

    # Charts
    if snapshot.all_topics:
        st.subheader("Correct vs Incorrect Responses by Topic")
        df_t = pd.DataFrame(snapshot.all_topics)
        fig = go.Figure(
            data=[
                go.Bar(name="Correct", x=df_t["topic_name"], y=df_t["correct_count"], marker_color="#10B981"),
                go.Bar(name="Incorrect", x=df_t["topic_name"], y=df_t["incorrect_count"], marker_color="#EF4444"),
            ]
        )
        fig.update_layout(
            barmode="stack",
            margin=dict(l=10, r=10, t=20, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=340,
        )
        st.plotly_chart(fig, width="stretch")

    if snapshot.quiz_attempts:
        st.subheader("Quiz Attempt History")
        df_attempts = pd.DataFrame(snapshot.quiz_attempts)
        fig_trend = px.area(
            df_attempts.iloc[::-1],
            x="created_at",
            y="score_percentage",
            markers=True,
            labels={"created_at": "Attempt Timestamp", "score_percentage": "Score (%)"},
        )
        fig_trend.update_layout(
            yaxis_range=[0, 105],
            margin=dict(l=10, r=10, t=20, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=280,
        )
        st.plotly_chart(fig_trend, width="stretch")

        for att in snapshot.quiz_attempts[:15]:
            ts = str(att.get("created_at", ""))[:19].replace("T", " ")
            header = (
                f"{att['document_name']} | {att['difficulty']} {att['question_type']} | "
                f"Score: {att['score_percentage']:.1f}% ({att['correct_count']}/{att['total_questions']}) · {ts} UTC"
            )
            with st.expander(header):
                details = ctx.db.get_quiz_attempt_details(att["id"])
                if details:
                    for item in details["items"]:
                        mark = "✅" if item["is_correct"] else "❌"
                        page_txt = f" (Page {item['source_page']})" if item.get("source_page") else ""
                        st.markdown(
                            f"{mark} **Q{item['question_index']}. {item['question_text']}** "
                            f"— *Topic: {item['topic']}{page_txt}*"
                        )
                        st.caption(
                            f"Your answer: {item['user_answer'] or '(blank)'} | "
                            f"Expected: {item['correct_answer']}"
                        )
