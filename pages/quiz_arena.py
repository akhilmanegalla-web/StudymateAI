"""Quiz Arena - Interactive AI quiz generator and assessment engine."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.app_context import (
    StudyMateContext,
    navigate_to,
    render_kpi_card,
    render_page_header,
    require_api_key_banner,
)
from src.llm_service import LLMServiceError
from src.quiz_generator import QuizGenerationError


def _reset_quiz_state() -> None:
    for key in (
        "quiz_questions",
        "quiz_meta",
        "quiz_answers",
        "quiz_current_idx",
        "quiz_confirm_submit",
        "quiz_result",
    ):
        st.session_state.pop(key, None)


def render(ctx: StudyMateContext) -> None:
    render_page_header(
        "Quiz Arena",
        "Practice with AI-generated Multiple Choice and Short Answer quizzes grounded in your documents.",
    )

    api_ok = require_api_key_banner(ctx.settings)

    processed_docs = ctx.db.list_documents(status="processed")
    if not processed_docs:
        st.info("No processed documents available. Upload a PDF in **My Documents** to generate quizzes.")
        if st.button("Go to My Documents", key="quiz_goto_docs"):
            navigate_to("My Documents")
        return

    # If a quiz result is ready, show post-submission feedback
    quiz_result = st.session_state.get("quiz_result")
    quiz_questions = st.session_state.get("quiz_questions")
    if quiz_result and quiz_questions:
        _render_quiz_results(quiz_result, quiz_questions)
        return

    # If an active quiz is running, render the one-question-at-a-time runner
    if quiz_questions:
        _render_active_quiz(ctx, quiz_questions)
        return

    # Otherwise render Quiz Configuration
    doc_map = {f"{d['filename']} ({d['readable_pages']} pages)": d for d in processed_docs}
    doc_labels = list(doc_map.keys())
    default_idx = 0
    preselected_id = st.session_state.get("selected_document_id")
    if preselected_id:
        for i, lbl in enumerate(doc_labels):
            if doc_map[lbl]["id"] == preselected_id:
                default_idx = i
                break

    with st.container(border=True):
        st.subheader("Configure Your Quiz")
        c1, c2 = st.columns(2)
        with c1:
            selected_label = st.selectbox("Source Document", doc_labels, index=default_idx)
            selected_doc = doc_map[selected_label]
            topic = st.text_input(
                "Topic Focus (optional)",
                placeholder="e.g., TCP Handshake, Binary Search, Neural Networks...",
            )
        with c2:
            num_questions = st.slider("Number of Questions", min_value=3, max_value=15, value=5)
            d_col, t_col = st.columns(2)
            difficulty = d_col.selectbox("Difficulty Level", ["Easy", "Medium", "Hard"], index=1)
            q_type = t_col.selectbox(
                "Question Type", ["Multiple Choice", "Short Answer"], index=0
            )

        if st.button(
            "Generate Quiz",
            type="primary",
            disabled=not api_ok,
            width="stretch",
            key="start_quiz_btn",
        ):
            with st.spinner("Generating grounded quiz questions..."):
                try:
                    questions = ctx.quiz_generator.generate_quiz(
                        document_id=selected_doc["id"],
                        topic=topic,
                        num_questions=num_questions,
                        difficulty=difficulty,
                        question_type=q_type,
                    )
                    st.session_state["quiz_questions"] = questions
                    st.session_state["quiz_meta"] = {
                        "document_id": selected_doc["id"],
                        "document_name": selected_doc["filename"],
                        "topic": topic.strip() or "Comprehensive",
                        "difficulty": difficulty,
                        "question_type": q_type,
                    }
                    st.session_state["quiz_answers"] = {}
                    st.session_state["quiz_current_idx"] = 0
                    st.session_state["quiz_confirm_submit"] = False
                    st.rerun()
                except (QuizGenerationError, LLMServiceError) as exc:
                    st.error(str(exc))


def _render_active_quiz(ctx: StudyMateContext, questions: list[dict]) -> None:
    meta = st.session_state["quiz_meta"]
    answers: dict[int, str] = st.session_state.setdefault("quiz_answers", {})
    idx = int(st.session_state.get("quiz_current_idx", 0))
    idx = max(0, min(idx, len(questions) - 1))
    total = len(questions)
    q = questions[idx]

    top_l, top_r = st.columns([4, 1])
    with top_l:
        st.caption(
            f"**{meta['document_name']}** · {meta['difficulty']} · {meta['question_type']} · Topic: {q.get('topic', 'General')}"
        )
    with top_r:
        if st.button("Exit Quiz", key="exit_quiz_btn", width="stretch"):
            _reset_quiz_state()
            st.rerun()

    st.progress((idx + 1) / total, text=f"Question {idx + 1} of {total}")

    with st.container(border=True):
        st.markdown(f"#### Q{idx + 1}. {q['question']}")
        if meta["question_type"] == "Multiple Choice":
            options = q["options"]
            current_ans = answers.get(idx)
            selected_idx = options.index(current_ans) if current_ans in options else None
            choice = st.radio(
                "Select one answer:",
                options=options,
                index=selected_idx,
                key=f"quiz_radio_{idx}",
            )
            if choice is not None:
                answers[idx] = choice
        else:
            val = st.text_area(
                "Your Answer:",
                value=answers.get(idx, ""),
                height=140,
                placeholder="Type your concise answer based on the study material...",
                key=f"quiz_text_{idx}",
            )
            answers[idx] = val

    answered_count = sum(1 for i in range(total) if str(answers.get(i, "")).strip())
    st.caption(f"Answered {answered_count} of {total} question(s).")

    nav1, nav2, nav3 = st.columns([1, 1, 1.4])
    with nav1:
        if st.button("Previous", disabled=(idx == 0), width="stretch", key="quiz_prev"):
            st.session_state["quiz_current_idx"] = idx - 1
            st.session_state["quiz_confirm_submit"] = False
            st.rerun()
    with nav2:
        if st.button(
            "Next", disabled=(idx == total - 1), width="stretch", key="quiz_next"
        ):
            st.session_state["quiz_current_idx"] = idx + 1
            st.session_state["quiz_confirm_submit"] = False
            st.rerun()
    with nav3:
        if st.button("Submit Quiz", type="primary", width="stretch", key="quiz_submit_req"):
            st.session_state["quiz_confirm_submit"] = True

    if st.session_state.get("quiz_confirm_submit"):
        unanswered = total - answered_count
        warn_extra = f" You still have {unanswered} unanswered question(s)." if unanswered else ""
        st.warning(f"Ready to submit your quiz?{warn_extra} Answers cannot be changed after submission.")
        c_yes, c_no = st.columns(2)
        if c_yes.button("Confirm & Submit Quiz", type="primary", width="stretch", key="quiz_submit_confirm"):
            with st.spinner("Evaluating your answers and saving progress..."):
                result = ctx.quiz_generator.grade_and_save_attempt(
                    document_id=meta["document_id"],
                    document_name=meta["document_name"],
                    topic=meta["topic"],
                    difficulty=meta["difficulty"],
                    question_type=meta["question_type"],
                    questions=questions,
                    user_answers=answers,
                )
                st.session_state["quiz_result"] = result
                st.session_state["quiz_confirm_submit"] = False
                st.rerun()
        if c_no.button("Continue Reviewing", width="stretch", key="quiz_submit_cancel"):
            st.session_state["quiz_confirm_submit"] = False
            st.rerun()


def _render_quiz_results(result: dict, questions: list[dict]) -> None:
    st.subheader("Quiz Results")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Score", f"{result['score_percentage']:.1f}%", "Final percentage")
    with c2:
        render_kpi_card("Total Questions", str(result["total_questions"]), "Attempt saved")
    with c3:
        render_kpi_card("Correct", str(result["correct_count"]), "Questions mastered")
    with c4:
        render_kpi_card("Incorrect", str(result["incorrect_count"]), "For revision")

    st.markdown("")

    # Topic breakdown
    topic_rows = []
    for topic_name, st_dict in result.get("topic_stats", {}).items():
        acc = (st_dict["correct"] / st_dict["total"]) * 100.0 if st_dict["total"] else 0.0
        topic_rows.append(
            {
                "Topic": topic_name,
                "Correct": st_dict["correct"],
                "Total": st_dict["total"],
                "Accuracy (%)": round(acc, 1),
            }
        )
    if topic_rows:
        st.markdown("**Topic-wise Performance**")
        st.dataframe(pd.DataFrame(topic_rows), width="stretch", hide_index=True)

    if result.get("weak_areas"):
        st.warning(
            "Areas requiring improvement: **" + ", ".join(result["weak_areas"]) + "**"
        )
    else:
        st.success("Great job! You scored at or above 70% across all topics in this quiz.")

    st.markdown("### Answer Explanations")
    for idx, (q, resp) in enumerate(zip(questions, result["responses"]), start=1):
        status_label = "Correct" if resp["is_correct"] else "Incorrect"
        badge_cls = "sm-badge-success" if resp["is_correct"] else "sm-badge-danger"
        page_txt = f" · Source: Page {q['source_page']}" if q.get("source_page") else ""
        with st.container(border=True):
            st.markdown(
                f"**Q{idx}. {q['question']}** &nbsp; "
                f'<span class="sm-badge {badge_cls}">{status_label}</span>',
                unsafe_allow_html=True,
            )
            st.caption(f"Topic: {q.get('topic', 'General')}{page_txt}")
            st.markdown(f"- **Your Answer:** {resp['user_answer'] or '*(No answer)*'}")
            st.markdown(f"- **Expected / Correct Answer:** {q['correct_answer']}")
            st.markdown(f"- **Explanation:** {resp.get('feedback') or q.get('explanation', '')}")

    b1, b2 = st.columns(2)
    with b1:
        if st.button("Take Another Quiz", type="primary", width="stretch", key="quiz_new"):
            _reset_quiz_state()
            st.rerun()
    with b2:
        if st.button("View Learning Analytics", width="stretch", key="quiz_to_analytics"):
            _reset_quiz_state()
            navigate_to("Learning Analytics")
