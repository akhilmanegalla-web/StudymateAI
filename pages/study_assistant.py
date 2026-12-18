"""AI Study Assistant - Grounded RAG Q&A chat interface."""

from __future__ import annotations

import uuid

import streamlit as st

from src.app_context import (
    StudyMateContext,
    navigate_to,
    render_page_header,
    require_api_key_banner,
)
from src.embeddings import EmbeddingError
from src.llm_service import LLMServiceError
from src.vector_store import VectorStoreError


def _get_chat_session_id() -> str:
    if "chat_session_id" not in st.session_state:
        st.session_state["chat_session_id"] = "default_study_session"
    return str(st.session_state["chat_session_id"])


def render(ctx: StudyMateContext) -> None:
    render_page_header(
        "AI Study Assistant",
        "Ask natural-language questions grounded strictly in your uploaded PDFs, with exact page citations.",
    )

    api_ok = require_api_key_banner(ctx.settings)

    processed_docs = ctx.db.list_documents(status="processed")
    if not processed_docs:
        st.info("No processed documents found. Upload a PDF in **My Documents** to start asking questions.")
        if st.button("Go to My Documents", key="assistant_goto_docs"):
            navigate_to("My Documents")
        return

    # Scope selector + Clear Conversation controls
    doc_options: dict[str, str | None] = {"All Uploaded Documents": None}
    for d in processed_docs:
        doc_options[f"{d['filename']} ({d['readable_pages']} pages)"] = d["id"]

    option_labels = list(doc_options.keys())
    default_idx = 0
    preselected_id = st.session_state.get("selected_document_id")
    if preselected_id:
        for i, label in enumerate(option_labels):
            if doc_options[label] == preselected_id:
                default_idx = i
                break

    ctrl_left, ctrl_right = st.columns([4, 1])
    with ctrl_left:
        selected_label = st.selectbox(
            "Search Scope",
            options=option_labels,
            index=default_idx,
            key="assistant_scope_select",
        )
    selected_doc_id = doc_options[selected_label]
    session_id = _get_chat_session_id()

    with ctrl_right:
        st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
        if st.button("Clear Chat", width="stretch", key="clear_chat_btn"):
            ctx.db.clear_chat_history(session_id)
            st.session_state.pop("pending_follow_up", None)
            st.rerun()

    history = ctx.db.get_chat_history(session_id)

    if not history:
        st.caption(
            "Try asking: *\"Explain the main concept in simple language\"*, "
            "*\"What are the key differences between ...\"*, or *\"Give an example from the notes\"*."
        )

    # Render persisted chat messages
    for msg_idx, msg in enumerate(history):
        role = msg["role"]
        with st.chat_message(role):
            st.markdown(msg["content"])

            if role == "assistant":
                if msg.get("simple_explanation"):
                    with st.expander("Simple Explanation", expanded=False):
                        st.markdown(msg["simple_explanation"])

                citations = msg.get("citations") or []
                if citations:
                    with st.expander(f"Source Citations ({len(citations)})", expanded=True):
                        for cit in citations:
                            sim = cit.get("similarity")
                            sim_txt = f" · Relevance {sim:.2f}" if isinstance(sim, (int, float)) else ""
                            st.markdown(
                                f'<div class="sm-citation-card">'
                                f'<div class="sm-citation-meta">{cit["document_name"]} — Page {cit["page_number"]}{sim_txt}</div>'
                                f'<div style="opacity:0.85;">{cit.get("excerpt", "")}</div>'
                                f"</div>",
                                unsafe_allow_html=True,
                            )

                follow_ups = msg.get("follow_ups") or []
                if follow_ups and msg_idx == len(history) - 1:
                    st.caption("Suggested follow-up questions:")
                    f_cols = st.columns(len(follow_ups))
                    for f_idx, fq in enumerate(follow_ups):
                        if f_cols[f_idx].button(
                            fq, key=f"followup_{msg_idx}_{f_idx}", width="stretch"
                        ):
                            st.session_state["pending_follow_up"] = fq
                            st.rerun()

    # Accept input from chat box or clicked follow-up
    pending_q = st.session_state.pop("pending_follow_up", None)
    user_input = st.chat_input(
        "Ask a question about your study materials...",
        disabled=not api_ok,
    )
    question = pending_q or user_input

    if question and api_ok:
        ctx.db.add_chat_message(
            session_id=session_id,
            role="user",
            content=question,
            document_id=selected_doc_id,
        )
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching your documents and generating a grounded answer..."):
                try:
                    qa = ctx.retrieval_service.answer_question(
                        question,
                        document_id=selected_doc_id,
                        chat_history=history,
                    )
                    ctx.db.add_chat_message(
                        session_id=session_id,
                        role="assistant",
                        content=qa.answer,
                        document_id=selected_doc_id,
                        simple_explanation=qa.simple_explanation,
                        citations=qa.citations,
                        follow_ups=qa.follow_up_questions,
                    )
                    st.rerun()
                except (EmbeddingError, LLMServiceError, VectorStoreError, ValueError) as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"An unexpected error occurred while answering: {type(exc).__name__}")
