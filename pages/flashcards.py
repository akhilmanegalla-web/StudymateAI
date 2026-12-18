"""Flashcard System - Interactive active recall and spaced revision."""

from __future__ import annotations

import html
import random

import streamlit as st

from src.app_context import (
    StudyMateContext,
    navigate_to,
    render_page_header,
    require_api_key_banner,
)
from src.flashcard_generator import FlashcardGenerationError
from src.llm_service import LLMServiceError


def render(ctx: StudyMateContext) -> None:
    render_page_header(
        "Flashcards",
        "Generate active-recall flashcards from documents, topics, or summaries, and prioritize cards marked for revision.",
    )

    tab_study, tab_generate = st.tabs(["Study Deck", "Generate Flashcards"])

    with tab_generate:
        _render_generator_tab(ctx)

    with tab_study:
        _render_study_tab(ctx)


def _render_generator_tab(ctx: StudyMateContext) -> None:
    api_ok = require_api_key_banner(ctx.settings)

    processed_docs = ctx.db.list_documents(status="processed")
    if not processed_docs:
        st.info("Upload and process a PDF in **My Documents** before generating flashcards.")
        if st.button("Go to My Documents", key="fc_goto_docs"):
            navigate_to("My Documents")
        return

    doc_map = {f"{d['filename']} ({d['readable_pages']} pages)": d for d in processed_docs}
    doc_labels = list(doc_map.keys())
    default_idx = 0
    preselected_id = st.session_state.get("selected_document_id")
    if preselected_id:
        for i, lbl in enumerate(doc_labels):
            if doc_map[lbl]["id"] == preselected_id:
                default_idx = i
                break

    prefill_summary = st.session_state.get("flashcard_prefill_summary", "")
    default_mode_idx = 2 if prefill_summary else 0

    with st.container(border=True):
        c1, c2 = st.columns(2)
        with c1:
            selected_label = st.selectbox("Source Document", doc_labels, index=default_idx, key="fc_doc_sel")
            selected_doc = doc_map[selected_label]
            source_mode = st.selectbox(
                "Generate From",
                ["Entire Document", "Specific Topic", "From Summary"],
                index=default_mode_idx,
                key="fc_source_mode",
            )
        with c2:
            num_cards = st.slider("Number of Flashcards", min_value=4, max_value=20, value=8)
            topic = ""
            summary_text = ""
            if source_mode == "Specific Topic":
                topic = st.text_input(
                    "Topic Name",
                    placeholder="e.g., OSI Model, Recursion, Enzymes...",
                    key="fc_topic_input",
                )
            elif source_mode == "From Summary":
                doc_summaries = ctx.db.list_summaries(document_id=selected_doc["id"])
                if doc_summaries:
                    sum_choices = {
                        f"{s['mode']} ({s['level']}) · {str(s['created_at'])[:16]}": s["content_markdown"]
                        for s in doc_summaries
                    }
                    chosen = st.selectbox("Select Saved Summary", list(sum_choices.keys()))
                    summary_text = sum_choices[chosen]
                else:
                    summary_text = st.text_area(
                        "Paste or review summary text",
                        value=prefill_summary,
                        height=120,
                    )

        if st.button(
            "Generate & Save Flashcards",
            type="primary",
            disabled=not api_ok,
            width="stretch",
            key="fc_generate_btn",
        ):
            with st.spinner("Creating active-recall flashcards..."):
                try:
                    cards = ctx.flashcard_generator.generate_flashcards(
                        document_id=selected_doc["id"],
                        num_cards=num_cards,
                        source_mode=source_mode,
                        topic=topic,
                        summary_text=summary_text,
                        save=True,
                    )
                    st.session_state.pop("flashcard_prefill_summary", None)
                    st.session_state["fc_deck_order"] = [c["id"] for c in cards]
                    st.session_state["fc_index"] = 0
                    st.session_state["fc_flipped"] = False
                    st.success(f"Generated and saved {len(cards)} flashcards! Switch to the Study Deck tab to practice.")
                except (FlashcardGenerationError, LLMServiceError) as exc:
                    st.error(str(exc))


def _render_study_tab(ctx: StudyMateContext) -> None:
    all_cards = ctx.db.list_flashcards()
    if not all_cards:
        st.info("No flashcards saved yet. Use the **Generate Flashcards** tab to create your first deck.")
        return

    docs_in_cards = sorted({c["document_name"] for c in all_cards})
    f1, f2 = st.columns(2)
    with f1:
        doc_filter = st.selectbox("Filter by Document", ["All Documents"] + docs_in_cards)
    with f2:
        mode_filter = st.selectbox(
            "Revision Mode",
            ["Prioritize Revision", "Needs Revision Only", "New Only", "Understood Only", "All Cards"],
        )

    filtered = [
        c for c in all_cards if doc_filter == "All Documents" or c["document_name"] == doc_filter
    ]
    if mode_filter == "Needs Revision Only":
        filtered = [c for c in filtered if c["status"] == "needs_revision"]
    elif mode_filter == "New Only":
        filtered = [c for c in filtered if c["status"] == "new"]
    elif mode_filter == "Understood Only":
        filtered = [c for c in filtered if c["status"] == "understood"]
    elif mode_filter == "Prioritize Revision":
        priority = {"needs_revision": 0, "new": 1, "understood": 2}
        filtered.sort(key=lambda c: priority.get(c["status"], 1))

    if not filtered:
        st.info("No flashcards match the selected filter.")
        return

    # Maintain stable deck order in session state unless filter changed or shuffled
    filter_sig = f"{doc_filter}|{mode_filter}|{len(filtered)}"
    if st.session_state.get("fc_filter_sig") != filter_sig:
        st.session_state["fc_filter_sig"] = filter_sig
        st.session_state["fc_deck_order"] = [c["id"] for c in filtered]
        st.session_state["fc_index"] = 0
        st.session_state["fc_flipped"] = False

    card_by_id = {c["id"]: c for c in filtered}
    ordered_ids = [cid for cid in st.session_state.get("fc_deck_order", []) if cid in card_by_id]
    if not ordered_ids:
        ordered_ids = [c["id"] for c in filtered]
        st.session_state["fc_deck_order"] = ordered_ids

    idx = max(0, min(int(st.session_state.get("fc_index", 0)), len(ordered_ids) - 1))
    card = card_by_id[ordered_ids[idx]]
    flipped = bool(st.session_state.get("fc_flipped", False))

    # Deck status summary
    rev_cnt = sum(1 for c in filtered if c["status"] == "needs_revision")
    und_cnt = sum(1 for c in filtered if c["status"] == "understood")
    st.caption(
        f"Card {idx + 1} of {len(ordered_ids)}  |  "
        f"Understood: {und_cnt}  |  Needs Revision: {rev_cnt}  |  "
        f"Topic: **{card['topic']}**  |  Source: {card['document_name']}"
        + (f" (Page {card['source_page']})" if card.get("source_page") else "")
    )

    # Render card
    if not flipped:
        st.markdown(
            f"""
            <div class="sm-flashcard">
                <div class="sm-flashcard-side">FRONT · PROMPT / TERM</div>
                <div class="sm-flashcard-text">{html.escape(card['front'])}</div>
                <div class="sm-flashcard-sub">Current status: {html.escape(card['status'].replace('_', ' ').title())}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        expl_html = (
            f'<div class="sm-flashcard-sub">{html.escape(card["explanation"])}</div>'
            if card.get("explanation")
            else ""
        )
        page_info = (
            f"Source: {card['document_name']}, Page {card['source_page']}"
            if card.get("source_page")
            else f"Source: {card['document_name']}"
        )
        st.markdown(
            f"""
            <div class="sm-flashcard">
                <div class="sm-flashcard-side">BACK · ANSWER & EXPLANATION</div>
                <div class="sm-flashcard-text">{html.escape(card['back'])}</div>
                {expl_html}
                <div class="sm-flashcard-sub" style="opacity:0.65;">{html.escape(page_info)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Controls row 1: Previous, Flip, Next
    c_prev, c_flip, c_next = st.columns(3)
    if c_prev.button("Previous Card", disabled=(idx == 0), width="stretch", key="fc_prev"):
        st.session_state["fc_index"] = idx - 1
        st.session_state["fc_flipped"] = False
        st.rerun()
    if c_flip.button("Flip Card", type="primary", width="stretch", key="fc_flip"):
        st.session_state["fc_flipped"] = not flipped
        st.rerun()
    if c_next.button(
        "Next Card", disabled=(idx >= len(ordered_ids) - 1), width="stretch", key="fc_next"
    ):
        st.session_state["fc_index"] = idx + 1
        st.session_state["fc_flipped"] = False
        st.rerun()

    # Controls row 2: Mark Understood, Mark Revision, Shuffle, Restart, Delete
    b1, b2, b3, b4, b5 = st.columns(5)
    if b1.button("Mark Understood", width="stretch", key="fc_mark_ok"):
        ctx.db.update_flashcard_status(card["id"], "understood")
        if idx < len(ordered_ids) - 1:
            st.session_state["fc_index"] = idx + 1
        st.session_state["fc_flipped"] = False
        st.rerun()
    if b2.button("Mark for Revision", width="stretch", key="fc_mark_rev"):
        ctx.db.update_flashcard_status(card["id"], "needs_revision")
        if idx < len(ordered_ids) - 1:
            st.session_state["fc_index"] = idx + 1
        st.session_state["fc_flipped"] = False
        st.rerun()
    if b3.button("Shuffle Deck", width="stretch", key="fc_shuffle"):
        shuffled = list(ordered_ids)
        random.shuffle(shuffled)
        st.session_state["fc_deck_order"] = shuffled
        st.session_state["fc_index"] = 0
        st.session_state["fc_flipped"] = False
        st.rerun()
    if b4.button("Restart Deck", width="stretch", key="fc_restart"):
        st.session_state["fc_index"] = 0
        st.session_state["fc_flipped"] = False
        st.rerun()
    if b5.button("Delete Card", width="stretch", key="fc_delete"):
        ctx.db.delete_flashcard(card["id"])
        st.session_state["fc_index"] = max(0, idx - 1)
        st.session_state["fc_flipped"] = False
        st.rerun()
