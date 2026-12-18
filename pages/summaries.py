"""Smart Summaries & Explanations module."""

from __future__ import annotations

import streamlit as st

from src.app_context import (
    StudyMateContext,
    navigate_to,
    render_page_header,
    require_api_key_banner,
)
from src.llm_service import LLMServiceError
from src.summary_generator import (
    EXPLANATION_LEVELS,
    SUMMARY_MODES,
    SummaryGenerationError,
)


def render(ctx: StudyMateContext) -> None:
    render_page_header(
        "Smart Summaries & Explanations",
        "Generate topic-wise summaries, beginner-friendly explanations, examples, definitions, and quick revision notes.",
    )

    api_ok = require_api_key_banner(ctx.settings)

    processed_docs = ctx.db.list_documents(status="processed")
    if not processed_docs:
        st.info("No processed documents available. Upload a PDF in **My Documents** first.")
        if st.button("Go to My Documents", key="sum_goto_docs"):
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

    with st.container(border=True):
        c1, c2, c3 = st.columns([2, 2, 1.5])
        with c1:
            selected_label = st.selectbox("Select Document", doc_labels, index=default_idx)
            selected_doc = doc_map[selected_label]
        with c2:
            mode = st.selectbox("Study Mode", SUMMARY_MODES, index=0)
        with c3:
            level = st.selectbox("Explanation Level", EXPLANATION_LEVELS, index=1)

        if st.button(
            "Generate Smart Summary",
            type="primary",
            disabled=not api_ok,
            width="stretch",
            key="gen_summary_btn",
        ):
            bar = st.progress(0.05, text="Preparing document pages...")
            try:
                markdown = ctx.summary_generator.generate_summary(
                    document_id=selected_doc["id"],
                    mode=mode,
                    level=level,
                    save=True,
                    progress_callback=lambda pct, msg: bar.progress(min(1.0, pct), text=msg),
                )
                st.session_state["latest_summary"] = {
                    "document_id": selected_doc["id"],
                    "document_name": selected_doc["filename"],
                    "mode": mode,
                    "level": level,
                    "content": markdown,
                }
                st.success("Summary generated and saved!")
            except (SummaryGenerationError, LLMServiceError) as exc:
                st.error(str(exc))

    latest = st.session_state.get("latest_summary")
    if latest:
        st.markdown("### Generated Output")
        with st.container(border=True):
            st.caption(
                f"Document: **{latest['document_name']}** | Mode: **{latest['mode']}** | Level: **{latest['level']}**"
            )
            st.markdown(latest["content"])

            b1, b2 = st.columns(2)
            with b1:
                st.download_button(
                    "Download Markdown",
                    data=latest["content"],
                    file_name=f"{latest['document_name']}_{latest['mode'].lower().replace(' ', '_')}.md",
                    mime="text/markdown",
                    width="stretch",
                )
            with b2:
                if st.button(
                    "Create Flashcards from Summary",
                    width="stretch",
                    key="summary_to_flashcards",
                ):
                    st.session_state["flashcard_prefill_summary"] = latest["content"]
                    navigate_to("Flashcards", selected_doc_id=latest["document_id"])

    st.markdown("---")
    st.subheader("Saved Summaries")
    saved = ctx.db.list_summaries()
    if not saved:
        st.caption("No summaries generated yet.")
        return

    for s in saved[:10]:
        created = str(s.get("created_at", ""))[:19].replace("T", " ")
        with st.expander(f"{s['document_name']} — {s['mode']} ({s['level']}) · {created} UTC"):
            st.markdown(s["content_markdown"])
