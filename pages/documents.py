"""Document Management module for uploading, inspecting, and deleting PDFs."""

from __future__ import annotations

import json

import streamlit as st

from src.app_context import (
    StudyMateContext,
    navigate_to,
    render_page_header,
    require_api_key_banner,
)


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _status_badge(status: str) -> str:
    mapping = {
        "processed": ("Processed", "sm-badge-success"),
        "needs_ocr": ("OCR Needed", "sm-badge-warning"),
        "failed": ("Failed", "sm-badge-danger"),
        "processing": ("Processing", "sm-badge-info"),
    }
    label, cls = mapping.get(status, (status.title(), "sm-badge-info"))
    return f'<span class="sm-badge {cls}">{label}</span>'


def render(ctx: StudyMateContext) -> None:
    render_page_header(
        "My Documents",
        "Upload PDF textbooks, lecture slides, and notes. Pages are extracted and indexed with exact page citations.",
    )

    api_ok = require_api_key_banner(ctx.settings)

    st.subheader("Upload Study Material")
    uploaded_files = st.file_uploader(
        "Select one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help=f"Maximum {ctx.settings.max_upload_size_mb} MB per file. Duplicate files are detected automatically.",
    )

    if uploaded_files:
        st.caption(
            f"{len(uploaded_files)} file(s) staged: "
            + ", ".join(f"{f.name} ({_format_size(f.size)})" for f in uploaded_files)
        )
        if st.button(
            "Process & Index Uploaded PDFs",
            type="primary",
            disabled=not api_ok,
            key="process_uploads_btn",
        ):
            for uploaded in uploaded_files:
                progress_bar = st.progress(0.0, text=f"Starting {uploaded.name}...")
                raw_bytes = uploaded.getvalue()

                def _cb(pct: float, msg: str, bar=progress_bar) -> None:
                    bar.progress(min(1.0, max(0.0, pct)), text=msg)

                result = ctx.document_manager.ingest_pdf(
                    uploaded.name, raw_bytes, progress_callback=_cb
                )
                if result.status == "processed":
                    st.success(result.message)
                elif result.status == "duplicate":
                    st.info(result.message)
                elif result.status == "needs_ocr":
                    st.warning(result.message)
                else:
                    st.error(result.message)

    st.markdown("---")
    st.subheader("Document Library")

    docs = ctx.db.list_documents()
    if not docs:
        st.info("No documents uploaded yet. Upload a PDF above to get started.")
        return

    for doc in docs:
        doc_id = doc["id"]
        status = doc["status"]
        uploaded_date = str(doc.get("uploaded_at", ""))[:19].replace("T", " ")
        meta = json.loads(doc.get("metadata_json") or "{}")

        with st.container(border=True):
            top_left, top_right = st.columns([4, 1])
            with top_left:
                st.markdown(
                    f"**{doc['filename']}** &nbsp; {_status_badge(status)}",
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"Uploaded: {uploaded_date} UTC  |  "
                    f"Size: {_format_size(int(doc['file_size_bytes']))}  |  "
                    f"Pages: {doc['readable_pages']}/{doc['num_pages']} readable  |  "
                    f"Chunks: {doc['chunk_count']}"
                )
                if doc.get("error_message"):
                    if status == "needs_ocr":
                        st.warning(doc["error_message"])
                    elif status == "failed":
                        st.error(doc["error_message"])
                    else:
                        st.caption(f"Note: {doc['error_message']}")

            with top_right:
                confirm_key = f"confirm_del_{doc_id}"
                if not st.session_state.get(confirm_key):
                    if st.button("Delete", key=f"del_{doc_id}", width="stretch"):
                        st.session_state[confirm_key] = True
                        st.rerun()
                else:
                    st.warning("Delete this document & its vectors?")
                    c1, c2 = st.columns(2)
                    if c1.button("Yes", key=f"yes_del_{doc_id}", type="primary"):
                        ctx.document_manager.delete_document(doc_id)
                        st.session_state.pop(confirm_key, None)
                        st.success(f"Deleted '{doc['filename']}'.")
                        st.rerun()
                    if c2.button("No", key=f"no_del_{doc_id}"):
                        st.session_state.pop(confirm_key, None)
                        st.rerun()

            act_cols = st.columns(3)
            with act_cols[0]:
                if st.button(
                    "Ask Questions",
                    key=f"ask_{doc_id}",
                    disabled=(status != "processed"),
                    width="stretch",
                ):
                    navigate_to("AI Study Assistant", selected_doc_id=doc_id)
            with act_cols[1]:
                if st.button(
                    "Generate Summary",
                    key=f"sum_{doc_id}",
                    disabled=(status != "processed"),
                    width="stretch",
                ):
                    navigate_to("Smart Summaries", selected_doc_id=doc_id)
            with act_cols[2]:
                with st.popover("View Info", width="stretch"):
                    st.markdown(f"**Document ID:** `{doc_id}`")
                    if meta.get("title"):
                        st.markdown(f"**PDF Title:** {meta['title']}")
                    if meta.get("author"):
                        st.markdown(f"**Author:** {meta['author']}")
                    if meta.get("empty_pages"):
                        st.markdown(f"**Empty/Unreadable Pages:** {meta['empty_pages']}")
                    pages = ctx.db.get_document_pages(doc_id)
                    if pages:
                        st.markdown("**Page Preview (Page 1):**")
                        st.text(pages[0]["text_content"][:600] or "(No selectable text)")
