"""Settings page for configuring Gemini API, RAG parameters, and diagnostics."""

from __future__ import annotations

import streamlit as st

from src.app_context import (
    StudyMateContext,
    persist_env_setting,
    render_page_header,
)


def render(ctx: StudyMateContext) -> None:
    render_page_header(
        "Settings",
        "Configure your Gemini API key, model selection, chunking, and RAG retrieval thresholds.",
    )

    s = ctx.settings

    with st.container(border=True):
        st.subheader("AI Model & API Configuration")
        if s.is_api_configured:
            st.success("Gemini API key is configured.")
        else:
            st.warning("Gemini API key is missing. Enter your key below to enable AI features.")

        api_key_input = st.text_input(
            "Gemini API Key",
            value="",
            type="password",
            placeholder="Leave blank to keep existing key, or paste a new GEMINI_API_KEY",
            help="Stored locally in .env if 'Save to .env' is selected, or kept for this session only.",
        )

        c1, c2 = st.columns(2)
        with c1:
            model_choices = [
                "gemini-3.5-flash-lite",
                "gemini-3.5-flash",
                "gemini-3.8-flash",
                "Custom...",
            ]
            is_preset = s.gemini_model in model_choices[:-1]
            default_choice = s.gemini_model if is_preset else "Custom..."
            selected_preset = st.selectbox(
                "Gemini Model", model_choices, index=model_choices.index(default_choice)
            )
            if selected_preset == "Custom...":
                gemini_model = st.text_input(
                    "Custom Gemini Model ID", value=s.gemini_model
                ).strip() or "gemini-3.5-flash-lite"
            else:
                gemini_model = selected_preset
        with c2:
            emb_choices = ["gemini-embedding-001", "gemini-embedding-2"]
            if s.gemini_embedding_model not in emb_choices:
                emb_choices.insert(0, s.gemini_embedding_model)
            emb_model = st.selectbox(
                "Embedding Model", emb_choices, index=emb_choices.index(s.gemini_embedding_model)
            )

    with st.container(border=True):
        st.subheader("PDF Chunking & Retrieval Parameters")
        r1, r2 = st.columns(2)
        with r1:
            chunk_size = st.number_input(
                "Chunk Size (characters)", min_value=300, max_value=3000, value=int(s.chunk_size), step=100
            )
            chunk_overlap = st.number_input(
                "Chunk Overlap (characters)", min_value=0, max_value=1000, value=int(s.chunk_overlap), step=50
            )
        with r2:
            top_k = st.slider("Retrieval Top-K Passages", min_value=2, max_value=15, value=int(s.retrieval_top_k))
            sim_threshold = st.slider(
                "Minimum Similarity Threshold",
                min_value=0.0,
                max_value=0.9,
                value=float(s.similarity_threshold),
                step=0.05,
                help="Passages below this cosine similarity score are filtered out to prevent hallucinated answers.",
            )

    b1, b2 = st.columns(2)
    apply_session = b1.button("Apply for Current Session", width="stretch", key="settings_apply")
    save_env = b2.button("Save to .env & Apply", type="primary", width="stretch", key="settings_save_env")

    if apply_session or save_env:
        overrides = dict(st.session_state.get("settings_overrides", {}))
        effective_key = api_key_input.strip() if api_key_input.strip() else s.gemini_api_key
        overrides.update(
            {
                "gemini_api_key": effective_key,
                "gemini_model": gemini_model,
                "gemini_embedding_model": emb_model,
                "chunk_size": int(chunk_size),
                "chunk_overlap": int(chunk_overlap),
                "retrieval_top_k": int(top_k),
                "similarity_threshold": float(sim_threshold),
            }
        )
        st.session_state["settings_overrides"] = overrides

        if save_env:
            env_updates = {
                "GEMINI_MODEL": gemini_model,
                "GEMINI_EMBEDDING_MODEL": emb_model,
                "CHUNK_SIZE": str(int(chunk_size)),
                "CHUNK_OVERLAP": str(int(chunk_overlap)),
                "RETRIEVAL_TOP_K": str(int(top_k)),
                "SIMILARITY_THRESHOLD": f"{float(sim_threshold):.2f}",
            }
            if effective_key:
                env_updates["GEMINI_API_KEY"] = effective_key
            persist_env_setting(env_updates)
            st.success("Settings saved to `.env` and applied!")
        else:
            st.success("Settings applied for the current session!")
        st.rerun()

    st.markdown("---")
    st.subheader("System Diagnostics")
    d1, d2, d3 = st.columns(3)
    d1.metric("SQLite Documents", len(ctx.db.list_documents()))
    d2.metric("ChromaDB Indexed Chunks", ctx.vector_store.count_chunks())
    d3.metric("Saved Flashcards", len(ctx.db.list_flashcards()))
    st.caption(f"SQLite Path: `{s.sqlite_db_path}` | ChromaDB Path: `{s.chroma_db_path}`")
