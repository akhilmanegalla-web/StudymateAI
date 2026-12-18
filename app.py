"""AI StudyMate - Main Streamlit Application Entrypoint."""

from __future__ import annotations

import streamlit as st

from config.settings import PROJECT_ROOT
from pages import (
    analytics,
    dashboard,
    documents,
    flashcards,
    quiz_arena,
    settings as settings_page,
    study_assistant,
    summaries,
)
from src.app_context import NAV_ITEMS, get_app_context, load_css

PAGE_REGISTRY = {
    "Dashboard": dashboard.render,
    "My Documents": documents.render,
    "AI Study Assistant": study_assistant.render,
    "Smart Summaries": summaries.render,
    "Quiz Arena": quiz_arena.render,
    "Flashcards": flashcards.render,
    "Learning Analytics": analytics.render,
    "Settings": settings_page.render,
}


def main() -> None:
    logo_path = PROJECT_ROOT / "assets" / "logo.png"
    page_icon = str(logo_path) if logo_path.exists() else "📘"

    st.set_page_config(
        page_title="AI StudyMate · DevNest.code",
        page_icon=page_icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )

    load_css()
    ctx = get_app_context()

    pending_page = st.session_state.pop("pending_nav_page", None)
    if pending_page in NAV_ITEMS:
        st.session_state["nav_page"] = pending_page
    elif "nav_page" not in st.session_state or st.session_state["nav_page"] not in NAV_ITEMS:
        st.session_state["nav_page"] = "Dashboard"

    with st.sidebar:
        col_logo, col_title = st.columns([1, 3.2])
        with col_logo:
            if logo_path.exists():
                st.image(str(logo_path), width=46)
        with col_title:
            st.markdown(
                """
                <div class="sm-brand-box" style="border-bottom:none;margin-bottom:0;padding:0;">
                    <div class="sm-brand-title">AI StudyMate</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown(
            '<div class="sm-brand-box">'
            '<div class="sm-brand-tagline">Your Documents. Your Learning. Your AI Companion.</div>'
            "</div>",
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Navigation",
            options=NAV_ITEMS,
            key="nav_page",
            label_visibility="collapsed",
        )

        st.markdown("---")
        docs_count = len(ctx.db.list_documents(status="processed"))
        api_status = "Connected" if ctx.settings.is_api_configured else "Key Required"
        st.caption(f"Gemini API: **{api_status}**")
        st.caption(f"Model: `{ctx.settings.gemini_model}`")
        st.caption(f"Indexed Docs: **{docs_count}**")
        st.caption(f"Organization: **{ctx.settings.organization}**")

    renderer = PAGE_REGISTRY.get(selected_page, dashboard.render)
    renderer(ctx)


if __name__ == "__main__":
    main()
