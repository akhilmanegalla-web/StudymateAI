"""Shared Streamlit application context, service wiring, and UI helpers."""

from __future__ import annotations

import html
import os
from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from config.settings import PROJECT_ROOT, Settings, configure_logging, get_settings
from src.database import DatabaseManager
from src.document_manager import DocumentManager
from src.embeddings import EmbeddingService
from src.flashcard_generator import FlashcardGenerator
from src.learning_analytics import LearningAnalytics
from src.llm_service import LLMService
from src.quiz_generator import QuizGenerator
from src.retrieval import RetrievalService
from src.summary_generator import SummaryGenerator
from src.vector_store import VectorStore

NAV_ITEMS = [
    "Dashboard",
    "My Documents",
    "AI Study Assistant",
    "Smart Summaries",
    "Quiz Arena",
    "Flashcards",
    "Learning Analytics",
    "Settings",
]


@dataclass
class StudyMateContext:
    """Container bundling all initialized backend services for UI pages."""

    settings: Settings
    db: DatabaseManager
    vector_store: VectorStore
    embedding_service: EmbeddingService
    llm_service: LLMService
    retrieval_service: RetrievalService
    document_manager: DocumentManager
    summary_generator: SummaryGenerator
    quiz_generator: QuizGenerator
    flashcard_generator: FlashcardGenerator
    analytics: LearningAnalytics


@st.cache_resource
def _get_database(db_path: str) -> DatabaseManager:
    return DatabaseManager(db_path)


@st.cache_resource
def _get_vector_store(chroma_path: str) -> VectorStore:
    return VectorStore(chroma_path)


def get_app_context() -> StudyMateContext:
    """Build or retrieve active services reflecting current settings."""
    settings = get_settings()
    configure_logging(settings.log_level)

    # Apply any session-level overrides set on the Settings page
    overrides = st.session_state.get("settings_overrides", {})
    if overrides:
        if "gemini_api_key" in overrides:
            settings.gemini_api_key = overrides["gemini_api_key"]
        if "gemini_model" in overrides:
            settings.gemini_model = overrides["gemini_model"]
        if "gemini_embedding_model" in overrides:
            settings.gemini_embedding_model = overrides["gemini_embedding_model"]
        if "chunk_size" in overrides:
            settings.chunk_size = int(overrides["chunk_size"])
        if "chunk_overlap" in overrides:
            settings.chunk_overlap = int(overrides["chunk_overlap"])
        if "retrieval_top_k" in overrides:
            settings.retrieval_top_k = int(overrides["retrieval_top_k"])
        if "similarity_threshold" in overrides:
            settings.similarity_threshold = float(overrides["similarity_threshold"])

    db = _get_database(str(settings.sqlite_db_path))
    vector_store = _get_vector_store(str(settings.chroma_db_path))
    embedding_service = EmbeddingService(
        api_key=settings.gemini_api_key,
        model=settings.gemini_embedding_model,
        output_dimensionality=settings.embedding_output_dim,
    )
    llm_service = LLMService(
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
    )
    retrieval_service = RetrievalService(
        embedding_service=embedding_service,
        vector_store=vector_store,
        llm_service=llm_service,
        top_k=settings.retrieval_top_k,
        similarity_threshold=settings.similarity_threshold,
    )
    document_manager = DocumentManager(
        settings=settings,
        db=db,
        vector_store=vector_store,
        embedding_service=embedding_service,
    )
    summary_generator = SummaryGenerator(db=db, llm_service=llm_service)
    quiz_generator = QuizGenerator(
        db=db, llm_service=llm_service, retrieval_service=retrieval_service
    )
    flashcard_generator = FlashcardGenerator(
        db=db, llm_service=llm_service, retrieval_service=retrieval_service
    )
    analytics = LearningAnalytics(db=db)

    return StudyMateContext(
        settings=settings,
        db=db,
        vector_store=vector_store,
        embedding_service=embedding_service,
        llm_service=llm_service,
        retrieval_service=retrieval_service,
        document_manager=document_manager,
        summary_generator=summary_generator,
        quiz_generator=quiz_generator,
        flashcard_generator=flashcard_generator,
        analytics=analytics,
    )


def load_css() -> None:
    """Inject custom CSS into the Streamlit app."""
    css_path = PROJECT_ROOT / "assets" / "styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def navigate_to(page_name: str, selected_doc_id: str | None = None) -> None:
    """Programmatically switch the active sidebar page on the next rerun."""
    if page_name in NAV_ITEMS:
        st.session_state["pending_nav_page"] = page_name
    if selected_doc_id is not None:
        st.session_state["selected_document_id"] = selected_doc_id
    st.rerun()


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent SaaS-style page header."""
    st.markdown(
        f"""
        <div class="sm-page-header">
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    """Render a polished KPI metric card."""
    sub_html = f'<div class="sm-kpi-sub">{html.escape(subtext)}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="sm-kpi-card">
            <div class="sm-kpi-label">{html.escape(label)}</div>
            <div class="sm-kpi-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def require_api_key_banner(settings: Settings) -> bool:
    """Display a clear actionable notice if GEMINI_API_KEY is missing."""
    if settings.is_api_configured:
        return True
    st.warning(
        "Gemini API key is not configured yet. Go to **Settings** (or add `GEMINI_API_KEY` to `.env`) "
        "to enable AI embeddings, Q&A, summaries, quizzes, and flashcards."
    )
    if st.button("Open Settings", key="banner_open_settings"):
        navigate_to("Settings")
    return False


def persist_env_setting(updates: dict[str, str]) -> Path:
    """Safely update or create .env file with provided key-value pairs."""
    env_path = PROJECT_ROOT / ".env"
    existing_lines: list[str] = []
    if env_path.exists():
        existing_lines = env_path.read_text(encoding="utf-8").splitlines()

    remaining = dict(updates)
    new_lines: list[str] = []
    for line in existing_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            new_lines.append(line)
            continue
        key = line.split("=", 1)[0].strip()
        if key in remaining:
            new_lines.append(f"{key}={remaining.pop(key)}")
        else:
            new_lines.append(line)

    for key, val in remaining.items():
        new_lines.append(f"{key}={val}")

    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    for key, val in updates.items():
        os.environ[key] = val
    return env_path
