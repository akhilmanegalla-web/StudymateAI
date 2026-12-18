"""Application settings and logging configuration for AI StudyMate."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_path(raw_path: str, default_rel: str) -> Path:
    candidate = Path(raw_path) if raw_path else Path(default_rel)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate


@dataclass
class Settings:
    """Runtime configuration loaded from environment variables."""

    app_name: str = "AI StudyMate"
    app_tagline: str = "Your Documents. Your Learning. Your AI Companion."
    organization: str = "DevNest.code"
    project_owner: str = "Akhil Manegalla"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"
    embedding_output_dim: int = 768

    chunk_size: int = 1000
    chunk_overlap: int = 200
    max_upload_size_mb: int = 50

    retrieval_top_k: int = 6
    similarity_threshold: float = 0.35

    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    sqlite_db_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "studymate.db")
    chroma_db_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "chroma")
    upload_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "uploads")

    log_level: str = "INFO"

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "Settings":
        """Load settings from .env and process environment variables."""
        target_env = env_file or (PROJECT_ROOT / ".env")
        if target_env.exists():
            load_dotenv(dotenv_path=target_env, override=False)

        api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
        if api_key in {"your_gemini_api_key_here", "YOUR_API_KEY"}:
            api_key = ""

        data_dir = _resolve_path(os.getenv("DATA_DIR", ""), "data")
        sqlite_path = _resolve_path(os.getenv("SQLITE_DB_PATH", ""), "data/studymate.db")
        chroma_path = _resolve_path(os.getenv("CHROMA_DB_PATH", ""), "data/chroma")
        upload_dir = _resolve_path(os.getenv("UPLOAD_DIR", ""), "data/uploads")

        return cls(
            gemini_api_key=api_key,
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite",
            gemini_embedding_model=(
                os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip()
                or "gemini-embedding-001"
            ),
            embedding_output_dim=max(128, int(os.getenv("EMBEDDING_OUTPUT_DIM", "768"))),
            chunk_size=max(200, int(os.getenv("CHUNK_SIZE", "1000"))),
            chunk_overlap=max(0, int(os.getenv("CHUNK_OVERLAP", "200"))),
            max_upload_size_mb=max(1, int(os.getenv("MAX_UPLOAD_SIZE_MB", "50"))),
            retrieval_top_k=max(1, int(os.getenv("RETRIEVAL_TOP_K", "6"))),
            similarity_threshold=min(
                0.95, max(0.0, float(os.getenv("SIMILARITY_THRESHOLD", "0.35")))
            ),
            data_dir=data_dir,
            sqlite_db_path=sqlite_path,
            chroma_db_path=chroma_path,
            upload_dir=upload_dir,
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        )

    def ensure_directories(self) -> None:
        """Create required local storage directories."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.chroma_db_path.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    @property
    def is_api_configured(self) -> bool:
        return bool(self.gemini_api_key)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure application logging without exposing secrets."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    # Suppress noisy third-party debug logs
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    return logging.getLogger("studymate")


def get_settings() -> Settings:
    """Return a fresh Settings instance and ensure storage folders exist."""
    settings = Settings.from_env()
    settings.ensure_directories()
    return settings
