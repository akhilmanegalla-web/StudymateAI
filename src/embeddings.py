"""Google Gemini embedding generation service."""

from __future__ import annotations

import logging
import time
from typing import Sequence

from google import genai
from google.genai import types

logger = logging.getLogger("studymate.embeddings")


class EmbeddingError(Exception):
    """Raised when embedding generation fails."""


class MissingAPIKeyError(EmbeddingError):
    """Raised when GEMINI_API_KEY is not configured."""


class EmbeddingService:
    """Generates vector embeddings using the Google GenAI SDK."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        output_dimensionality: int = 768,
        batch_size: int = 40,
        max_retries: int = 3,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.model = model
        self.output_dimensionality = output_dimensionality
        self.batch_size = max(1, batch_size)
        self.max_retries = max(1, max_retries)
        self._client: genai.Client | None = None

    def _get_client(self) -> genai.Client:
        if not self.api_key:
            raise MissingAPIKeyError(
                "Gemini API key is not configured. Add GEMINI_API_KEY in Settings or your .env file."
            )
        if self._client is None:
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _call_embed(
        self, contents: list[str], task_type: str | None = None
    ) -> list[list[float]]:
        client = self._get_client()
        config_kwargs: dict[str, object] = {}
        if self.output_dimensionality:
            config_kwargs["output_dimensionality"] = self.output_dimensionality
        if task_type:
            config_kwargs["task_type"] = task_type

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                config = types.EmbedContentConfig(**config_kwargs) if config_kwargs else None
                response = client.models.embed_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                vectors = [list(emb.values) for emb in (response.embeddings or [])]
                if len(vectors) != len(contents):
                    raise EmbeddingError(
                        f"Expected {len(contents)} embeddings, received {len(vectors)}."
                    )
                return vectors
            except MissingAPIKeyError:
                raise
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                # Retry without task_type if SDK/model rejects that parameter
                if "task_type" in config_kwargs and "task_type" in msg.lower():
                    config_kwargs.pop("task_type", None)
                    continue
                is_transient = any(
                    tok in msg.lower()
                    for tok in ("429", "rate", "quota", "timeout", "temporar", "503", "500")
                )
                if is_transient and attempt < self.max_retries:
                    time.sleep(min(2**attempt, 8))
                    continue
                break

        logger.error("Embedding generation failed (model=%s): %s", self.model, last_exc)
        raise EmbeddingError(self._friendly_error(last_exc))

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document chunks in batches."""
        cleaned = [t.strip() for t in texts if t and t.strip()]
        if not cleaned:
            return []
        all_vectors: list[list[float]] = []
        for idx in range(0, len(cleaned), self.batch_size):
            batch = cleaned[idx : idx + self.batch_size]
            all_vectors.extend(self._call_embed(batch, task_type="RETRIEVAL_DOCUMENT"))
        return all_vectors

    def embed_query(self, query: str) -> list[float]:
        """Embed a single user search query."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise EmbeddingError("Query text cannot be empty.")
        vectors = self._call_embed([cleaned], task_type="RETRIEVAL_QUERY")
        return vectors[0]

    @staticmethod
    def _friendly_error(exc: Exception | None) -> str:
        if exc is None:
            return "Embedding generation failed due to an unknown error."
        msg = str(exc).lower()
        if "api key" in msg or "api_key" in msg or "401" in msg or "403" in msg or "permission" in msg:
            return "Authentication with Gemini API failed. Please verify your GEMINI_API_KEY in Settings."
        if "429" in msg or "quota" in msg or "resource_exhausted" in msg:
            return "Gemini API rate limit or quota reached. Please wait a moment and try again."
        if "connect" in msg or "network" in msg or "getaddrinfo" in msg or "timeout" in msg:
            return "Network error while contacting Gemini API. Check your internet connection."
        return f"Embedding generation failed: {type(exc).__name__}"
