"""ChromaDB persistent vector store wrapper."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.errors import ChromaError

from src.text_chunking import TextChunk

logger = logging.getLogger("studymate.vector_store")

COLLECTION_NAME = "studymate_chunks"


class VectorStoreError(Exception):
    """Raised when a vector database operation fails."""


@dataclass
class RetrievedChunk:
    """A retrieved chunk with similarity score and source provenance."""

    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    chunk_index: int
    text: str
    distance: float
    similarity: float


class VectorStore:
    """Manages document chunk embeddings and semantic retrieval in ChromaDB."""

    def __init__(
        self, persist_directory: Path | str, collection_name: str = COLLECTION_NAME
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        try:
            self._client = chromadb.PersistentClient(path=str(self.persist_directory))
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            logger.error("Failed to initialize ChromaDB at %s: %s", self.persist_directory, exc)
            raise VectorStoreError(f"Could not initialize vector database: {exc}") from exc

    def add_chunks(
        self, chunks: list[TextChunk], embeddings: list[list[float]]
    ) -> int:
        """Upsert text chunks and their embeddings into ChromaDB."""
        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )
        if not chunks:
            return 0

        try:
            batch_size = 100
            for idx in range(0, len(chunks), batch_size):
                batch_chunks = chunks[idx : idx + batch_size]
                batch_embs = embeddings[idx : idx + batch_size]
                self._collection.upsert(
                    ids=[c.chunk_id for c in batch_chunks],
                    embeddings=batch_embs,
                    documents=[c.text for c in batch_chunks],
                    metadatas=[c.to_metadata() for c in batch_chunks],
                )
            return len(chunks)
        except ChromaError as exc:
            logger.error("ChromaDB upsert failed: %s", exc)
            raise VectorStoreError(f"Failed to store document vectors: {exc}") from exc
        except Exception as exc:
            logger.error("Unexpected vector store error on upsert: %s", exc)
            raise VectorStoreError(f"Failed to store document vectors: {exc}") from exc

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 6,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Perform semantic similarity search optionally scoped to one document."""
        try:
            total = self.count_chunks(document_id=document_id)
            if total == 0:
                return []

            n_results = min(max(1, top_k), total)
            where_filter: dict[str, Any] | None = (
                {"document_id": document_id} if document_id else None
            )
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            logger.error("ChromaDB query failed: %s", exc)
            raise VectorStoreError(f"Vector search failed: {exc}") from exc

        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for cid, text, meta, dist in zip(ids, docs, metas, dists):
            distance = float(dist)
            similarity = max(0.0, min(1.0, 1.0 - distance))
            retrieved.append(
                RetrievedChunk(
                    chunk_id=str(meta.get("chunk_id", cid)),
                    document_id=str(meta.get("document_id", "")),
                    document_name=str(meta.get("document_name", "Unknown")),
                    page_number=int(meta.get("page_number", 0)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    text=str(text or ""),
                    distance=distance,
                    similarity=similarity,
                )
            )
        retrieved.sort(key=lambda c: c.similarity, reverse=True)
        return retrieved

    def delete_document_chunks(self, document_id: str) -> int:
        """Delete all vector records belonging to a document."""
        try:
            existing = self._collection.get(
                where={"document_id": document_id}, include=[]
            )
            ids = existing.get("ids") or []
            if ids:
                self._collection.delete(ids=ids)
            return len(ids)
        except Exception as exc:
            logger.error("Failed to delete vectors for document %s: %s", document_id, exc)
            raise VectorStoreError(f"Failed to delete document vectors: {exc}") from exc

    def count_chunks(self, document_id: str | None = None) -> int:
        """Count indexed chunks overall or for a specific document."""
        try:
            if document_id:
                res = self._collection.get(
                    where={"document_id": document_id}, include=[]
                )
                return len(res.get("ids") or [])
            return int(self._collection.count())
        except Exception as exc:
            logger.warning("Failed to count chunks: %s", exc)
            return 0
