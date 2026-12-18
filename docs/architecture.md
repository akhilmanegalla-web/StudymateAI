# AI StudyMate — System Architecture

## 1. Architectural Overview

AI StudyMate separates presentation (`app.py`, `pages/`), configuration (`config/`), business/AI orchestration (`src/`), relational persistence (`SQLite`), and vector retrieval (`ChromaDB`).

```mermaid
flowchart TD
    UI["Streamlit UI (app.py + 8 pages)"] --> CTX["App Context (src/app_context.py)"]
    CTX --> DM["Document Manager"]
    CTX --> RAG["Retrieval Service"]
    CTX --> SUM["Summary Generator"]
    CTX --> QUIZ["Quiz Generator"]
    CTX --> FC["Flashcard Generator"]
    CTX --> ANA["Learning Analytics"]

    DM --> PDF["PyMuPDF Extractor"]
    DM --> CHK["Page-Preserving Chunker"]
    DM --> EMB["Gemini Embeddings"]
    DM --> VDB["ChromaDB Vector Store"]
    DM --> SQL["SQLite Database"]

    RAG --> EMB
    RAG --> VDB
    RAG --> LLM["Gemini LLM Service"]

    SUM --> SQL
    SUM --> LLM

    QUIZ --> RAG
    QUIZ --> LLM
    QUIZ --> SQL

    FC --> RAG
    FC --> LLM
    FC --> SQL

    ANA --> SQL
```

## 2. Dual-Store Data Model

- **ChromaDB (`data/chroma`, cosine space):** Stores chunk embeddings alongside metadata (`document_id`, `document_name`, `page_number`, `chunk_index`, `chunk_id`) and chunk text.
- **SQLite (`data/studymate.db`, foreign keys enabled):**
  - `documents` & `document_pages`: File hashes, processing status (`processed`, `needs_ocr`, `failed`), extracted page text.
  - `chat_history`: Conversational study threads, simple explanations, verified citations, follow-up prompts.
  - `summaries`: Saved multi-level summaries.
  - `quiz_attempts`, `quiz_questions`, `question_responses`: Complete assessment records.
  - `topics` & `topic_performance`: Aggregated correct/incorrect counts and accuracy per topic.
  - `flashcards` & `flashcard_progress`: Cards, revision flags (`new`, `understood`, `needs_revision`), review counts.
  - `learning_activities`: Unified timestamped activity log driving dashboard charts.

## 3. Grounding & Anti-Hallucination Safeguards

1. **Threshold Filtering:** Candidate chunks from ChromaDB with cosine similarity below `SIMILARITY_THRESHOLD` (default `0.35`) are discarded before prompting Gemini.
2. **Insufficient Context Short-Circuit:** If zero chunks meet the threshold, `RetrievalService` returns `INSUFFICIENT_CONTEXT_MESSAGE` without calling the generative model.
3. **Citation Verification:** Any citation returned by Gemini is cross-checked against the set of `(document_name, page_number)` pairs actually retrieved in that query; unverified citations are stripped.
