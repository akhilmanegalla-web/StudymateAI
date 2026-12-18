# AI StudyMate

**Your Documents. Your Learning. Your AI Companion.**

> **Organization:** DevNest.code  
> **Category:** Generative AI / EdTech  
> **Project Owner:** Akhil Manegalla

AI StudyMate is a production-minded, modular AI learning companion built with **Python**, **Streamlit**, **Google Gemini API (`google-genai`)**, **PyMuPDF**, **ChromaDB**, **SQLite**, and **Plotly**. It transforms uploaded educational PDFs into a connected, grounded study environment with page-cited Q&A, multi-level smart summaries, interactive quizzes, active-recall flashcards, and persistent learning analytics.

---

## Problem Statement

Students frequently work across dense textbooks, lecture slides, and revision notes without an integrated way to query materials reliably, simplify complex concepts, test retention, and track weak topics over time. Generic chatbots often fabricate facts or cite non-existent pages.

## Objectives

1. **Accurate Document Grounding:** Enforce strict Retrieval-Augmented Generation (RAG) with configurable cosine similarity thresholds and exact `[Document, Page]` citations.
2. **Connected Learning Workflow:** Link document ingestion, Q&A, topic summaries, quizzes, flashcards, and progress analytics in one unified application.
3. **Persistent Progress Tracking:** Persist documents, quiz attempts, topic mastery, chat history, summaries, and flashcard revision status in SQLite alongside ChromaDB vector storage.
4. **Reliability & Security:** Validate uploads, handle scanned/encrypted PDFs gracefully, isolate API credentials via environment variables, and prevent hallucinated citations.

---

## Key Features

- **Dashboard:** Real-time student KPIs, quiz score trends, daily learning activity, topic mastery charts, weak topic alerts, personalized recommendations, and quick-action navigation.
- **My Documents:** Multi-PDF upload with size/header validation, SHA-256 duplicate detection, scanned-PDF OCR detection, page-level PyMuPDF extraction, overlapping chunking, and cascading deletion (SQLite + ChromaDB + disk).
- **AI Study Assistant (RAG):** Document-scoped or cross-document semantic search using `gemini-embedding-001` and ChromaDB, grounded Gemini answers with inline & card citations, simple explanations, follow-up questions, and clear fallback when context is insufficient.
- **Smart Summaries:** Topic-wise summaries, simple explanations, examples, key revision points, important definitions, quick revision mode, and comprehensive study packs at **Beginner**, **Intermediate**, or **Advanced** levels—using map-reduce processing for lengthy documents.
- **Quiz Arena:** Configurable **Multiple Choice** and **Short Answer** quizzes (Easy/Medium/Hard) with one-question-at-a-time navigation, pre-submission confirmation, post-submission scoring, explanations, and topic performance tracking.
- **Flashcards:** Generate cards from entire documents, specific topics, or saved summaries; flip cards, shuffle/restart decks, mark as *Understood* or *Needs Revision*, and prioritize revision cards.
- **Learning Analytics:** Track quiz history, strong vs. weak topics, question-level attempt reviews, and data-driven study recommendations.
- **Settings:** Configure Gemini API key (session or `.env`), generative/embedding models, chunking sizes, and RAG retrieval thresholds.

---

## Technology Stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.11+ (verified on Python 3.14.2) |
| Frontend | Streamlit |
| Generative AI & Embeddings | Google GenAI SDK (`google-genai`), `gemini-3.5-flash-lite`, `gemini-embedding-001` |
| PDF Processing | PyMuPDF (`pymupdf`) |
| Vector Database | ChromaDB (`chromadb`) with cosine similarity |
| Relational Database | SQLite (`sqlite3`) |
| Analytics & Charts | Plotly & Pandas |
| Configuration | `python-dotenv` |
| Testing | `pytest` & `streamlit.testing.v1.AppTest` |

---

## RAG Workflow

```text
PDF Upload
   ↓
PyMuPDF Validation & Page-Level Text Extraction
   ↓
Overlapping Text Chunking (preserving document_id, document_name, page_number)
   ↓
Gemini Embeddings (gemini-embedding-001)
   ↓
ChromaDB Vector Storage (cosine space)
   ↓
Student Question → Query Embedding → Similarity Search → Threshold Filter
   ↓
Sufficient Context?
   ├── No  → Honest fallback ("I couldn't find sufficient information...")
   └── Yes → Gemini API + Anti-Hallucination Citation Check → Grounded Answer + Source Cards
```

---

## Repository Structure

```text
AI-StudyMate/
├── app.py                      # Main Streamlit application & sidebar router
├── requirements.txt            # Python dependencies
├── .env.example                # Environment configuration template
├── .gitignore                  # Git ignore rules (excludes .env, .venv, local data)
├── .streamlit/config.toml        # Streamlit theme & server configuration
├── config/
│   ├── settings.py             # Environment-backed Settings dataclass & logging
│   └── prompts.py              # Grounded system & task prompt templates
├── src/
│   ├── app_context.py          # Service wiring & Streamlit navigation helpers
│   ├── database.py             # SQLite schema & transactional CRUD
│   ├── pdf_processing.py       # PDF validation, OCR detection, page extraction
│   ├── text_chunking.py        # Boundary-aware overlapping chunker
│   ├── embeddings.py           # Gemini embedding client with retries
│   ├── vector_store.py         # ChromaDB persistent collection wrapper
│   ├── llm_service.py          # Gemini text & structured JSON generation
│   ├── retrieval.py            # Grounded RAG orchestration & citation verification
│   ├── document_manager.py     # Upload, deduplication, indexing & cascading delete
│   ├── summary_generator.py    # Single-pass & map-reduce summary generator
│   ├── quiz_generator.py       # Quiz generation, validation & grading
│   ├── flashcard_generator.py  # Active-recall flashcard generation
│   └── learning_analytics.py   # Real KPI, weak-topic & recommendation engine
├── pages/
│   ├── dashboard.py
│   ├── documents.py
│   ├── study_assistant.py
│   ├── summaries.py
│   ├── quiz_arena.py
│   ├── flashcards.py
│   ├── analytics.py
│   └── settings.py
├── assets/
│   ├── logo.png
│   └── styles.css
├── docs/
│   ├── architecture.md
│   ├── project_requirements.md
│   ├── testing_plan.md
│   └── planning_report.pdf
├── tests/
│   ├── test_pdf_processing.py
│   ├── test_retrieval.py
│   ├── test_quiz_generation.py
│   ├── test_database.py
│   └── test_ui_app.py
└── data/
    └── .gitkeep
```

---

## Installation & Setup

### 1. Create a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and add your Google Gemini API key:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:

```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
```

*(Never commit `.env` or hardcode API keys in source files.)*

### 3. Run the Application

```powershell
streamlit run app.py
```

Open `http://localhost:8501` in your browser. You can also configure or update your API key and RAG thresholds at any time on the **Settings** page.

### 4. Run Automated Tests

```powershell
pytest -v
```

---

## Future Enhancements

- Optional OCR pipeline (e.g., Tesseract or multimodal Gemini Vision page OCR) for scanned image-only PDFs.
- Exportable Anki (`.apkg`/CSV) flashcard decks and PDF study reports.
- Spaced-repetition scheduling (SM-2) intervals for flashcard reviews.
- Multi-user authentication and cloud-backed PostgreSQL + pgvector deployment.
