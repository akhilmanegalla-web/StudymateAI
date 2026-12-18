# AI StudyMate — Project Requirements Specification

**Project:** AI StudyMate — AI-Powered Document Q&A and Intelligent Learning Companion  
**Organization:** DevNest.code  
**Project Owner:** Akhil Manegalla

## Functional Requirements

1. **Document Management**
   - Multi-PDF upload with extension, size, and `%PDF-` header validation.
   - SHA-256 duplicate detection.
   - Page-level text extraction via PyMuPDF with empty/scanned PDF detection (`needs_ocr`).
   - Overlapping text chunking preserving exact page metadata.
   - Full deletion removing SQLite records, ChromaDB vectors, and uploaded files.

2. **Grounded RAG Q&A**
   - Query embedding with `gemini-embedding-001` and cosine search in ChromaDB.
   - Document-scoped or workspace-wide filtering.
   - Grounded answers with `[Document, Page]` citations, simple explanations, source cards, and follow-up questions.
   - Clear insufficient-context response when evidence is absent.

3. **Smart Summaries & Explanations**
   - Modes: Topic-wise Summaries, Simple Explanations, Examples, Key Revision Points, Important Definitions, Quick Revision Mode, Comprehensive Study Pack.
   - Levels: Beginner, Intermediate, Advanced.
   - Map-reduce section handling for lengthy documents.

4. **Quiz Arena**
   - Configurable source document, topic, question count, difficulty (Easy/Medium/Hard), and type (Multiple Choice / Short Answer).
   - Interactive single-question view with Previous/Next and pre-submit confirmation.
   - Automated grading, topic breakdown, weak-area detection, and SQLite persistence.

5. **Flashcards**
   - Generation from entire documents, specific topics, or saved summaries.
   - Flip, next, previous, shuffle, restart, delete, and status marking (`understood`, `needs_revision`) with prioritized revision mode.

6. **Dashboard & Learning Analytics**
   - Real SQLite-backed KPIs, Plotly charts, weak topic detection, and personalized recommendations.

## Non-Functional Requirements

- **Security:** API keys loaded via `.env`/environment variables; never logged or committed. Safe parameterized SQLite queries and sanitized file paths.
- **Reliability:** Graceful handling of corrupt/encrypted/scanned PDFs, invalid model JSON, API rate limits, and network errors.
