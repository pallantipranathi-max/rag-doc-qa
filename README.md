# Citation-Backed RAG Document Q&A API (`rag-doc-qa`)

A modular **Retrieval-Augmented Generation (RAG)** backend built with **FastAPI**, **ChromaDB**, and the **Google GenAI SDK**. Upload PDF documents, index semantic vector embeddings locally, and ask grounded questions with inline `[Source: filename, Page X]` citations and strict anti-hallucination guardrails.

---

## Architecture & Module Breakdown

| File | Responsibility |
| :--- | :--- |
| `main.py` | FastAPI application exposing `POST /documents/upload`, `POST /rag/ask`, and `GET /` health check with automatic temporary file cleanup (`finally:`). |
| `chunker.py` | Extracts text page-by-page via `pypdf` and splits content into sliding-window chunks (`chunk_size=500`, `overlap=100`) with source and page metadata. |
| `vector_store.py` | Generates semantic embeddings via `gemini-embedding-001` and persists vectors + metadata in a local `ChromaDB` collection (`upsert` idempotency). |
| `rag_engine.py` | Retrieves top-`k` semantic chunks, enforces strict context-only grounding prompts with `[Source, Page]` citations, and uses cascading model fallbacks (`gemini-3.8-flash` -> `gemini-3.5-flash-lite`). |
| `test_rag.py` | Automated `pytest` suite using `TestClient` and `monkeypatch` to verify chunk overlap, empty-index guardrails, and grounded citation responses with zero external API quota usage. |

---

## Key Engineering Decisions

* **Sliding-Window Overlap (`100` chars):** Prevents key facts sitting on a 500-character boundary from being cut in half, preserving surrounding context during vector retrieval.
* **Strict Anti-Hallucination Prompting:** Instructs the LLM to answer **only** from retrieved context chunks and explicitly return `"I cannot find that information in the provided documents."` when unsupported.
* **Zero-Quota `pytest` Suite:** Isolates external ChromaDB and Gemini SDK calls inside `vector_store.py` and `rag_engine.py` so `monkeypatch` swaps them out for fast, deterministic unit tests.

---

## Development & AI Transparency

I architected and wrote the core Python modules (`chunker.py`, `vector_store.py`, `rag_engine.py`, `main.py`, and `test_rag.py`) myself, using AI assistance solely as a debugging partner to verify SDK model updates, edge-case validation, and `pytest` mocking patterns.

---

## Quickstart

### 1. Clone & Set Up Virtual Environment
```bash
git clone https://github.com
cd rag-doc-qa
python -m venv venv
# Windows:
.\venv\Scripts\Activate.ps1
# macOS/Linux:
source venv/bin/activate
```

### 2. Install Dependencies & Configure Environment
```bash
pip install -r requirements.txt
```
Create a `.env` file in the project root:
```env
GEMINI_API_KEY=your_google_ai_studio_api_key
```

### 3. Run the API Server
```bash
uvicorn main:app --reload
```
Open interactive Swagger documentation at **`http://127.0.0`**.

### 4. Run Automated Tests
```bash
pytest -v
```
