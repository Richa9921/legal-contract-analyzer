# Legal Contract Analyzer

A RAG app: the user uploads a legal contract and asks questions about it. Every answer must be grounded in, and quote, the contract's actual clauses, never the model's general knowledge. This is a document Q&A tool, not legal advice.

The project follows a course (FastAPI + OpenAI + Postgres/pgvector), but this project deliberately swaps the stack:
- LLM: Ollama, running locally. Chat model `llama3.1` (8B, already installed). Embeddings: `nomic-embed-text` (installed, 768 dims; prefix clauses with `search_document: ` and questions with `search_query: `).
- Vector store: ChromaDB (`PersistentClient`, data in `chroma_data/`). Contract records and upload status live in SQLite.
- Keyword search: BM25 in Python (`rank_bm25`), merged with vector results by reciprocal rank fusion.
- No OpenAI and no Postgres. When a course task says "OpenAI" or "pgvector", do the Ollama/ChromaDB equivalent.

Full plan: https://claude.ai/artifact/QnFXHrbfTmLniMGk4QGMpf

## Design rules
- Split contracts into clauses using their own numbering (1.1, 1.1(a), Section 5.2), not fixed-size chunks.
- `/ask` gives the model only the retrieved clauses, labeled [C1], [C2]...; the answer must use Ollama's `format` JSON schema: status (answered | not_found | ambiguous), answer, citations [{label, quote}].
- Code verifies every quote appears verbatim in its clause before returning the answer.
- When nothing relevant is found, say "I could not find a clause addressing this", not "the contract does not say".
- Set Ollama `num_ctx` explicitly (e.g. 8192) and temperature 0 for answers.

## Course task order
1. Building the API with FastAPI: (1) basic endpoints [DONE: app/main.py with GET / and stub POST /ask], (2) integrate the LLM (Ollama instead of OpenAI) [DONE, since replaced by `ask_llm_with_context`], (3) testing script [DONE: test_api.py, uses `requests` over real HTTP against the running server; does not import the app or mock the LLM].
2. Managing and parsing contracts: improve upload [DONE: POST /upload in app/main.py, .txt and .pdf only per the course, 20 MB cap, saved as uploads/<document_id><ext>; DOCX not accepted yet], parse text contracts [DONE: app/parsing.py `parse_text_file` + `chunk_text` (500-word sliding window, per the course); tested with sample_contract.txt. `split_clauses` splits by clause number and is what uploads use, with `chunk_text` as fallback for unnumbered or very long text], parse scanned contracts with OCR [DONE: `parse_pdf_file` + `parse_document` in app/parsing.py, pdf2image + pytesseract; needs `brew install tesseract poppler`; OCRs every PDF, even ones with a text layer; tested with scanned_contract.pdf, a simulated scan of sample_contract.txt].
3. Database: create and test DB (ChromaDB + SQLite) [DONE: schema.sql + app/database.py. SQLite `contracts.db` has contracts(id, filename, status) and clauses(id, document_id, content); ChromaDB collection `clauses` holds embeddings under str(clauses.id) with document_id metadata; 768 dims, cosine; `python -m app.database` creates and checks both], background tasks [DONE: `process_contract` in app/main.py; /upload returns status processing, the job ends in ready or failed; errors go to the server log], integrate DB with FastAPI [DONE: `retrieve_context` (vector + BM25, rank fusion, k=4) and `ask_llm_with_context` (JSON schema, quotes verified by `verify_citations`) in app/main.py; optional `document_id` on /ask limits it to one contract. Scored 28/33 on sample_contract.txt questions; known misses: assignment, lost profits, party names, and one answer that dropped a condition], end-to-end tests [DONE: `test_upload_and_ask` in test_api.py; waits on the 409 from /ask, checks the 90-day answer and clause 4.2 citation; each run adds a sample_contract.txt record to the live database].

## Run
```
source .venv/bin/activate
uvicorn app.main:app --reload    # http://127.0.0.1:8000/docs
```

## Status (2026-12-13)
All course tasks are done. Known limits:
- llama3.1 8B often answers not_found when a clause forbids something or requires consent (assignment, subletting, lost profits), even when that clause is retrieved. Adding a prompt rule for this was tried and did not help; a larger model is the next thing to try.
- A verified quote can still come with an answer that leaves out a condition.
- No UI, auth, DOCX upload, or way to list or delete contracts.
