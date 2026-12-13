# Legal Contract Analyzer

An API that answers questions about a contract using only the contract's own clauses. Upload a text file or a scanned PDF, ask a question, and get an answer with quotes from the clauses that support it.

Everything runs on your own machine: the language model, the OCR and the databases. No contract text is sent to a cloud service.

> This is a document Q&A project, not legal advice. Check every answer against the clauses it cites.

## Example

```json
POST /ask
{"question": "How much notice is needed to terminate for convenience?", "document_id": "0914c65f-..."}
```

```json
{
  "question": "How much notice is needed to terminate for convenience?",
  "status": "answered",
  "citations": [
    {
      "label": "C1",
      "quote": "ninety (90) days'",
      "clause": "4. TERM AND TERMINATION\n4.2 Either party may terminate this Agreement for convenience by giving the other party ninety (90) days' prior written notice.",
      "document_id": "0914c65f-...",
      "filename": "sample.txt"
    }
  ],
  "answer": "ninety (90) days' prior written notice is needed to terminate for convenience.",
  "clauses_used": 4
}
```

## How it works

**Upload** replies immediately, then processes the contract in the background:

1. Read the text. PDFs go through OCR (Tesseract).
2. Split it at the contract's own clause numbers, keeping each section heading with its clauses. Unnumbered or very long text is split into overlapping chunks instead.
3. Save the clauses in SQLite and their embeddings in ChromaDB.

**Ask** finds the relevant clauses before the model sees the question:

1. Search by meaning (embeddings) and by keyword (BM25), then merge the two rankings and keep the top 4 clauses.
2. Give the model only those clauses. Its output format requires a quote before any answer.
3. Check in code that each quote appears in the clause it cites. If none do, the answer is withheld.

When the clauses don't cover the question, the answer is "I could not find a clause addressing this."

**Built with:** FastAPI, Ollama (`llama3.1` and `nomic-embed-text`), ChromaDB, SQLite, Tesseract.

## Setup

You need Python 3.10 or later (developed on 3.14) and [Ollama](https://ollama.com), running.

```bash
# OCR tools
brew install tesseract poppler                        # macOS
sudo apt-get install tesseract-ocr poppler-utils      # Ubuntu/Debian

# Models (about 5 GB)
ollama pull llama3.1
ollama pull nomic-embed-text

# Python packages, from the project folder
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Start the API
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs to try it. Upload `sample_contract.txt` or `scanned_contract.pdf` (both fictional), then use the returned `document_id` in `/ask`.

To use another chat model or Ollama server, create a `.env` file:

```
OLLAMA_MODEL=llama3.1
OLLAMA_HOST=http://localhost:11434
```

## API

| Endpoint | What it does |
|---|---|
| `GET /` | Health check |
| `POST /upload` | Accepts a `.txt` or `.pdf` up to 20 MB and returns a `document_id` |
| `POST /ask` | Answers a `question`. Add `document_id` to search one contract; without it, all contracts are searched |

`/ask` returns `409` if the contract is still processing or could not be processed, and `404` if the `document_id` is unknown. The `status` in its reply is `answered`, `not_found` or `ambiguous`.

## Tests

With the server running:

```bash
python test_api.py
```

This uploads the sample contract, waits for it to be processed, and checks that the answer is correct and cites the right clause. Each run adds a copy of the sample contract to your local database.

## Accuracy and limits

On 33 questions about the sample contract, `llama3.1` (8B) got 28 right. This is a small, informal test, and some of the questions were used while tuning the prompt. Known problems:

- It often misses clauses that forbid something or require consent, such as "Can the agreement be assigned?"
- A verified quote proves the text exists, not that the answer is right. One answer left out a condition, which is why each citation includes the full clause.
- OCR has only been tested on clean, simulated scans, in English.
- Every PDF goes through OCR, even if its text is selectable.
- There is no user interface, login, Word upload, or way to list or delete contracts.

## Project layout

```
app/main.py       API, search, and grounded answers
app/parsing.py    Text extraction, OCR, and clause splitting
app/database.py   SQLite and ChromaDB connections
schema.sql        SQLite tables
test_api.py       End-to-end tests over HTTP
```
