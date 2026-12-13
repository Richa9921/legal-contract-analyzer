-- schema.sql (SQLite)
-- Clause embeddings are not here: they live in ChromaDB, stored under the same id as the clause row.

CREATE TABLE IF NOT EXISTS contracts (
    id TEXT PRIMARY KEY,  -- the document_id (UUID) returned by /upload
    filename TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'processing'
        CHECK (status IN ('processing', 'ready', 'failed'))
);

CREATE TABLE IF NOT EXISTS clauses (
    id INTEGER PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES contracts(id),
    content TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_clauses_document_id ON clauses(document_id);
