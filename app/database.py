# app/database.py
# SQLite holds contracts and clause text; ChromaDB holds the clause embeddings.
import sqlite3
from pathlib import Path

import chromadb
from chromadb.config import Settings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATABASE_PATH = PROJECT_ROOT / "contracts.db"
SCHEMA_PATH = PROJECT_ROOT / "schema.sql"
CHROMA_DIR = PROJECT_ROOT / "chroma_data"


def get_connection():
    """Open a SQLite connection. The caller closes it."""
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")  # SQLite ignores foreign keys unless asked
    return conn


def init_db():
    """Create the tables if they don't exist yet. Safe to run more than once."""
    conn = get_connection()
    try:
        conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    finally:
        conn.close()


def get_clause_collection():
    """Open the ChromaDB collection of clause embeddings, creating it if needed."""
    chroma = chromadb.PersistentClient(
        path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False)
    )
    return chroma.get_or_create_collection(
        "clauses",
        embedding_function=None,  # we pass in embeddings made by Ollama
        configuration={"hnsw": {"space": "cosine"}},
    )


if __name__ == "__main__":
    init_db()
    conn = get_connection()
    print("SQLite:", tuple(conn.execute("SELECT 1").fetchone()))
    tables = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
    print("Tables:", [row["name"] for row in tables])
    conn.close()
    print("ChromaDB: connected,", get_clause_collection().count(), "embeddings stored")
