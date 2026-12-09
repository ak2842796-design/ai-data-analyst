import os
import shutil
import sqlite3
import threading

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

DB_PATH = os.getenv("OLIST_DB", "olist.db")
CHROMA_DIR = "chroma_schema"

emb = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
_lock = threading.Lock()


def build_docs():
    conn = sqlite3.connect(DB_PATH)
    tables = conn.execute(
        "SELECT name, sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL"
    ).fetchall()

    docs = []
    for name, ddl in tables:
        cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{name}")')]
        sample = str(conn.execute(f'SELECT * FROM "{name}" LIMIT 2').fetchall())[:300]
        text = f"Table: {name}\nColumns: {', '.join(cols)}\nSample rows: {sample}"
        docs.append(Document(page_content=text, metadata={"table": name, "ddl": ddl}))
    conn.close()
    return docs


def ensure_index():
    """Index khaali ho (jaise Render ke fresh start par) to khud bana lo."""
    with _lock:
        vs = Chroma(persist_directory=CHROMA_DIR, embedding_function=emb)
        if vs._collection.count() == 0:
            vs.add_documents(build_docs())
            print(f"Indexed {vs._collection.count()} tables")
        return vs


def full_schema(db_path: str, sample_rows: int = 3) -> str:
    """Chhote (uploaded) database ka poora schema + sample rows."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL"
        ).fetchall()
        parts = []
        for name, ddl in tables:
            sample = conn.execute(f'SELECT * FROM "{name}" LIMIT {sample_rows}').fetchall()
            parts.append(f"{ddl}\n-- sample rows: {str(sample)[:500]}")
        return "\n\n".join(parts)
    finally:
        conn.close()


def retrieve_schema(question: str, db_path: str = DB_PATH, k: int = 5) -> str:
    if db_path != DB_PATH:  # uploaded file: RAG ki zarurat nahi
        return full_schema(db_path)
    results = ensure_index().similarity_search(question, k=k)
    print("Retrieved tables:", [d.metadata["table"] for d in results])
    return "\n\n".join(d.metadata["ddl"] for d in results)


if __name__ == "__main__":
    shutil.rmtree(CHROMA_DIR, ignore_errors=True)  # DB badli ho to index dobara banao
    print(retrieve_schema("Which product categories sell the most?"))