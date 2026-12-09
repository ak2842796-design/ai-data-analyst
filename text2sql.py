import os
import re
import sqlite3
import pandas as pd
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from schema_rag import retrieve_schema

load_dotenv()

DB_PATH = os.getenv("OLIST_DB", "olist.db")
MODEL = "gemini-3.5-flash-lite"

llm = ChatGoogleGenerativeAI(model=MODEL)

def get_schema() -> str:
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL"
    ).fetchall()
    conn.close()
    return "\n\n".join(r[0] for r in rows)


PROMPT = """You are an expert SQLite analyst.
Given the schema below, write ONE SQLite SELECT query that answers the question.
Return ONLY the SQL, no explanation, no markdown.

Schema:
{schema}

Question: {question}
SQL:"""
def to_text(content) -> str:
    """Gemini kabhi string, kabhi list of blocks deta hai, dono handle karo."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if isinstance(block, dict):
            parts.append(block.get("text", ""))
        else:
            parts.append(str(block))
    return "".join(parts)

def clean_sql(text: str) -> str:
    text = re.sub(r"```(?:sql)?", "", text).strip()
    return text.rstrip(";") + ";"


def generate_sql(question: str) -> str:
    prompt = PROMPT.format(schema=retrieve_schema(question), question=question)
    return clean_sql(to_text(llm.invoke(prompt).content))
def run_sql(sql: str) -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    try:
        return pd.read_sql_query(sql, conn)
    finally:
        conn.close()


if __name__ == "__main__":
    questions = [
        "How many orders are there in total?",
        "Top 5 product categories by number of items sold",
        "Average review score by order status",
    ]
    for q in questions:
        print("\nQ:", q)
        sql = generate_sql(q)
        print("SQL:", sql)
        print(run_sql(sql))