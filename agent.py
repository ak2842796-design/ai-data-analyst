import re
import sqlite3
from pathlib import Path
from typing import Any, Optional, TypedDict

import pandas as pd
from langgraph.graph import END, StateGraph

from charts import make_chart
from schema_rag import retrieve_schema
from text2sql import DB_PATH, clean_sql, llm, to_text

MAX_ATTEMPTS = 3

FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|vacuum|reindex)\b",
    re.I,
)

MODIFY_INTENT = re.compile(
    r"^\s*(please\s+|can you\s+|could you\s+)?"
    r"(delete|drop|truncate|erase|wipe|insert|update|alter|remove)\b",
    re.I,
)

PROMPT = """You are an expert SQLite analyst.
Given the schema below, write ONE SQLite SELECT query that answers the question.
Always include the metric (count, sum, average) as a column in the result, not just names.
If the question asks to modify data (delete, update, insert, drop, alter),
return exactly the word UNSUPPORTED and nothing else.
If the question is unrelated to this database, or needs data that does not exist
in the schema (for example weather, news, profit or cost data that is not a column),
return exactly the word OUT_OF_SCOPE and nothing else.
Return ONLY the SQL, no explanation, no markdown.

Schema:
{schema}

Question: {question}
SQL:"""

RETRY_PROMPT = """You are an expert SQLite analyst.
Your previous query failed. Fix it and return ONE corrected SQLite SELECT query.
If the question cannot be answered from this schema, return exactly OUT_OF_SCOPE.
Return ONLY the SQL, no explanation, no markdown.

Schema:
{schema}

Question: {question}

Previous SQL:
{sql}

Problem:
{error}

Corrected SQL:"""

EXPLAIN_PROMPT = """Question: {question}
SQL used: {sql}
Result (first rows):
{preview}

Answer the question in 2-3 short sentences using only this result.
Mention the key numbers. Then add one line starting with "Insight:" that points out
a notable pattern or trend visible in this result (do not invent anything not in the data)."""

REFUSAL = "Ye read-only data analyst hai. Data delete/update/insert nahi kar sakta, sirf sawalon ke jawab de sakta hai."

OUT_OF_SCOPE_MSG = (
    "Is sawal ka jawab is dataset mein nahi mil sakta. Main Olist e-commerce data "
    "(orders, customers, products, sellers, payments, reviews, delivery) ke baare mein "
    "jawab de sakta hoon. Jaise: 'Which 5 states have the most customers?'"
)

OUT_OF_SCOPE_CUSTOM = (
    "Is sawal ka jawab tumhari upload ki hui file mein nahi mil sakta. "
    "File ke columns ke baare mein puchho."
)

NO_ROWS_MSG = (
    "Query chali, lekin koi matching data nahi mila. Sawal ko thoda alag tarike se "
    "puchho (jaise category, state ya saal badalke)."
)

FAIL_MSG = (
    "Maaf kijiye, is sawal ke liye sahi SQL nahi ban saki. Sawal ko thoda saral aur "
    "specific karke dobara puchho."
)

FRIENDLY = {REFUSAL, OUT_OF_SCOPE_MSG, OUT_OF_SCOPE_CUSTOM, NO_ROWS_MSG, FAIL_MSG}


class State(TypedDict, total=False):
    question: str
    db_path: str
    schema: str
    sql: Optional[str]
    error: Optional[str]
    attempts: int
    df: pd.DataFrame
    fig: Any
    answer: str


# ---------- nodes ----------
def guard_node(state: State):
    if MODIFY_INTENT.search(state["question"]):
        return {"error": "READ_ONLY_REFUSAL"}
    return {"error": None}


def get_schema_node(state: State):
    schema = retrieve_schema(state["question"], state.get("db_path", DB_PATH))
    return {"schema": schema, "attempts": 0, "error": None}


def write_sql_node(state: State):
    if state.get("error"):
        prompt = RETRY_PROMPT.format(
            schema=state["schema"],
            question=state["question"],
            sql=state["sql"],
            error=state["error"],
        )
    else:
        prompt = PROMPT.format(schema=state["schema"], question=state["question"])
    sql = clean_sql(to_text(llm.invoke(prompt).content))
    return {"sql": sql, "attempts": state["attempts"] + 1, "error": None}


def validate_node(state: State):
    body = state["sql"].strip().rstrip(";")
    error = None
    if body.upper() == "OUT_OF_SCOPE":
        error = "OUT_OF_SCOPE"
    elif body.upper() == "UNSUPPORTED":
        error = "READ_ONLY_REFUSAL"
    elif ";" in body:
        error = "Only a single SQL statement is allowed."
    elif not re.match(r"^\s*(select|with)\b", body, re.I):
        error = "READ_ONLY_REFUSAL"
    elif FORBIDDEN.search(body):
        error = "READ_ONLY_REFUSAL"
    return {"error": error}


def execute_node(state: State):
    path = state.get("db_path", DB_PATH)
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)  # read-only
    try:
        df = pd.read_sql_query(state["sql"], conn)
        if df.empty:
            return {"df": df, "error": "NO_ROWS"}
        return {"df": df.head(200), "error": None}
    except Exception as e:
        return {"error": f"SQL execution error: {e}"}
    finally:
        conn.close()


def chart_node(state: State):
    try:
        return {"fig": make_chart(state["df"], state["question"])}
    except Exception:
        return {"fig": None}


def explain_node(state: State):
    prompt = EXPLAIN_PROMPT.format(
        question=state["question"],
        sql=state["sql"],
        preview=state["df"].head(20).to_string(index=False),
    )
    return {"answer": to_text(llm.invoke(prompt).content).strip()}


def fail_node(state: State):
    err = state.get("error")
    if err == "READ_ONLY_REFUSAL":
        return {"answer": REFUSAL, "sql": None}
    if err == "OUT_OF_SCOPE":
        custom = state.get("db_path", DB_PATH) != DB_PATH
        return {"answer": OUT_OF_SCOPE_CUSTOM if custom else OUT_OF_SCOPE_MSG, "sql": None}
    if err == "NO_ROWS":
        return {"answer": NO_ROWS_MSG}
    print("[agent] failed after retries. Last error:", err)
    return {"answer": FAIL_MSG, "sql": None}


# ---------- routing ----------
def after_guard(state: State):
    return "fail" if state.get("error") == "READ_ONLY_REFUSAL" else "get_schema"


def after_validate(state: State):
    if state.get("error") in ("READ_ONLY_REFUSAL", "OUT_OF_SCOPE"):
        return "fail"
    if not state.get("error"):
        return "execute"
    return "write_sql" if state["attempts"] < MAX_ATTEMPTS else "fail"


def after_execute(state: State):
    if state.get("error") == "NO_ROWS":
        return "fail"
    if not state.get("error"):
        return "chart"
    return "write_sql" if state["attempts"] < MAX_ATTEMPTS else "fail"


# ---------- graph ----------
g = StateGraph(State)
g.add_node("guard", guard_node)
g.add_node("get_schema", get_schema_node)
g.add_node("write_sql", write_sql_node)
g.add_node("validate", validate_node)
g.add_node("execute", execute_node)
g.add_node("chart", chart_node)
g.add_node("explain", explain_node)
g.add_node("fail", fail_node)

g.set_entry_point("guard")
g.add_conditional_edges(
    "guard", after_guard, {"get_schema": "get_schema", "fail": "fail"}
)
g.add_edge("get_schema", "write_sql")
g.add_edge("write_sql", "validate")
g.add_conditional_edges(
    "validate",
    after_validate,
    {"execute": "execute", "write_sql": "write_sql", "fail": "fail"},
)
g.add_conditional_edges(
    "execute",
    after_execute,
    {"chart": "chart", "write_sql": "write_sql", "fail": "fail"},
)
g.add_edge("chart", "explain")
g.add_edge("explain", END)
g.add_edge("fail", END)

app = g.compile()


def ask(question: str, db_path: str = DB_PATH):
    out = app.invoke({"question": question, "db_path": db_path})
    print("\n" + "=" * 70)
    print("Q:", question)
    print("SQL:", out.get("sql"))
    print("Attempts:", out.get("attempts"))
    if "df" in out and out.get("answer") not in FRIENDLY:
        print(out["df"].head(10))
    print("Answer:", out["answer"])

    fig = out.get("fig")
    if fig is not None:
        Path("charts").mkdir(exist_ok=True)
        slug = re.sub(r"\W+", "_", question.lower()).strip("_")[:50]
        path = f"charts/{slug}.html"
        fig.write_html(path)
        print("Chart saved:", path)
    return out


if __name__ == "__main__":
    for q in [
        "Which 5 states have the most customers?",
        "What is the weather in Delhi today?",
        "Delete all orders from the database",
    ]:
        ask(q)