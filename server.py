import json
import traceback

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent import REFUSAL
from agent import app as agent_graph
from text2sql import llm, to_text

app = FastAPI(title="AI Data Analyst")


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=300)


class FollowReq(BaseModel):
    question: str = Field(min_length=3, max_length=300)
    answer: str = Field(max_length=2000)


@app.post("/ask")
def ask(q: Query):
    question = q.question.strip()
    try:
        out = agent_graph.invoke({"question": question})
    except Exception:
        traceback.print_exc()  # asli error terminal mein, user ko generic message
        raise HTTPException(status_code=500, detail="Kuch gadbad hui, dobara try karo.")

    df = out.get("df")
    fig = out.get("fig")
    return {
        "question": question,
        "sql": out.get("sql"),
        "answer": out.get("answer"),
        "refused": out.get("answer") == REFUSAL,
        "table": json.loads(df.head(50).to_json(orient="split")) if df is not None else None,
        "chart": json.loads(fig.to_json()) if fig is not None else None,
    }


@app.post("/followups")
def followups(r: FollowReq):
    prompt = f"""A user is exploring an Olist Brazilian e-commerce database
(orders, customers, products, sellers, payments, reviews).
They asked: {r.question}
Answer given: {r.answer}

Suggest 3 short follow-up questions a business user might ask next.
Each must be answerable with a single SQL query on this database.
One per line, no numbering, no extra text."""
    try:
        text = to_text(llm.invoke(prompt).content)
        qs = [l.strip(" -•*\t") for l in text.splitlines() if l.strip()][:3]
    except Exception:
        traceback.print_exc()
        qs = []
    return {"questions": qs}


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def home():
    return FileResponse("static/index.html")