import json
import traceback
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent import REFUSAL
from agent import app as agent_graph
from schema_rag import full_schema
from text2sql import DB_PATH, llm, to_text
from upload import MAX_BYTES, csv_to_db, db_path_for

app = FastAPI(title="AI Data Analyst")


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=300)
    dataset_id: Optional[str] = Field(default=None, max_length=64)


class FollowReq(BaseModel):
    question: str = Field(min_length=3, max_length=300)
    answer: str = Field(max_length=2000)
    dataset_id: Optional[str] = Field(default=None, max_length=64)


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    data = await file.read(MAX_BYTES + 1)  # limit se zyada kabhi memory mein nahi padhte
    try:
        return csv_to_db(file.filename or "data.csv", data)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/ask")
def ask(q: Query):
    question = q.question.strip()
    try:
        db_path = db_path_for(q.dataset_id) if q.dataset_id else DB_PATH
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        out = agent_graph.invoke({"question": question, "db_path": db_path})
    except Exception:
        traceback.print_exc()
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
    if r.dataset_id:
        try:
            schema = full_schema(db_path_for(r.dataset_id))
        except ValueError:
            return {"questions": []}
        context = f"a user's uploaded dataset with this schema:\n{schema}"
    else:
        context = (
            "an Olist Brazilian e-commerce database "
            "(orders, customers, products, sellers, payments, reviews)"
        )

    prompt = f"""A user is exploring {context}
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