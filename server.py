import json
import time
import traceback
from collections import defaultdict, deque
from datetime import date
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent import REFUSAL
from agent import app as agent_graph
from schema_rag import full_schema
from text2sql import DB_PATH, llm, to_text
from upload import MAX_BYTES, csv_to_db, db_path_for

app = FastAPI(title="AI Data Analyst")

# ---------- rate limits (demo ko misuse se bachane ke liye) ----------
HITS = defaultdict(deque)
LIMIT = 16  # requests per IP per minute
WINDOW = 60
DAILY_CAP = 300  # poore demo ke liye roz ke max sawal
_day = {"day": date.today(), "count": 0}


def check_rate(request: Request):
    # basic protection: proxy ke peeche IP header se, asli guard DAILY_CAP hai
    fwd = request.headers.get("x-forwarded-for", "")
    ip = fwd.split(",")[0].strip() or (request.client.host if request.client else "unknown")
    now = time.time()
    q = HITS[ip]
    while q and now - q[0] > WINDOW:
        q.popleft()
    if len(q) >= LIMIT:
        raise HTTPException(status_code=429, detail="Bahut saare sawal ek saath. 1 minute ruko aur dobara try karo.")
    q.append(now)


def check_daily():
    today = date.today()
    if _day["day"] != today:
        _day["day"], _day["count"] = today, 0
    if _day["count"] >= DAILY_CAP:
        raise HTTPException(status_code=429, detail="Aaj ka demo limit khatam ho gaya. Kal try karo, ya GitHub se clone karke khud chalao.")
    _day["count"] += 1


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=300)
    dataset_id: Optional[str] = Field(default=None, max_length=64)


class FollowReq(BaseModel):
    question: str = Field(min_length=3, max_length=300)
    answer: str = Field(max_length=2000)
    dataset_id: Optional[str] = Field(default=None, max_length=64)


@app.post("/upload")
async def upload(request: Request, file: UploadFile = File(...)):
    check_rate(request)
    data = await file.read(MAX_BYTES + 1)
    try:
        return csv_to_db(file.filename or "data.csv", data)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/ask")
def ask(q: Query, request: Request):
    check_rate(request)
    question = q.question.strip()
    try:
        db_path = db_path_for(q.dataset_id) if q.dataset_id else DB_PATH
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    check_daily()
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
def followups(r: FollowReq, request: Request):
    check_rate(request)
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