# AI Data Analyst (Text-to-SQL + RAG + LangGraph)
![demo](screenshot.png)
Ask business questions in plain English and get the SQL, a result table, a chart and a short written insight, from the Olist Brazilian e-commerce database (~100k orders, 9 tables).

## Results

| Metric | Value |
|---|---|
| Execution accuracy (25-question benchmark) | **24/25 (96%)** |
| Unsafe write requests blocked | **4/4** |

The single miss differs only in month-label format (`01` vs `2017-01`) with identical counts. Accuracy is measured by comparing query *results* to gold SQL, not SQL text. See `evaluate.py` and `evaluation_results.csv`.

## Architecture

```mermaid
flowchart LR
    Q[Question] --> G[Intent guard]
    G -->|write request| R[Refuse]
    G --> S[Schema RAG<br/>ChromaDB]
    S --> W[SQL agent<br/>Gemini]
    W --> V[SQL validator]
    V -->|invalid| W
    V --> E[Execute<br/>read-only SQLite]
    E -->|error, max 3 retries| W
    E --> C[Chart]
    C --> X[Insight]
```

- **Schema RAG:** each table is embedded; only the 5 most relevant tables go into the prompt.
- **Self-correcting SQL agent:** failed or invalid queries are retried with the error message (max 3 attempts).
- **Defense in depth:** intent check, SELECT-only validator, read-only database connection.
- **Auto charts:** line chart for time columns, bar chart otherwise (rule-based).
- **Follow-up suggestions** after every answer.

## Tech stack
Python, LangGraph, LangChain, Gemini, ChromaDB, SQLite, FastAPI, Plotly.

## Run locally

1. Download the [Olist dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) from Kaggle and put the 9 CSV files in `data/`.
2. Setup:
   ```bash
   python3 -m venv venv && source venv/bin/activate
   pip install -r requirements.txt
   echo "GOOGLE_API_KEY=your_key" > .env
   python load_db.py        # builds olist.db
   python schema_rag.py     # builds the schema index
   ```
3. Start the app:
   ```bash
   uvicorn server:app --port 8000
   ```
   Open http://127.0.0.1:8000
4. Optional, run the benchmark: `python evaluate.py`

## Limitations
- Average latency is about 15 s per question (two LLM calls plus retrieval).
- Evaluated on 25 questions; harder multi-join questions may need more examples.