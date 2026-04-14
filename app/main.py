"""
Text-to-SQL Agent — FastAPI server

Endpoints:
  POST /ask          — ask a natural-language question, returns SQL + answer
  POST /index        — re-index the schema into ChromaDB (run once or after schema changes)
  GET  /health       — liveness check
  GET  /docs         — Swagger UI (auto-generated)

Quick start:
  python -m app.setup     # seed DB + index schema (run once)
  uvicorn app.main:app --reload
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.agent import ask
from app.database import DB_PATH, initialise
from app.schema_indexer import index_schema

app = FastAPI(
    title="Text-to-SQL Agent",
    description=(
        "Ask natural-language questions about a real estate portfolio. "
        "A LangGraph agent retrieves relevant schema context from ChromaDB (RAG), "
        "generates SQL with GPT-4o, validates it, executes it against SQLite, "
        "and returns a plain-English answer."
    ),
    version="1.0.0",
)


# ── Schemas ───────────────────────────────────────────────────────────────────

class QuestionRequest(BaseModel):
    question: str

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"question": "Which properties generate the most revenue?"},
                {"question": "Which tenants have missed payments?"},
                {"question": "What is the average rent by city?"},
            ]
        }
    }


class QuestionResponse(BaseModel):
    question: str
    sql: str
    row_count: int
    rows: list[dict]
    answer: str


class IndexResponse(BaseModel):
    status: str
    chunks_indexed: int


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=QuestionResponse)
def ask_question(payload: QuestionRequest):
    """
    Ask a natural-language question about the real estate database.

    The agent will:
    1. Retrieve relevant schema context from ChromaDB (RAG)
    2. Generate a SQLite query with GPT-4o
    3. Validate the SQL (retry up to 3× on error)
    4. Execute the query
    5. Format a plain-English answer with GPT-4o
    """
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = ask(payload.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return QuestionResponse(
        question=result["question"],
        sql=result["sql"],
        row_count=len(result["rows"]),
        rows=result["rows"][:100],  # cap payload size
        answer=result["answer"],
    )


@app.post("/index", response_model=IndexResponse)
def reindex_schema():
    """
    Re-index the SQLite schema into ChromaDB.

    Run this once on first startup, or any time you change the database schema.
    Existing index is replaced.
    """
    try:
        # Ensure DB exists and is seeded
        conn = initialise()
        conn.close()

        collection = index_schema(DB_PATH)
        count = collection.count()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return IndexResponse(status="ok", chunks_indexed=count)
