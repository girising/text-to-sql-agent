# Text-to-SQL Agent

Ask natural-language questions about a real estate portfolio. A **LangGraph** agent retrieves relevant schema context from **ChromaDB** (RAG), generates SQL with **GPT-4o**, validates it, executes it against **SQLite**, and returns a plain-English answer.

## Architecture

```
User Question
     │
     ▼
┌─────────────────┐
│ retrieve_schema │  ← ChromaDB (text-embedding-3-small)
│   (RAG node)    │    Finds schema chunks relevant to the question
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  generate_sql   │  ← GPT-4o
│   (LLM node)    │    Writes a SQLite SELECT query
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  validate_sql   │  ← EXPLAIN QUERY PLAN (SQLite)
│  (check node)   │    Catches syntax errors, retries up to 3×
└────────┬────────┘
         │ (loop back to generate_sql on error)
         ▼
┌─────────────────┐
│  execute_sql    │  ← SQLite
│  (query node)   │    Runs the validated query
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ format_answer   │  ← GPT-4o
│  (LLM node)     │    Turns raw rows into a plain-English answer
└─────────────────┘
```

## RAG Pipeline

The schema is chunked semantically — one chunk per table (with description, columns, foreign keys) plus one global relationship chunk with join patterns. Chunks are embedded with `text-embedding-3-small` and stored in **ChromaDB** (cosine similarity). At query time, the top-4 most relevant chunks are injected into the GPT-4o prompt.

This means the LLM only sees the tables relevant to the question — not the entire schema — which improves accuracy and reduces token usage.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your OpenAI API key
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY

# 3. Seed the database and index the schema (run once)
python -m app.setup

# 4. Start the API
uvicorn app.main:app --reload
```

API docs: `http://localhost:8000/docs`

## Example Questions

```bash
# Ask a question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Which properties generate the most revenue?"}'

# Re-index schema after changes
curl -X POST http://localhost:8000/index
```

**Example response:**
```json
{
  "question": "Which properties generate the most revenue?",
  "sql": "SELECT p.address, p.city, SUM(py.amount) AS total_revenue FROM properties p JOIN leases l ON l.property_id = p.id JOIN payments py ON py.lease_id = l.id WHERE py.status = 'paid' GROUP BY p.id ORDER BY total_revenue DESC LIMIT 50",
  "row_count": 3,
  "rows": [
    {"address": "123 Oak St", "city": "Austin", "total_revenue": 7200.0},
    {"address": "321 Maple Dr", "city": "Houston", "total_revenue": 4400.0},
    {"address": "654 Cedar Ln", "city": "Austin", "total_revenue": 2000.0}
  ],
  "answer": "The top revenue-generating property is 123 Oak St in Austin with $7,200 in paid rent, followed by 321 Maple Dr in Houston at $4,400, and 654 Cedar Ln in Austin at $2,000."
}
```

## Sample Questions to Try

| Question | What it tests |
|----------|--------------|
| Which properties generate the most revenue? | JOIN across 3 tables, GROUP BY, ORDER BY |
| Which tenants have missed or late payments? | Filter by payment status, tenant JOIN |
| What is the average rent by city? | AVG aggregate, GROUP BY city |
| Show open maintenance requests costing over $500 | WHERE filter on status + cost |
| Which tenant has the highest credit score? | Single-table query, ORDER BY |
| How many active leases does each property have? | COUNT, GROUP BY, status filter |

## Database Schema

```
properties        — rental properties (address, city, type, bedrooms, market value)
tenants           — renters (contact info, income, credit score)
leases            — connects property ↔ tenant (rent, dates, status)
payments          — monthly rent payments (amount, due date, status: paid/late/missed)
maintenance_requests — repairs (category, priority, cost, status)
```

## Tech Stack

- **LangGraph** — agent orchestration with conditional retry loop
- **GPT-4o** — SQL generation and answer formatting
- **text-embedding-3-small** — schema chunk embeddings
- **ChromaDB** — local vector store (persisted to `./chroma_db/`)
- **SQLite** — lightweight real estate sample database
- **FastAPI** — REST API wrapper
