"""
Text-to-SQL LangGraph Agent

Nodes:
  retrieve_schema  → query ChromaDB for relevant schema chunks
  generate_sql     → GPT-4o writes a SQLite query from the question + schema context
  validate_sql     → parse/lint the SQL (no DB hit yet); retry if invalid
  execute_sql      → run the validated SQL against SQLite
  format_answer    → GPT-4o turns raw rows into a natural-language answer

State flows linearly:
  retrieve_schema → generate_sql → validate_sql → execute_sql → format_answer

On validation failure the agent loops back to generate_sql (max 3 retries).
"""
import sqlite3
import re
from typing import TypedDict, Annotated
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END

from app.schema_indexer import retrieve_schema_context
from app.database import DB_PATH, initialise

load_dotenv()

# ── LLM setup ────────────────────────────────────────────────────────────────

llm = ChatOpenAI(model="gpt-4o", temperature=0)


# ── Agent state ───────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    question: str           # original user question
    schema_context: str     # relevant chunks from ChromaDB
    sql: str                # generated SQL
    sql_error: str          # last validation/execution error
    retry_count: int        # number of SQL regeneration attempts
    rows: list[dict]        # raw query results
    answer: str             # final natural-language answer


MAX_RETRIES = 3


# ── Node functions ─────────────────────────────────────────────────────────────

def retrieve_schema(state: AgentState) -> AgentState:
    """Query ChromaDB for schema chunks most relevant to the question."""
    context = retrieve_schema_context(state["question"], n_results=4)
    return {**state, "schema_context": context}


def generate_sql(state: AgentState) -> AgentState:
    """Ask GPT-4o to write a SQL query based on the question and schema context."""
    retry_note = ""
    if state.get("sql_error") and state.get("retry_count", 0) > 0:
        retry_note = (
            f"\n\nPrevious attempt failed with this error:\n{state['sql_error']}\n"
            "Please fix the issue and return a corrected SQL query."
        )

    system = SystemMessage(content=textwrap.dedent("""
        You are a SQL expert for a SQLite real estate database.
        Given a user question and relevant schema information, write a single, correct SQLite SELECT query.

        Rules:
        - Output ONLY the raw SQL query, no markdown, no backticks, no explanation.
        - Use only tables and columns that exist in the provided schema context.
        - Use standard SQLite syntax (no RETURNING, no window functions unless necessary).
        - Prefer explicit JOINs over subqueries when possible.
        - Always alias aggregated columns (e.g., SUM(amount) AS total_amount).
        - For date comparisons use TEXT comparison (dates are stored as 'YYYY-MM-DD' strings).
        - Limit results to 50 rows unless the question asks for all.
    """).strip())

    human = HumanMessage(content=(
        f"SCHEMA CONTEXT:\n{state['schema_context']}\n\n"
        f"QUESTION: {state['question']}{retry_note}\n\n"
        "SQL QUERY:"
    ))

    response = llm.invoke([system, human])
    sql = response.content.strip()

    # Strip accidental markdown fences
    sql = re.sub(r"^```(?:sql)?\s*", "", sql, flags=re.IGNORECASE)
    sql = re.sub(r"\s*```$", "", sql)
    sql = sql.strip()

    return {**state, "sql": sql, "sql_error": ""}


def validate_sql(state: AgentState) -> AgentState:
    """
    Validate SQL by attempting to EXPLAIN QUERY PLAN against the real database.
    This catches syntax errors and references to non-existent tables/columns.
    """
    sql = state["sql"]

    # Basic safety check — only allow SELECT statements
    if not re.match(r"^\s*SELECT\b", sql, re.IGNORECASE):
        return {**state, "sql_error": "Only SELECT statements are allowed."}

    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute(f"EXPLAIN QUERY PLAN {sql}")
        return {**state, "sql_error": ""}
    except sqlite3.Error as e:
        return {**state, "sql_error": str(e), "retry_count": state.get("retry_count", 0) + 1}
    finally:
        conn.close()


def execute_sql(state: AgentState) -> AgentState:
    """Run the validated SQL and return rows as a list of dicts."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.execute(state["sql"])
        rows = [dict(row) for row in cursor.fetchall()]
        return {**state, "rows": rows}
    except sqlite3.Error as e:
        return {**state, "rows": [], "sql_error": str(e)}
    finally:
        conn.close()


def format_answer(state: AgentState) -> AgentState:
    """Ask GPT-4o to turn raw rows into a clear natural-language answer."""
    if state.get("sql_error") and not state.get("rows"):
        return {**state, "answer": f"I was unable to answer your question. Error: {state['sql_error']}"}

    rows = state["rows"]
    rows_text = "\n".join(str(r) for r in rows[:50]) if rows else "(no results)"

    system = SystemMessage(content=(
        "You are a helpful real estate data analyst. "
        "Given a user question and raw SQL query results, write a clear, concise answer. "
        "Be specific — include numbers, names, and dates from the results. "
        "If the result set is empty, say so clearly."
    ))

    human = HumanMessage(content=(
        f"QUESTION: {state['question']}\n\n"
        f"SQL USED:\n{state['sql']}\n\n"
        f"RESULTS ({len(rows)} rows):\n{rows_text}\n\n"
        "ANSWER:"
    ))

    response = llm.invoke([system, human])
    return {**state, "answer": response.content.strip()}


# ── Routing logic ──────────────────────────────────────────────────────────────

def should_retry(state: AgentState) -> str:
    """After validate_sql: retry generate_sql on error, else proceed."""
    if state.get("sql_error") and state.get("retry_count", 0) < MAX_RETRIES:
        return "generate_sql"
    return "execute_sql"


# ── Graph assembly ─────────────────────────────────────────────────────────────

import textwrap  # imported here so it's available in node closures

def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("retrieve_schema", retrieve_schema)
    graph.add_node("generate_sql", generate_sql)
    graph.add_node("validate_sql", validate_sql)
    graph.add_node("execute_sql", execute_sql)
    graph.add_node("format_answer", format_answer)

    graph.set_entry_point("retrieve_schema")
    graph.add_edge("retrieve_schema", "generate_sql")
    graph.add_edge("generate_sql", "validate_sql")
    graph.add_conditional_edges("validate_sql", should_retry, {
        "generate_sql": "generate_sql",
        "execute_sql": "execute_sql",
    })
    graph.add_edge("execute_sql", "format_answer")
    graph.add_edge("format_answer", END)

    return graph.compile()


# Singleton compiled graph
_agent = None


def get_agent():
    global _agent
    if _agent is None:
        _agent = build_graph()
    return _agent


def ask(question: str) -> dict:
    """
    Run the full agent pipeline for a natural-language question.
    Returns a dict with: question, sql, rows, answer.
    """
    agent = get_agent()
    initial_state: AgentState = {
        "question": question,
        "schema_context": "",
        "sql": "",
        "sql_error": "",
        "retry_count": 0,
        "rows": [],
        "answer": "",
    }
    result = agent.invoke(initial_state)
    return {
        "question": result["question"],
        "sql": result["sql"],
        "rows": result["rows"],
        "answer": result["answer"],
    }


if __name__ == "__main__":
    # Quick smoke test
    from app.database import initialise
    from app.schema_indexer import index_schema, DB_PATH as _DB

    conn = initialise()
    conn.close()
    index_schema(_DB)

    questions = [
        "Which properties generate the most revenue?",
        "Which tenants have missed or late payments?",
        "What is the average rent by city?",
        "Show open maintenance requests and their estimated cost.",
    ]

    for q in questions:
        print(f"\nQ: {q}")
        result = ask(q)
        print(f"SQL: {result['sql']}")
        print(f"A:   {result['answer']}")
