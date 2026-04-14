"""
Schema Indexer — RAG pipeline for the SQLite real estate schema.

Workflow:
  1. Introspect SQLite (PRAGMA table_info, PRAGMA foreign_key_list)
  2. Build semantic chunks: one per table + one per FK relationship
  3. Embed chunks with OpenAI text-embedding-3-small
  4. Store in ChromaDB (persisted to ./chroma_db/)

Re-run any time the schema changes to refresh the vector store.
"""
import sqlite3
import textwrap
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from dotenv import load_dotenv
import os

load_dotenv()

CHROMA_PATH = Path(__file__).parent.parent / "chroma_db"
COLLECTION_NAME = "schema_chunks"

# Human-readable descriptions for each table — helps the LLM understand intent
TABLE_DESCRIPTIONS = {
    "properties": (
        "Rental properties in the portfolio. Tracks address, city, state, property type "
        "(single_family, multi_family, condo, townhouse), bedrooms, bathrooms, square footage, "
        "purchase price, current market value, and whether the property is active or inactive."
    ),
    "tenants": (
        "People who rent properties. Stores contact info (email, phone), monthly income, "
        "and credit score. A tenant is linked to a property through a lease."
    ),
    "leases": (
        "Lease agreements that connect a property to a tenant. Contains monthly rent amount, "
        "security deposit, start/end dates, and status (active, expired, terminated). "
        "One property can have multiple leases over time."
    ),
    "payments": (
        "Monthly rent payments made against a lease. Tracks due date, paid date, amount, "
        "and status (paid, pending, late, missed). Used to identify delinquent tenants "
        "and compute revenue."
    ),
    "maintenance_requests": (
        "Repair and maintenance jobs for properties. Categorized by type (plumbing, electrical, "
        "hvac, structural, appliance, other), priority (low, normal, high, emergency), "
        "and status (open, in_progress, completed, cancelled). Tracks cost and completion date."
    ),
}


def _get_table_schema(conn: sqlite3.Connection, table: str) -> list[dict]:
    """Return column metadata for a table."""
    cursor = conn.execute(f"PRAGMA table_info({table})")
    return [
        {"name": row["name"], "type": row["type"], "notnull": bool(row["notnull"]), "pk": bool(row["pk"])}
        for row in cursor.fetchall()
    ]


def _get_foreign_keys(conn: sqlite3.Connection, table: str) -> list[dict]:
    """Return FK relationships for a table."""
    cursor = conn.execute(f"PRAGMA foreign_key_list({table})")
    return [
        {"from_col": row["from"], "to_table": row["table"], "to_col": row["to"]}
        for row in cursor.fetchall()
    ]


def _build_table_chunk(table: str, columns: list[dict], fks: list[dict]) -> str:
    """Build a natural-language chunk for a single table."""
    col_lines = []
    for col in columns:
        parts = [f"  - {col['name']} ({col['type']})"]
        if col["pk"]:
            parts.append("PRIMARY KEY")
        if col["notnull"]:
            parts.append("NOT NULL")
        col_lines.append(" ".join(parts))

    fk_lines = []
    for fk in fks:
        fk_lines.append(f"  - {fk['from_col']} → {fk['to_table']}.{fk['to_col']}")

    chunk = f"TABLE: {table}\n"
    chunk += f"DESCRIPTION: {TABLE_DESCRIPTIONS.get(table, '')}\n"
    chunk += f"COLUMNS:\n" + "\n".join(col_lines)
    if fk_lines:
        chunk += f"\nFOREIGN KEYS:\n" + "\n".join(fk_lines)
    return chunk


def _build_relationship_chunk(tables: list[str], conn: sqlite3.Connection) -> str:
    """Build a chunk that describes the full entity-relationship structure."""
    lines = ["ENTITY RELATIONSHIPS (full schema join map):"]
    for table in tables:
        fks = _get_foreign_keys(conn, table)
        for fk in fks:
            lines.append(
                f"  - {table}.{fk['from_col']} REFERENCES {fk['to_table']}.{fk['to_col']}"
            )

    lines.append("")
    lines.append("COMMON JOIN PATTERNS:")
    lines.append("  - To find which tenant lives at a property:")
    lines.append("      properties → leases (property_id) → tenants (tenant_id)")
    lines.append("  - To compute revenue per property:")
    lines.append("      properties → leases (property_id) → payments (lease_id)")
    lines.append("  - To find maintenance cost per property:")
    lines.append("      properties → maintenance_requests (property_id)")
    lines.append("  - To find late/missed payments with tenant info:")
    lines.append("      payments → leases (lease_id) → tenants (tenant_id)")

    return "\n".join(lines)


def build_chunks(db_path: Path) -> list[dict]:
    """Introspect the database and return all schema chunks."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    tables = [
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
    ]

    chunks = []

    # One chunk per table
    for table in tables:
        columns = _get_table_schema(conn, table)
        fks = _get_foreign_keys(conn, table)
        text = _build_table_chunk(table, columns, fks)
        chunks.append({"id": f"table_{table}", "text": text, "metadata": {"type": "table", "table": table}})

    # One global relationship chunk
    rel_text = _build_relationship_chunk(tables, conn)
    chunks.append({"id": "relationships", "text": rel_text, "metadata": {"type": "relationships"}})

    conn.close()
    return chunks


def index_schema(db_path: Path) -> chromadb.Collection:
    """
    Build schema chunks, embed them, and store in ChromaDB.
    Returns the collection ready for querying.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not set in environment")

    embedding_fn = OpenAIEmbeddingFunction(
        api_key=api_key,
        model_name="text-embedding-3-small",
    )

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))

    # Delete and recreate to ensure fresh index
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )

    chunks = build_chunks(db_path)
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )

    print(f"Indexed {len(chunks)} schema chunks into ChromaDB at {CHROMA_PATH}")
    return collection


def get_collection() -> chromadb.Collection:
    """Load the existing ChromaDB collection (must have been indexed first)."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not set in environment")

    embedding_fn = OpenAIEmbeddingFunction(
        api_key=api_key,
        model_name="text-embedding-3-small",
    )

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    return client.get_collection(name=COLLECTION_NAME, embedding_function=embedding_fn)


def retrieve_schema_context(question: str, n_results: int = 3) -> str:
    """
    Query ChromaDB for schema chunks relevant to the question.
    Returns concatenated chunk text for injection into the LLM prompt.
    """
    collection = get_collection()
    results = collection.query(query_texts=[question], n_results=n_results)
    docs = results["documents"][0]
    return "\n\n---\n\n".join(docs)


if __name__ == "__main__":
    from app.database import DB_PATH, initialise

    # Ensure DB exists and is seeded
    conn = initialise()
    conn.close()

    index_schema(DB_PATH)
    print("Schema indexing complete.")
