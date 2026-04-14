"""
One-time setup: seed the SQLite database and index the schema into ChromaDB.

Run: python -m app.setup
"""
from app.database import DB_PATH, initialise
from app.schema_indexer import index_schema

if __name__ == "__main__":
    print("Step 1/2 — Seeding SQLite database...")
    conn = initialise()
    conn.close()
    print(f"  Database ready at {DB_PATH}")

    print("Step 2/2 — Indexing schema into ChromaDB...")
    collection = index_schema(DB_PATH)
    print(f"  {collection.count()} chunks indexed")

    print("\nSetup complete. Start the server with:")
    print("  uvicorn app.main:app --reload")
