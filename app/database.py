"""
SQLite database setup with a real estate sample schema.

Schema:
  properties        — rental properties
  tenants           — renters
  leases            — lease agreements linking properties and tenants
  payments          — rent payments against leases
  maintenance_requests — repair/maintenance jobs per property

This gives rich SQL queries:
  "Which properties generate the most revenue?"
  "Which tenants have missed payments?"
  "What's the average rent by city?"
  "Show open maintenance requests costing over $500"
"""
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent.parent / "real_estate.db"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # rows behave like dicts
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS properties (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            address       TEXT NOT NULL,
            city          TEXT NOT NULL,
            state         TEXT NOT NULL,
            property_type TEXT NOT NULL CHECK(property_type IN ('single_family','multi_family','condo','townhouse')),
            bedrooms      INTEGER,
            bathrooms     REAL,
            square_feet   INTEGER,
            purchase_price    REAL,
            market_value      REAL,
            status        TEXT DEFAULT 'active' CHECK(status IN ('active','inactive'))
        );

        CREATE TABLE IF NOT EXISTS tenants (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name      TEXT NOT NULL,
            email          TEXT UNIQUE NOT NULL,
            phone          TEXT,
            monthly_income REAL,
            credit_score   INTEGER
        );

        CREATE TABLE IF NOT EXISTS leases (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            property_id   INTEGER NOT NULL REFERENCES properties(id),
            tenant_id     INTEGER NOT NULL REFERENCES tenants(id),
            monthly_rent  REAL NOT NULL,
            security_deposit REAL,
            start_date    TEXT NOT NULL,
            end_date      TEXT NOT NULL,
            status        TEXT DEFAULT 'active' CHECK(status IN ('active','expired','terminated'))
        );

        CREATE TABLE IF NOT EXISTS payments (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            lease_id    INTEGER NOT NULL REFERENCES leases(id),
            amount      REAL NOT NULL,
            due_date    TEXT NOT NULL,
            paid_date   TEXT,
            status      TEXT DEFAULT 'pending' CHECK(status IN ('paid','pending','late','missed'))
        );

        CREATE TABLE IF NOT EXISTS maintenance_requests (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            property_id INTEGER NOT NULL REFERENCES properties(id),
            category    TEXT NOT NULL CHECK(category IN ('plumbing','electrical','hvac','structural','appliance','other')),
            description TEXT NOT NULL,
            priority    TEXT DEFAULT 'normal' CHECK(priority IN ('low','normal','high','emergency')),
            status      TEXT DEFAULT 'open' CHECK(status IN ('open','in_progress','completed','cancelled')),
            cost        REAL,
            created_at  TEXT NOT NULL,
            completed_at TEXT
        );
    """)
    conn.commit()


def seed_data(conn: sqlite3.Connection) -> None:
    """Insert sample data — skips if already seeded."""
    if conn.execute("SELECT COUNT(*) FROM properties").fetchone()[0] > 0:
        return

    conn.executescript("""
        INSERT INTO properties (address, city, state, property_type, bedrooms, bathrooms, square_feet, purchase_price, market_value) VALUES
          ('123 Oak St',   'Austin',  'TX', 'single_family', 3, 2.0, 1800, 350000, 420000),
          ('456 Elm Ave',  'Austin',  'TX', 'multi_family',  4, 3.0, 2400, 480000, 550000),
          ('789 Pine Rd',  'Dallas',  'TX', 'condo',         2, 1.0, 1100, 220000, 260000),
          ('321 Maple Dr', 'Houston', 'TX', 'single_family', 4, 2.5, 2200, 400000, 470000),
          ('654 Cedar Ln', 'Austin',  'TX', 'townhouse',     3, 2.5, 1600, 310000, 375000);

        INSERT INTO tenants (full_name, email, phone, monthly_income, credit_score) VALUES
          ('Alice Johnson', 'alice@email.com', '512-111-2222', 8500,  740),
          ('Bob Smith',     'bob@email.com',   '512-333-4444', 6200,  690),
          ('Carol White',   'carol@email.com', '214-555-6666', 11000, 780),
          ('David Brown',   'david@email.com', '713-777-8888', 7800,  720),
          ('Eva Martinez',  'eva@email.com',   '512-999-0000', 9200,  760);

        INSERT INTO leases (property_id, tenant_id, monthly_rent, security_deposit, start_date, end_date, status) VALUES
          (1, 1, 2400, 2400, '2024-01-01', '2024-12-31', 'active'),
          (2, 2, 1800, 1800, '2024-02-01', '2025-01-31', 'active'),
          (3, 3, 1500, 1500, '2023-06-01', '2024-05-31', 'expired'),
          (4, 4, 2200, 2200, '2024-03-01', '2025-02-28', 'active'),
          (5, 5, 2000, 2000, '2024-04-01', '2025-03-31', 'active');

        INSERT INTO payments (lease_id, amount, due_date, paid_date, status) VALUES
          (1, 2400, '2024-01-01', '2024-01-01', 'paid'),
          (1, 2400, '2024-02-01', '2024-02-03', 'paid'),
          (1, 2400, '2024-03-01', '2024-03-01', 'paid'),
          (2, 1800, '2024-02-01', '2024-02-01', 'paid'),
          (2, 1800, '2024-03-01', '2024-03-10', 'late'),
          (2, 1800, '2024-04-01', NULL,          'missed'),
          (4, 2200, '2024-03-01', '2024-03-01', 'paid'),
          (4, 2200, '2024-04-01', '2024-04-02', 'paid'),
          (5, 2000, '2024-04-01', '2024-04-01', 'paid'),
          (5, 2000, '2024-05-01', NULL,          'pending');

        INSERT INTO maintenance_requests (property_id, category, description, priority, status, cost, created_at, completed_at) VALUES
          (1, 'plumbing',   'Leaking kitchen faucet',         'normal',    'completed', 150,  '2024-02-10', '2024-02-12'),
          (1, 'hvac',       'AC not cooling properly',        'high',      'completed', 850,  '2024-03-05', '2024-03-07'),
          (2, 'electrical', 'Outlet sparking in living room', 'emergency', 'completed', 320,  '2024-01-20', '2024-01-21'),
          (2, 'appliance',  'Dishwasher not draining',        'normal',    'open',      NULL, '2024-04-15', NULL),
          (3, 'structural', 'Crack in bedroom wall',          'high',      'in_progress', NULL, '2024-03-28', NULL),
          (4, 'plumbing',   'Water heater replacement',       'high',      'completed', 1200, '2024-02-01', '2024-02-03'),
          (5, 'other',      'Fence repair needed',            'low',       'open',      NULL, '2024-04-20', NULL);
    """)
    conn.commit()


def initialise() -> sqlite3.Connection:
    """Create schema and seed data. Returns an open connection."""
    conn = get_connection()
    create_schema(conn)
    seed_data(conn)
    return conn
