"""SQLite connection and schema management for the KisanMitra API."""
from __future__ import annotations
import sqlite3
from pathlib import Path

DATABASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = DATABASE_DIR / "kisanmitra.db"
SCHEMA_PATH = DATABASE_DIR / "schema.sql"

def get_db() -> sqlite3.Connection:
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection

def initialize_database() -> None:
    schema = SCHEMA_PATH.read_text(encoding="utf-8")
    with get_db() as connection:
        connection.executescript(schema)
