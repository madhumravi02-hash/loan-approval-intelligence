
import sqlite3
import json
from pathlib import Path
from datetime import datetime

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Database location
DB_PATH = BASE_DIR / "loan_approval.db"


def get_connection():
    """Create a connection to the SQLite database."""
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    """Create the prediction history table if it does not exist."""
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                applicant_data TEXT NOT NULL,
                prediction TEXT NOT NULL,
                prediction_label TEXT,
                approval_probability REAL,
                threshold REAL
            )
        """)


def save_prediction(applicant_data, result):
    """Save an applicant's prediction to the database."""
    with get_connection() as connection:
        connection.execute("""
            INSERT INTO predictions (
                created_at,
                applicant_data,
                prediction,
                prediction_label,
                approval_probability,
                threshold
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().isoformat(timespec="seconds"),
            json.dumps(applicant_data),
            str(result.get("prediction", "")),
            result.get("label"),
            result.get("approval_probability"),
            result.get("threshold")
        ))


def get_all_predictions():
    """Retrieve prediction history, newest first."""
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT * FROM predictions
            ORDER BY id DESC
        """).fetchall()

        return [dict(row) for row in rows]
