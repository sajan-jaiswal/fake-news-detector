"""
Stage 5: SQLite database helper for saving and reading analysis history.

Database file location: database/history.db
Every function accepts an optional db_path argument so tests can use a
temporary database without polluting the user's real history.
"""

from contextlib import closing
from datetime import datetime
from pathlib import Path
import sqlite3

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "database" / "history.db"


def _connect(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Ensure the database folder exists, open SQLite connection, and return it."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row  # Lets us access columns by name
    return conn


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Create the analysis_history table if it does not exist yet."""
    with closing(_connect(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analysis_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                input_type TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_analysis(
    text: str,
    input_type: str,
    prediction: str,
    confidence: float,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """
    Save one completed analysis record to SQLite.

    Args:
        text: The full analyzed English text.
        input_type: "text" or "image".
        prediction: "Likely Real", "Likely Fake", or "Uncertain".
        confidence: Confidence percentage (0.0 to 100.0).
        db_path: Optional path to SQLite database file.

    Returns:
        The new row ID.
    """
    init_db(db_path)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with closing(_connect(db_path)) as conn:
        cursor = conn.execute(
            """
            INSERT INTO analysis_history (text, input_type, prediction, confidence, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (text.strip(), input_type, prediction, float(confidence), timestamp),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_history(db_path: Path = DEFAULT_DB_PATH) -> list[dict]:
    """Return all saved analyses, newest first. Returns [] if the database is empty."""
    init_db(db_path)
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT id, text, input_type, prediction, confidence, created_at
            FROM analysis_history
            ORDER BY id DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def get_counts(db_path: Path = DEFAULT_DB_PATH) -> dict[str, int]:
    """
    Return total and per-category prediction counts.
    Handles an empty database safely by returning all zeros.
    """
    init_db(db_path)
    counts = {
        "total": 0,
        "Likely Real": 0,
        "Likely Fake": 0,
        "Uncertain": 0,
    }
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT prediction, COUNT(*) AS cnt
            FROM analysis_history
            GROUP BY prediction
            """
        ).fetchall()

    for row in rows:
        label = row["prediction"]
        cnt = int(row["cnt"])
        counts["total"] += cnt
        if label in counts:
            counts[label] += cnt

    return counts
