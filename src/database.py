"""
Storage helper for analysis history and dashboard counts.

- Locally: uses SQLite (database/history.db).
- Online (Streamlit Community Cloud): uses per-visitor Streamlit session state
  so each visitor sees only their own history and dashboard counts.

You can override detection manually with the environment variable:
    APP_STORAGE_MODE=session   (force per-visitor session state)
    APP_STORAGE_MODE=sqlite    (force local SQLite)
"""

from contextlib import closing
from datetime import datetime
import os
from pathlib import Path
import sqlite3

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "database" / "history.db"
SESSION_KEY = "session_history"


def is_cloud_environment() -> bool:
    """Return True when running on Streamlit Community Cloud (or forced to session mode)."""
    override = os.environ.get("APP_STORAGE_MODE", "").strip().lower()
    if override == "session":
        return True
    if override == "sqlite":
        return False

    # Streamlit Community Cloud indicators
    if os.environ.get("STREAMLIT_SHARING_MODE"):
        return True
    if os.environ.get("STREAMLIT_RUNTIME_ENV", "").strip().lower() == "cloud":
        return True
    if Path("/mount/src").exists():
        return True
    return False


# ---------------------------------------------------------
# Local SQLite functions (kept intact for local use & tests)
# ---------------------------------------------------------

def _connect(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Ensure the database folder exists, open SQLite connection, and return it."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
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
    """Save one completed analysis record to local SQLite and return its row ID."""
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
    """Return all saved SQLite analyses, newest first. Returns [] if empty."""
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
    """Return total and per-category counts from local SQLite."""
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


# ---------------------------------------------------------
# Mode-aware helpers used by the Streamlit pages
#   - Online -> per-visitor st.session_state (private)
#   - Local  -> SQLite database/history.db
# ---------------------------------------------------------

def _get_session_list() -> list[dict]:
    """Get or initialize this visitor's private history list in session state."""
    import streamlit as st

    if SESSION_KEY not in st.session_state:
        st.session_state[SESSION_KEY] = []
    return st.session_state[SESSION_KEY]


def record_analysis(
    text: str,
    input_type: str,
    prediction: str,
    confidence: float,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Save one record to session state (online) or SQLite (local)."""
    if is_cloud_environment():
        items = _get_session_list()
        new_id = len(items) + 1
        items.append(
            {
                "id": new_id,
                "text": text.strip(),
                "input_type": input_type,
                "prediction": prediction,
                "confidence": float(confidence),
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
        return new_id

    return save_analysis(text, input_type, prediction, confidence, db_path=db_path)


def fetch_history(db_path: Path = DEFAULT_DB_PATH) -> list[dict]:
    """Return history newest first from session state (online) or SQLite (local)."""
    if is_cloud_environment():
        return list(reversed(_get_session_list()))
    return get_history(db_path=db_path)


def fetch_counts(db_path: Path = DEFAULT_DB_PATH) -> dict[str, int]:
    """Return counts from session state (online) or SQLite (local)."""
    if is_cloud_environment():
        counts = {
            "total": 0,
            "Likely Real": 0,
            "Likely Fake": 0,
            "Uncertain": 0,
        }
        for item in _get_session_list():
            label = item["prediction"]
            counts["total"] += 1
            if label in counts:
                counts[label] += 1
        return counts

    return get_counts(db_path=db_path)
