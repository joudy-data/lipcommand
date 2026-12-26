"""SQLite storage: commands, samples (lip points only) and model versions.

Plain sqlite3 from the standard library. Every function takes an open
connection; the caller decides when to commit, so one request is one
transaction.
"""

import io
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from lipcmd.errors import DuplicateName

SCHEMA = """
CREATE TABLE IF NOT EXISTS commands (
    id         INTEGER PRIMARY KEY,
    name       TEXT    NOT NULL UNIQUE,
    enabled    INTEGER NOT NULL DEFAULT 1,
    created_at TEXT    NOT NULL
);
CREATE TABLE IF NOT EXISTS samples (
    id         INTEGER PRIMARY KEY,
    command_id INTEGER NOT NULL REFERENCES commands(id) ON DELETE CASCADE,
    points     BLOB    NOT NULL,  -- lip points as .npy bytes, never video
    frames     INTEGER NOT NULL,
    face_ratio REAL    NOT NULL,
    created_at TEXT    NOT NULL
);
CREATE TABLE IF NOT EXISTS models (
    version    INTEGER PRIMARY KEY,
    path       TEXT    NOT NULL,
    accuracy   REAL    NOT NULL,
    labels     TEXT    NOT NULL,  -- JSON list
    samples    INTEGER NOT NULL,
    created_at TEXT    NOT NULL
);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: Path) -> sqlite3.Connection:
    # check_same_thread=False: FastAPI may open the connection in one worker
    # thread and use it in another. Each request has its own connection.
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row  # rows behave like read-only dicts
    conn.execute("PRAGMA foreign_keys = ON")  # off by default in SQLite
    return conn


def init_db(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = connect(path)
    try:
        conn.executescript(SCHEMA)
    finally:
        conn.close()


def to_blob(points: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, points.astype(np.float32), allow_pickle=False)
    return buffer.getvalue()


def from_blob(blob: bytes) -> np.ndarray:
    return np.load(io.BytesIO(blob), allow_pickle=False)


# ---- commands ----------------------------------------------------------------

COMMAND_SELECT = """
SELECT c.id, c.name, c.enabled, c.created_at, COUNT(s.id) AS samples
FROM commands c LEFT JOIN samples s ON s.command_id = c.id
"""


def create_command(conn: sqlite3.Connection, name: str) -> sqlite3.Row:
    try:
        cursor = conn.execute(
            "INSERT INTO commands (name, created_at) VALUES (?, ?)", (name, now())
        )
    except sqlite3.IntegrityError:
        raise DuplicateName(f"A command named '{name}' already exists.") from None
    return get_command(conn, cursor.lastrowid)


def get_command(conn: sqlite3.Connection, command_id: int) -> sqlite3.Row | None:
    return conn.execute(
        COMMAND_SELECT + " WHERE c.id = ? GROUP BY c.id", (command_id,)
    ).fetchone()


def list_commands(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(COMMAND_SELECT + " GROUP BY c.id ORDER BY c.id").fetchall()


def update_command(
    conn: sqlite3.Connection, command_id: int, changes: dict
) -> sqlite3.Row | None:
    """Change only the given columns (name, enabled)."""
    allowed = {k: v for k, v in changes.items() if k in ("name", "enabled")}
    if allowed:
        columns = ", ".join(f"{column} = ?" for column in allowed)  # names: our list
        try:
            conn.execute(
                f"UPDATE commands SET {columns} WHERE id = ?",
                (*allowed.values(), command_id),                  # values: parameters
            )
        except sqlite3.IntegrityError:
            raise DuplicateName(
                f"A command named '{allowed.get('name')}' already exists."
            ) from None
    return get_command(conn, command_id)


def delete_command(conn: sqlite3.Connection, command_id: int) -> bool:
    """Delete a command and, through ON DELETE CASCADE, its samples."""
    return (
        conn.execute("DELETE FROM commands WHERE id = ?", (command_id,)).rowcount > 0
    )


# ---- samples -----------------------------------------------------------------


def add_sample(
    conn: sqlite3.Connection, command_id: int, points: np.ndarray, face_ratio: float
) -> int:
    cursor = conn.execute(
        "INSERT INTO samples (command_id, points, frames, face_ratio, created_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (command_id, to_blob(points), len(points), round(face_ratio, 3), now()),
    )
    return cursor.lastrowid


def get_sample(conn: sqlite3.Connection, sample_id: int) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT id, command_id, frames, face_ratio FROM samples WHERE id = ?",
        (sample_id,),
    ).fetchone()


def delete_sample(conn: sqlite3.Connection, sample_id: int) -> bool:
    return (
        conn.execute("DELETE FROM samples WHERE id = ?", (sample_id,)).rowcount > 0
    )


def tracks_by_command(conn: sqlite3.Connection) -> dict[str, list[np.ndarray]]:
    """Lip tracks of every enabled command, oldest recording first."""
    rows = conn.execute(
        "SELECT c.name, s.points FROM samples s "
        "JOIN commands c ON c.id = s.command_id "
        "WHERE c.enabled = 1 ORDER BY s.id"
    ).fetchall()
    tracks: dict[str, list[np.ndarray]] = {}
    for row in rows:
        tracks.setdefault(row["name"], []).append(from_blob(row["points"]))
    return tracks


# ---- models ------------------------------------------------------------------


def next_version(conn: sqlite3.Connection) -> int:
    return conn.execute(
        "SELECT COALESCE(MAX(version), 0) + 1 FROM models"
    ).fetchone()[0]


def add_model(
    conn: sqlite3.Connection, version: int, path: Path, labels: list[str], info: dict
) -> None:
    conn.execute(
        "INSERT INTO models (version, path, accuracy, labels, samples, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (
            version,
            str(path),
            info["accuracy"],
            json.dumps(labels, ensure_ascii=False),
            info["samples"],
            now(),
        ),
    )


def latest_model(conn: sqlite3.Connection) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM models ORDER BY version DESC LIMIT 1"
    ).fetchone()
