"""SQLite voiceprint store.

One fresh connection is opened+closed per call so it is thread-safe under
Gradio's worker pool (a shared module-level connection would raise a cross-thread
ProgrammingError).

  speakers(id, name UNIQUE)
      └──< samples(id, speaker_id, embedding BLOB float32, model_version, created_at)

Matching: a probe scores against a speaker as the MAX cosine over that speaker's
samples (robust to one noisy enrollment). Embeddings are L2-normalized, so cosine
is a plain dot product.
"""

import sqlite3
from contextlib import closing

import numpy as np

DB_PATH = "data/voicematch.db"
EMB_DIM = 192


def _connect(db_path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")  # make ON DELETE CASCADE work
    return conn


def init_db(db_path: str = DB_PATH) -> None:
    with closing(_connect(db_path)) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS speakers (
                id   INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL
            );
            CREATE TABLE IF NOT EXISTS samples (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                speaker_id    INTEGER NOT NULL REFERENCES speakers(id) ON DELETE CASCADE,
                embedding     BLOB NOT NULL,
                model_version TEXT NOT NULL,
                created_at    TEXT DEFAULT (datetime('now'))
            );
            """
        )
        conn.commit()


def enroll(name: str, embedding: np.ndarray, model_version: str,
           db_path: str = DB_PATH) -> int:
    """Append a sample. A duplicate name adds another sample to that speaker.

    Returns the speaker's count of model-compatible samples.
    """
    name = (name or "").strip()
    if not name:
        raise ValueError("Name required")
    blob = np.asarray(embedding, dtype=np.float32).tobytes()
    with closing(_connect(db_path)) as conn:
        conn.execute("INSERT OR IGNORE INTO speakers(name) VALUES (?)", (name,))
        speaker_id = conn.execute(
            "SELECT id FROM speakers WHERE name = ?", (name,)
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO samples(speaker_id, embedding, model_version) VALUES (?,?,?)",
            (speaker_id, blob, model_version),
        )
        conn.commit()
        n = conn.execute(
            "SELECT COUNT(*) FROM samples WHERE speaker_id=? AND model_version=?",
            (speaker_id, model_version),
        ).fetchone()[0]
    return int(n)


def identify(probe: np.ndarray, model_version: str, top_k: int = 5,
             db_path: str = DB_PATH) -> list[dict]:
    """Rank speakers by max cosine of probe vs their model-compatible samples.

    Speakers with zero compatible samples are skipped (never max([])).
    """
    probe = np.asarray(probe, dtype=np.float32)
    results: list[dict] = []
    with closing(_connect(db_path)) as conn:
        for sid, name in conn.execute("SELECT id, name FROM speakers").fetchall():
            rows = conn.execute(
                "SELECT embedding FROM samples WHERE speaker_id=? AND model_version=?",
                (sid, model_version),
            ).fetchall()
            if not rows:
                continue
            embs = np.stack([np.frombuffer(r[0], dtype=np.float32) for r in rows])
            sims = embs @ probe
            results.append({"name": name, "score": float(np.max(sims))})
    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:top_k] if top_k else results


def verify(name: str, probe: np.ndarray, model_version: str,
           db_path: str = DB_PATH) -> float | None:
    """Max cosine of probe vs one named speaker's samples. None if no samples."""
    probe = np.asarray(probe, dtype=np.float32)
    with closing(_connect(db_path)) as conn:
        row = conn.execute(
            "SELECT id FROM speakers WHERE name=?", ((name or "").strip(),)
        ).fetchone()
        if row is None:
            return None
        rows = conn.execute(
            "SELECT embedding FROM samples WHERE speaker_id=? AND model_version=?",
            (row[0], model_version),
        ).fetchall()
    if not rows:
        return None
    embs = np.stack([np.frombuffer(r[0], dtype=np.float32) for r in rows])
    return float(np.max(embs @ probe))


def list_speakers(db_path: str = DB_PATH) -> list[dict]:
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(
            """SELECT s.name, COUNT(sa.id)
               FROM speakers s LEFT JOIN samples sa ON sa.speaker_id = s.id
               GROUP BY s.id ORDER BY s.name COLLATE NOCASE"""
        ).fetchall()
    return [{"name": n, "samples": int(c)} for n, c in rows]


def delete_speaker(name: str, db_path: str = DB_PATH) -> None:
    with closing(_connect(db_path)) as conn:
        conn.execute("DELETE FROM speakers WHERE name = ?", ((name or "").strip(),))
        conn.commit()


def clear_all(db_path: str = DB_PATH) -> None:
    with closing(_connect(db_path)) as conn:
        conn.execute("DELETE FROM samples")
        conn.execute("DELETE FROM speakers")
        conn.commit()
