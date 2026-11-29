"""SQLite schema and small helpers. One connection per call; WAL lets reads run during writes."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime

import numpy as np

from .config import DATA_DIR, DB_PATH, DEFAULT_SETTINGS, MODEL_DEPENDENT_SETTINGS, MODEL_PACK

SCHEMA = """
CREATE TABLE IF NOT EXISTS sections(
  id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL COLLATE NOCASE,
  description TEXT DEFAULT '', created_at TEXT);

CREATE TABLE IF NOT EXISTS students(
  id INTEGER PRIMARY KEY, roll TEXT UNIQUE NOT NULL COLLATE NOCASE, name TEXT NOT NULL,
  section_id INTEGER REFERENCES sections(id) ON DELETE SET NULL,
  status TEXT, n_views INTEGER DEFAULT 0, issues TEXT DEFAULT '', mean_emb BLOB,
  photo TEXT, created_at TEXT, updated_at TEXT);

CREATE TABLE IF NOT EXISTS student_views(
  id INTEGER PRIMARY KEY, student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
  view TEXT, embedding BLOB, crop_path TEXT, aligned_path TEXT,
  det_score REAL, blur REAL, face_px INTEGER, yaw REAL, model TEXT);

-- A student can belong to several sections (core class + subject/elective groups).
CREATE TABLE IF NOT EXISTS student_sections(
  student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
  section_id INTEGER NOT NULL REFERENCES sections(id) ON DELETE CASCADE,
  PRIMARY KEY(student_id, section_id));
CREATE INDEX IF NOT EXISTS ix_ss_section ON student_sections(section_id);

CREATE TABLE IF NOT EXISTS employees(
  id INTEGER PRIMARY KEY, emp_id TEXT UNIQUE NOT NULL COLLATE NOCASE,
  name TEXT DEFAULT '', department TEXT DEFAULT '', created_at TEXT);

CREATE TABLE IF NOT EXISTS timetable(
  id INTEGER PRIMARY KEY, emp_id TEXT NOT NULL COLLATE NOCASE,
  section_id INTEGER NOT NULL REFERENCES sections(id) ON DELETE CASCADE,
  subject TEXT DEFAULT '', room TEXT DEFAULT '',
  class_date TEXT NOT NULL, start_time TEXT NOT NULL, end_time TEXT NOT NULL, created_at TEXT);
CREATE INDEX IF NOT EXISTS ix_tt_date ON timetable(class_date);
CREATE INDEX IF NOT EXISTS ix_tt_emp ON timetable(emp_id, class_date);

CREATE TABLE IF NOT EXISTS sessions(
  id INTEGER PRIMARY KEY, timetable_id INTEGER UNIQUE NOT NULL REFERENCES timetable(id) ON DELETE CASCADE,
  opened_at TEXT, opened_by TEXT);

CREATE TABLE IF NOT EXISTS attendance(
  session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
  status TEXT NOT NULL,            -- Present | Absent
  source TEXT NOT NULL,            -- auto | manual | admin
  score REAL, evidence TEXT, updated_at TEXT, updated_by TEXT,
  PRIMARY KEY(session_id, student_id));

CREATE TABLE IF NOT EXISTS uploads(
  id INTEGER PRIMARY KEY, session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  batch INTEGER, filename TEXT, path TEXT, annotated TEXT,
  n_faces INTEGER, n_ok INTEGER, n_matched INTEGER, created_at TEXT, created_by TEXT);

CREATE TABLE IF NOT EXISTS detections(
  id INTEGER PRIMARY KEY, upload_id INTEGER NOT NULL REFERENCES uploads(id) ON DELETE CASCADE,
  crop TEXT, student_id INTEGER, score REAL, top1_student_id INTEGER, top1_score REAL,
  decision TEXT,                   -- MATCH | REVIEW | UNKNOWN | REJECTED
  reasons TEXT DEFAULT '');

CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY, ts TEXT, actor TEXT, action TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
"""


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


@contextmanager
def db():
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def init_db() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with db() as con:
        con.execute("PRAGMA journal_mode = WAL")
        con.executescript(SCHEMA)
        _migrate(con)


def _migrate(con) -> None:
    """Upgrades in place, safe to run on every start.
    1. student_views.model records which face model made each embedding. Rows from an older
       model (e.g. buffalo_l, 512-d) are kept but ignored for matching until re-embedded
       (python -m webapp.reembed) - mixing models would silently compare unrelated vectors.
    2. Thresholds saved for an older model are reset once to the new model's defaults.
    3. students.section_id (one section per student) is copied once into student_sections
       (many sections per student). The old column is no longer read or written."""
    cols = {r[1] for r in con.execute("PRAGMA table_info(student_views)")}
    if "model" not in cols:
        con.execute("ALTER TABLE student_views ADD COLUMN model TEXT")
    if con.execute("SELECT value FROM settings WHERE key='_multi_section'").fetchone() is None:
        con.execute("INSERT OR IGNORE INTO student_sections(student_id, section_id) "
                    "SELECT id, section_id FROM students WHERE section_id IS NOT NULL")
        con.execute("INSERT INTO settings(key,value) VALUES('_multi_section','true')")
    row = con.execute("SELECT value FROM settings WHERE key='_face_model'").fetchone()
    if row is None or json.loads(row[0]) != MODEL_PACK:
        q = ",".join("?" * len(MODEL_DEPENDENT_SETTINGS))
        con.execute(f"DELETE FROM settings WHERE key IN ({q})", MODEL_DEPENDENT_SETTINGS)
        con.execute("INSERT INTO settings(key,value) VALUES('_face_model',?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (json.dumps(MODEL_PACK),))


def stale_view_count(con=None) -> int:
    """Enrolled views whose embeddings came from a different face model."""
    q = "SELECT COUNT(*) FROM student_views WHERE model IS NOT ? OR model IS NULL"
    if con is not None:
        return con.execute(q, (MODEL_PACK,)).fetchone()[0]
    with db() as c:
        return c.execute(q, (MODEL_PACK,)).fetchone()[0]


def rows(cur) -> list[dict]:
    return [dict(r) for r in cur.fetchall()]


def emb_to_blob(e: np.ndarray) -> bytes:
    return np.asarray(e, np.float32).tobytes()


def blob_to_emb(b: bytes) -> np.ndarray:
    return np.frombuffer(b, np.float32).copy()


def in_section(student_col: str = "st.id") -> str:
    """SQL condition: student is a member of the section given as the next ? parameter."""
    return f"{student_col} IN (SELECT student_id FROM student_sections WHERE section_id=?)"


def set_sections(con, student_id: int, section_ids, mode: str = "set") -> None:
    """mode: set = replace all memberships, add = keep existing, remove = drop these."""
    ids = {int(x) for x in section_ids or [] if x not in (None, "")}
    if mode == "set":
        con.execute("DELETE FROM student_sections WHERE student_id=?", (student_id,))
    if mode == "remove":
        con.executemany("DELETE FROM student_sections WHERE student_id=? AND section_id=?",
                        [(student_id, x) for x in ids])
    else:
        con.executemany("INSERT OR IGNORE INTO student_sections(student_id, section_id) VALUES(?,?)",
                        [(student_id, x) for x in ids])


def blob_to_templates(b: bytes, dim: int) -> np.ndarray:
    """A view's embedding blob holds its main template followed by its low-res templates."""
    return np.frombuffer(b, np.float32).reshape(-1, dim).copy()


def get_settings() -> dict:
    s = dict(DEFAULT_SETTINGS)
    with db() as con:
        for r in con.execute("SELECT key, value FROM settings"):
            if r["key"] in s:
                s[r["key"]] = type(DEFAULT_SETTINGS[r["key"]])(json.loads(r["value"]))
    return s


def save_settings(new: dict) -> dict:
    with db() as con:
        for k, v in new.items():
            if k in DEFAULT_SETTINGS:
                v = type(DEFAULT_SETTINGS[k])(v)
                con.execute("INSERT INTO settings(key,value) VALUES(?,?) "
                            "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (k, json.dumps(v)))
    return get_settings()


def audit(actor: str, action: str, detail: str = "", con=None) -> None:
    q = "INSERT INTO audit(ts, actor, action, detail) VALUES(?,?,?,?)"
    if con is not None:
        con.execute(q, (now_iso(), actor, action, detail))
    else:
        with db() as c:
            c.execute(q, (now_iso(), actor, action, detail))
