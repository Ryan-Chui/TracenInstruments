"""
SQLite storage for the dashboard: who is enrolled, and every scan taken.

    users  one row per verified person: name, role, and their face template
           (faceid's averaged 128-D embedding; NULL until enrolled)
    scans  every capture: enrollment scans and access attempts, with the
           decision, the scores, and the file its point cloud is saved in

    import database
    database.init()
    user_id = database.add_user("Vaughn", "Engineer")
    database.save_enrollment(user_id, template, model, n_used, clouds)
    database.add_scan("access", cloud, user_id=user_id, decision="accept", score=0.93, live=0.99)

Point clouds are .npy files in data/scans/ (not in the database), so real rig
captures can be reused later for fine-tuning. A template only works with the
model that made it, so each one records that model's id (see recognition.py).

Everything in data/ is biometric data. It is git-ignored; keep it that way.
"""
from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

DATA_DIR = Path(os.environ.get("TRACEN_DATA", Path(__file__).resolve().with_name("data")))
DB_PATH = DATA_DIR / "tracen.db"
SCAN_DIR = DATA_DIR / "scans"

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id         INTEGER PRIMARY KEY AUTOINCREMENT, -- ids are never reused
    name       TEXT NOT NULL,
    role       TEXT NOT NULL DEFAULT '',
    template   BLOB,                       -- float32 face embedding, NULL = not enrolled
    model      TEXT,                       -- id of the model that made the template
    n_scans    INTEGER NOT NULL DEFAULT 0, -- scans averaged into the template
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS scans (
    id         INTEGER PRIMARY KEY AUTOINCREMENT, -- so file names are never reused
    purpose    TEXT NOT NULL,              -- 'enroll' or 'access'
    user_id    INTEGER REFERENCES users(id) ON DELETE CASCADE,  -- enrolled / accepted person
    closest_id INTEGER REFERENCES users(id) ON DELETE SET NULL, -- best match, even when rejected
    decision   TEXT,                       -- faceid decision (access attempts only)
    score      REAL,
    live       REAL,
    n_points   INTEGER NOT NULL,
    path       TEXT,                       -- .npy file name in SCAN_DIR
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS scans_user ON scans(user_id);
"""


def init():
    """Create data/, data/scans/ and the tables if they don't exist yet."""
    SCAN_DIR.mkdir(parents=True, exist_ok=True)
    with _db() as db:
        db.executescript(SCHEMA)


@contextmanager
def _db():
    """A connection for one transaction: commits on success, rolls back on an error."""
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    try:
        with db:
            yield db
    finally:
        db.close()


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _user(row):
    """Database row -> dict for the API (the template itself stays on the server)."""
    return {
        "id": row["id"],
        "name": row["name"],
        "role": row["role"],
        "enrolled": row["template"] is not None,
        "n_scans": row["n_scans"],
        "created_at": row["created_at"],
    }


def _remove_files(names):
    for name in names:
        if name:
            (SCAN_DIR / name).unlink(missing_ok=True)


# users

def list_users():
    with _db() as db:
        return [_user(r) for r in db.execute("SELECT * FROM users ORDER BY name COLLATE NOCASE")]


def get_user(user_id):
    with _db() as db:
        row = db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return _user(row) if row else None


def add_user(name, role=""):
    with _db() as db:
        cur = db.execute(
            "INSERT INTO users (name, role, created_at) VALUES (?, ?, ?)",
            (name, role, _now()),
        )
        return cur.lastrowid


def delete_user(user_id):
    """Remove a person, their template, and every scan saved under their id. False if unknown."""
    with _db() as db:
        files = [r["path"] for r in db.execute("SELECT path FROM scans WHERE user_id = ?", (user_id,))]
        deleted = db.execute("DELETE FROM users WHERE id = ?", (user_id,)).rowcount > 0
    if deleted:
        _remove_files(files) # only after the delete committed
    return deleted


# templates

def templates(model):
    """[(user_id, template (D,) float32, n_scans)] for everyone enrolled with `model`."""
    with _db() as db:
        rows = db.execute(
            "SELECT id, template, n_scans FROM users WHERE template IS NOT NULL AND model = ? ORDER BY id",
            (model,),
        ).fetchall()
    return [(r["id"], np.frombuffer(r["template"], np.float32).copy(), r["n_scans"]) for r in rows]


def stale_users(model):
    """People whose template came from a different model (it can't be compared with this one's)."""
    with _db() as db:
        rows = db.execute(
            "SELECT * FROM users WHERE template IS NOT NULL AND model IS NOT ?", (model,)
        ).fetchall()
    return [_user(r) for r in rows]


def set_template(user_id, template, model, n_scans):
    """Store a template; template=None marks the person as not enrolled."""
    blob = None if template is None else np.asarray(template, np.float32).tobytes()
    with _db() as db:
        db.execute(
            "UPDATE users SET template = ?, model = ?, n_scans = ? WHERE id = ?",
            (blob, model, n_scans if template is not None else 0, user_id),
        )


def save_enrollment(user_id, template, model, n_scans, clouds):
    """Template + the scans it came from, replacing any earlier enrollment, in one transaction."""
    with _db() as db:
        old = [r["path"] for r in db.execute(
            "SELECT path FROM scans WHERE user_id = ? AND purpose = 'enroll'", (user_id,)
        )]
        db.execute("DELETE FROM scans WHERE user_id = ? AND purpose = 'enroll'", (user_id,))
        for cloud in clouds:
            _insert_scan(db, "enroll", cloud, user_id=user_id)
        db.execute(
            "UPDATE users SET template = ?, model = ?, n_scans = ? WHERE id = ?",
            (np.asarray(template, np.float32).tobytes(), model, n_scans, user_id),
        )
    _remove_files(old)


def enrollment_clouds(user_id):
    """The saved enrollment scans of a person (to rebuild their template for a new model)."""
    with _db() as db:
        rows = db.execute(
            "SELECT path FROM scans WHERE user_id = ? AND purpose = 'enroll' ORDER BY id", (user_id,)
        ).fetchall()
    return [np.load(SCAN_DIR / r["path"]) for r in rows if r["path"] and (SCAN_DIR / r["path"]).exists()]


# scans

def _insert_scan(db, purpose, cloud, user_id=None, closest_id=None, decision=None, score=None, live=None):
    cur = db.execute(
        "INSERT INTO scans (purpose, user_id, closest_id, decision, score, live, n_points, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (purpose, user_id, closest_id, decision, score, live, len(cloud), _now()),
    )
    name = f"scan_{cur.lastrowid:06d}.npy"
    np.save(SCAN_DIR / name, np.asarray(cloud, np.float32))
    db.execute("UPDATE scans SET path = ? WHERE id = ?", (name, cur.lastrowid))
    return cur.lastrowid


def add_scan(purpose, cloud, **fields):
    """Save one capture (purpose 'enroll' or 'access') and its point cloud. Returns the scan id."""
    with _db() as db:
        return _insert_scan(db, purpose, cloud, **fields)


def recent_scans(limit=50):
    """Newest first, with the matched person's name (no point clouds)."""
    with _db() as db:
        rows = db.execute(
            "SELECT s.id, s.purpose, s.decision, s.score, s.live, s.n_points, s.created_at, "
            "s.user_id, u.name AS user_name "
            "FROM scans s LEFT JOIN users u ON u.id = s.user_id ORDER BY s.id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_scan(scan_id):
    """(scan row as a dict, its point cloud or None) or None if there is no such scan."""
    with _db() as db:
        row = db.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
    if row is None:
        return None
    path = SCAN_DIR / row["path"] if row["path"] else None
    cloud = np.load(path) if path and path.exists() else None
    return dict(row), cloud
