"""Shared pytest fixtures for the OpenClaw Token Usage dashboard tests.

app.py lives at the repo root and reads all of its configuration from
environment variables into module-level globals at import time (DB_PATH,
SESSIONS_DIR, ...). These fixtures import that module once, then redirect the
globals at runtime so each test runs against an isolated temporary SQLite
database and sessions directory — never a developer's real ~/.openclaw data.
"""

import json
import os
import sys

import pytest

# Make the repo-root `app` module importable regardless of the pytest rootdir.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app  # noqa: E402


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    """Point app at an isolated SQLite file and initialise the schema."""
    db_file = tmp_path / "tokens.db"
    monkeypatch.setattr(app, "DB_PATH", str(db_file))
    app.init_db()
    return str(db_file)


@pytest.fixture
def client(temp_db):
    """Flask test client bound to the isolated database."""
    app.app.config.update(TESTING=True)
    with app.app.test_client() as c:
        yield c


@pytest.fixture
def sessions_dir(tmp_path, monkeypatch):
    """A temp sessions directory wired into app.SESSIONS_DIR (classify cache cleared)."""
    d = tmp_path / "sessions"
    d.mkdir()
    monkeypatch.setattr(app, "SESSIONS_DIR", str(d))
    app._session_type_cache.clear()
    return str(d)


# ── record builders ──────────────────────────────────────────────────────────

def user_record(text):
    """First-user-message record consumed by classify_session()."""
    return {"type": "message", "message": {"role": "user", "content": text}}


def assistant_record(msg_id, model, ts="2026-06-30T12:00:00Z", **usage):
    """Assistant message record carrying a usage struct (== one LLM call)."""
    u = {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}
    u.update(usage)
    return {
        "type": "message",
        "id": msg_id,
        "timestamp": ts,
        "message": {"role": "assistant", "model": model, "usage": u},
    }


def write_session(sessions_dir, session_id, records):
    """Write dict records as a JSONL session file; return the file path."""
    path = os.path.join(sessions_dir, f"{session_id}.jsonl")
    with open(path, "w") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    return path
