"""Integration tests — the ingest pipeline and classifier working together.

Category: Integration
"""

import os

import app
from conftest import assistant_record, user_record, write_session


class TestFullIngest:
    def test_ingest_populates_rows_with_type_and_cost(self, temp_db, sessions_dir):
        write_session(sessions_dir, "hb-1", [
            user_record("read heartbeat.md and check the email inbox for unread"),
            assistant_record("m1", "claude-sonnet-4-6", input=1_000_000, output=1_000_000),
        ])
        write_session(sessions_dir, "cron-1", [
            user_record("[cron:github-stale] triage stale PRs"),
            assistant_record("m2", "claude-haiku-4-5", input=200, output=100),
        ])

        app.ingest_logs()

        conn = app.get_db()
        rows = {r["session_id"]: r for r in conn.execute(
            "SELECT session_id, session_type, model, cost_usd FROM token_runs"
        ).fetchall()}

        assert rows["hb-1"]["session_type"] == "heartbeat/email"
        assert rows["hb-1"]["cost_usd"] == __import__("pytest").approx(30.0)
        assert rows["cron-1"]["session_type"] == "cron/github"

    def test_incremental_ingest_only_reads_new_lines(self, temp_db, sessions_dir):
        path = write_session(sessions_dir, "s", [
            user_record("hello"),
            assistant_record("m1", "claude-sonnet-4-6", input=10, output=5),
        ])
        app.ingest_logs()
        conn = app.get_db()
        assert conn.execute("SELECT COUNT(*) FROM token_runs").fetchone()[0] == 1

        # Append a second call and re-ingest — only the new line is parsed.
        import json
        with open(path, "a") as fh:
            fh.write(json.dumps(assistant_record("m2", "claude-opus-4-6", input=20, output=10)) + "\n")
        app.ingest_logs()
        assert conn.execute("SELECT COUNT(*) FROM token_runs").fetchone()[0] == 2

    def test_reingest_is_idempotent(self, temp_db, sessions_dir):
        write_session(sessions_dir, "s", [
            user_record("hello"),
            assistant_record("m1", "claude-sonnet-4-6", input=10, output=5),
        ])
        app.ingest_logs()
        app.ingest_logs()  # run again — INSERT OR IGNORE + last_pos prevent dupes
        conn = app.get_db()
        assert conn.execute("SELECT COUNT(*) FROM token_runs").fetchone()[0] == 1


class TestIngestStateTracking:
    def test_ingest_state_records_position(self, temp_db, sessions_dir):
        write_session(sessions_dir, "s", [
            user_record("hi"),
            assistant_record("m1", "claude-sonnet-4-6", input=1, output=1),
        ])
        app.ingest_logs()
        conn = app.get_db()
        row = conn.execute("SELECT log_file, last_pos FROM ingest_state").fetchone()
        assert row["last_pos"] > 0
        assert row["log_file"].endswith("s.jsonl")
        assert os.path.exists(row["log_file"])
