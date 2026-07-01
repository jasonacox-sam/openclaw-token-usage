"""Retry / resilience tests for external interactions.

Category: Retry

NOTE: This dashboard performs NO external network calls — it only reads local
session JSONL files and a local SQLite database, so there is no remote call to
retry with backoff. The relevant resilience contract here is that ingest_logs()
tolerates an unreadable / corrupt file (it try/excepts per file) and keeps
processing the remaining sessions rather than aborting the whole run. These
tests exercise that graceful-degradation path.
"""

import app
from conftest import assistant_record, user_record, write_session


class TestIngestResilience:
    def test_one_bad_file_does_not_abort_ingest(self, temp_db, sessions_dir, monkeypatch):
        # Good session that must still be ingested.
        write_session(sessions_dir, "good", [
            user_record("hello"),
            assistant_record("m1", "claude-sonnet-4-6", input=100, output=50),
        ])
        # Poison session whose open() raises the first time it is read.
        write_session(sessions_dir, "bad", [user_record("boom")])

        real_open = open

        def flaky_open(path, *a, **k):
            if path.endswith("bad.jsonl"):
                raise OSError("simulated transient read failure")
            return real_open(path, *a, **k)

        monkeypatch.setattr("builtins.open", flaky_open)
        app.ingest_logs()  # must not raise despite the bad file

        conn = app.get_db()
        rows = conn.execute("SELECT session_id FROM token_runs").fetchall()
        sids = {r["session_id"] for r in rows}
        assert "good" in sids  # the healthy file was still ingested

    def test_ingest_loop_swallows_errors(self, monkeypatch):
        # ingest_loop() must not die on a raising ingest — it logs and continues.
        # We run exactly one iteration by making time.sleep break the loop.
        calls = {"n": 0}

        def boom():
            calls["n"] += 1
            raise RuntimeError("transient")

        class _Stop(Exception):
            pass

        def one_shot(_):
            raise _Stop

        monkeypatch.setattr(app, "ingest_logs", boom)
        monkeypatch.setattr(app.time, "sleep", one_shot)
        try:
            app.ingest_loop()
        except _Stop:
            pass
        assert calls["n"] == 1  # error was caught, loop reached the sleep
