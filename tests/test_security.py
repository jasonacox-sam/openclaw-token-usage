"""Security tests — input validation, injection, cred handling, data boundaries.

Category: Security
"""

import json

import app
from conftest import assistant_record, user_record, write_session


class TestSqlInjection:
    def test_range_clause_is_always_parameterised(self):
        # User-supplied bounds must ride in the params list, never be interpolated
        # into the SQL string. A malicious value stays inert.
        where, params = app.range_clause("1 OR 1=1", "2; DROP TABLE token_runs")
        assert "?" in where
        assert "OR 1=1" not in where
        assert "DROP TABLE" not in where
        assert params == ["1 OR 1=1", "2; DROP TABLE token_runs"]

    def test_api_ignores_non_integer_range_params(self, client, temp_db):
        # Flask coerces from_ts/to_ts with type=int; junk becomes None and is ignored.
        resp = client.get("/api/summary?from_ts=1%20OR%201=1&to_ts=%27%3B--")
        assert resp.status_code == 200

    def test_injection_in_model_name_is_stored_literally(self, temp_db):
        conn = app.get_db()
        evil = "claude'); DROP TABLE token_runs;--"
        rec = assistant_record("m1", evil, input=10, output=5)
        app.parse_session_line(conn, json.dumps(rec), "s1")
        conn.commit()
        # Table still exists and the value is stored verbatim (bound param, not SQL).
        row = conn.execute("SELECT model FROM token_runs").fetchone()
        assert row["model"] == evil


class TestDataBoundaries:
    def test_classify_only_reads_configured_sessions_dir(self, sessions_dir):
        # A session id that resolves to no file must return 'unknown', not read
        # arbitrary files or raise.
        assert app.classify_session("../../../etc/passwd") == "unknown"

    def test_first_message_is_length_bounded(self, sessions_dir):
        # classify inspects only the first 500 chars — a huge message must not
        # change a simple classification or blow up.
        write_session(sessions_dir, "s-big", [user_record("read heartbeat.md " + "x" * 1_000_000)])
        assert app.classify_session("s-big").startswith("heartbeat/")

    def test_responses_do_not_leak_filesystem_paths(self, client, temp_db, sessions_dir):
        # The dashboard must never echo its on-disk DB or sessions paths back to
        # clients (information disclosure).
        for path in ("/", "/api/summary", "/api/by_model"):
            body = client.get(path).get_data(as_text=True)
            assert app.DB_PATH not in body
            assert app.SESSIONS_DIR not in body


class TestCredentialHandling:
    def test_no_hardcoded_secrets_in_source(self):
        # The dashboard is credential-free (local files + sqlite only). Guard
        # against a secret creeping into the module.
        src = open(app.__file__).read().lower()
        for needle in ("api_key", "secret_key", "password", "authorization: bearer"):
            assert needle not in src
