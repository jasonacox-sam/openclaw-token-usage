"""Frame tests — smoke import / launch sanity.

Category: Frame
"""

import flask

import app


def test_module_imports_cleanly():
    assert app is not None


def test_app_is_flask():
    assert isinstance(app.app, flask.Flask)


def test_core_callables_present():
    for name in ("cost_usd", "classify_session", "parse_session_line",
                 "ingest_logs", "init_db", "session_files"):
        assert callable(getattr(app, name))


def test_key_routes_registered():
    rules = {r.rule for r in app.app.url_map.iter_rules()}
    for path in ("/", "/api/summary", "/api/by_model", "/api/reclassify"):
        assert path in rules


def test_init_db_creates_schema(temp_db):
    conn = app.get_db()
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()}
    assert {"token_runs", "ingest_state"} <= tables


def test_importing_does_not_start_server():
    # Importing app must never start the server; app.run() lives behind the
    # __main__ guard. The mere fact that this test module imported successfully
    # (no blocking app.run) is the smoke check; assert the guard is present.
    src = open(app.__file__).read()
    assert 'if __name__ == "__main__":' in src
    assert "app.run(" in src
