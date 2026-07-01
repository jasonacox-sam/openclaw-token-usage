"""Functional tests — end-to-end HTTP behaviour (golden path + error path).

Category: Functional
"""

import app
from conftest import assistant_record, user_record, write_session


def _ingest_sample(sessions_dir):
    write_session(sessions_dir, "hb", [
        user_record("read heartbeat.md check inbox"),
        assistant_record("m1", "claude-sonnet-4-6", input=1_000_000, output=1_000_000),
    ])
    write_session(sessions_dir, "chat", [
        user_record("hey nova what's up"),
        assistant_record("m2", "claude-haiku-4-5", input=1000, output=500),
    ])
    app.ingest_logs()


class TestGoldenPath:
    def test_index_renders(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert b"<html" in resp.get_data().lower()

    def test_summary_totals(self, client, sessions_dir):
        _ingest_sample(sessions_dir)
        data = client.get("/api/summary").get_json()
        assert data["allTime"]["runs"] == 2
        # 30.00 (sonnet 1M+1M) + haiku(0.0008 + 0.002) ≈ 30.0028
        assert data["allTime"]["cost"] > 30.0
        assert data["scoped"]["runs"] == 2

    def test_by_model_breakdown(self, client, sessions_dir):
        _ingest_sample(sessions_dir)
        rows = client.get("/api/by_model").get_json()
        models = {r["model"] for r in rows}
        assert "claude-sonnet-4-6" in models
        assert "claude-haiku-4-5" in models

    def test_reclassify_backfills(self, client, sessions_dir):
        _ingest_sample(sessions_dir)
        out = client.post("/api/reclassify").get_json()
        assert out["ok"] is True


class TestErrorPath:
    def test_unknown_route_is_404(self, client):
        assert client.get("/api/does-not-exist").status_code == 404

    def test_summary_on_empty_db_is_zeroed(self, client):
        data = client.get("/api/summary").get_json()
        assert data["allTime"]["runs"] == 0
        assert data["allTime"]["cost"] == 0

    def test_bad_range_params_do_not_500(self, client, sessions_dir):
        _ingest_sample(sessions_dir)
        resp = client.get("/api/summary?from_ts=notanumber&to_ts=alsobad")
        assert resp.status_code == 200
