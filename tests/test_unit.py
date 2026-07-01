"""Unit tests — edge cases and error handling for the deterministic helpers.

Category: Unit
"""

import pytest

import app
from conftest import assistant_record, user_record, write_session


class TestCostMath:
    def test_known_model(self):
        # claude-sonnet-4-6 = $5/M input, $25/M output
        assert app.cost_usd("claude-sonnet-4-6", 1_000_000, 1_000_000) == pytest.approx(30.0)

    def test_unknown_model_uses_default(self):
        # default fallback is $3/M input, $15/M output
        assert app.cost_usd("totally-made-up", 1_000_000, 0) == pytest.approx(3.0)

    def test_zero_tokens_is_zero_cost(self):
        assert app.cost_usd("claude-opus-4-6", 0, 0) == 0.0

    def test_cost_scales_linearly(self):
        one = app.cost_usd("claude-haiku-4-5", 500_000, 500_000)
        two = app.cost_usd("claude-haiku-4-5", 1_000_000, 1_000_000)
        assert two == pytest.approx(one * 2)


class TestEstimateTokens:
    def test_empty_content_is_zero(self):
        assert app.estimate_tokens_from_content("") == 0
        assert app.estimate_tokens_from_content([]) == 0

    def test_string_content(self):
        # CHARS_PER_TOKEN == 4
        assert app.estimate_tokens_from_content("a" * 40) == 10

    def test_minimum_one_token_for_nonempty(self):
        assert app.estimate_tokens_from_content("hi") == 1

    def test_thinking_and_reasoning_counted(self):
        content = [{"text": "abcd", "thinking": "efgh", "reasoning": "ijkl"}]
        # 4 + 4 + 4 chars joined by spaces -> 14 chars // 4 == 3
        assert app.estimate_tokens_from_content(content) == 3


class TestSessionIdFromPath:
    @pytest.mark.parametrize("name,expected", [
        ("abc-123.jsonl", "abc-123"),
        ("abc-123.jsonl.deleted.20260101", "abc-123"),
        ("abc-123.jsonl.reset.9", "abc-123"),
        ("abc-123-topic-1.2.jsonl", "abc-123"),
    ])
    def test_variants(self, name, expected):
        assert app.session_id_from_path("/some/dir/" + name) == expected


class TestRangeClause:
    def test_no_bounds(self):
        where, params = app.range_clause(None, None)
        assert where == ""
        assert params == []

    def test_both_bounds(self):
        where, params = app.range_clause(100, 200)
        assert where.startswith("WHERE")
        assert params == [100, 200]

    def test_only_from(self):
        where, params = app.range_clause(100, None)
        assert "ts >= ?" in where
        assert params == [100]


class TestClassifySessionEdges:
    def test_missing_session_is_unknown(self, sessions_dir):
        assert app.classify_session("does-not-exist") == "unknown"

    def test_empty_first_message_is_unknown(self, sessions_dir):
        write_session(sessions_dir, "s-empty", [user_record("")])
        assert app.classify_session("s-empty") == "unknown"

    def test_malformed_jsonl_does_not_crash(self, sessions_dir):
        path = write_session(sessions_dir, "s-bad", [user_record("hello there")])
        with open(path, "a") as fh:
            fh.write("{ this is not json\n")
        # Should still classify from the valid first line, not raise.
        assert app.classify_session("s-bad") == "chat/main"


class TestParseSessionLine:
    def test_line_without_usage_is_ignored(self, temp_db, sessions_dir):
        conn = app.get_db()
        app.parse_session_line(conn, '{"type":"message","message":{"role":"assistant"}}', "s1")
        conn.commit()
        assert conn.execute("SELECT COUNT(*) FROM token_runs").fetchone()[0] == 0

    def test_blank_and_garbage_lines_ignored(self, temp_db):
        conn = app.get_db()
        app.parse_session_line(conn, "", "s1")
        app.parse_session_line(conn, "not json at all", "s1")
        conn.commit()
        assert conn.execute("SELECT COUNT(*) FROM token_runs").fetchone()[0] == 0

    def test_error_stop_reason_sets_status(self, temp_db, sessions_dir):
        import json
        conn = app.get_db()
        rec = assistant_record("m1", "claude-sonnet-4-6", input=10, output=5)
        rec["message"]["stopReason"] = "error"
        rec["message"]["errorMessage"] = "429 rate limited"
        app.parse_session_line(conn, json.dumps(rec), "s1")
        conn.commit()
        row = conn.execute("SELECT status, error_message FROM token_runs").fetchone()
        assert row["status"] == "error"
        assert "429" in row["error_message"]
