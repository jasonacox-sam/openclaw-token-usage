import importlib.util
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path


APP_FILE = Path(__file__).parents[1] / "app.py"
SPEC = importlib.util.spec_from_file_location("token_dashboard_app", APP_FILE)
APP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(APP)


class TrajectoryUsageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        APP.DB_PATH = str(Path(self.tmp.name) / "tokens.db")
        APP.SESSIONS_DIR = self.tmp.name
        APP._session_type_cache.clear()
        APP.init_db()
        self.conn = sqlite3.connect(APP.DB_PATH)
        self.conn.row_factory = sqlite3.Row

    def tearDown(self):
        self.conn.close()
        self.tmp.cleanup()

    def test_ingests_chatgpt_responses_completion(self):
        event = {
            "type": "model.completed",
            "ts": "2026-09-14T05:40:55.185Z",
            "runId": "run-123",
            "provider": "openai",
            "modelId": "gpt-5.6-sol",
            "modelApi": "openai-chatgpt-responses",
            "data": {"usage": {"input": 671, "output": 4, "cacheRead": 185856, "total": 186531}},
        }
        APP.parse_session_line(self.conn, __import__("json").dumps(event), "session-1")
        self.conn.commit()
        row = self.conn.execute("SELECT * FROM token_runs").fetchone()
        self.assertEqual(row["input_tokens"], 671)
        self.assertEqual(row["output_tokens"], 4)
        self.assertEqual(row["cache_read_tokens"], 185856)
        self.assertEqual(row["total_tokens"], 186531)

    def test_ignores_zero_usage_placeholder(self):
        event = {"type": "message", "id": "m1", "timestamp": "2026-09-14T05:40:55Z",
                 "message": {"model": "gpt-5.6-sol", "usage": {"input": 0, "output": 0,
                 "cacheRead": 0, "cacheWrite": 0, "totalTokens": 0}, "content": []}}
        APP.parse_session_line(self.conn, __import__("json").dumps(event), "session-1")
        self.conn.commit()
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM token_runs").fetchone()[0], 0)

    def test_trajectory_path_uses_base_session_id(self):
        path = Path(self.tmp.name) / "session-1.trajectory.jsonl"
        self.assertEqual(APP.session_id_from_path(str(path)), "session-1")

    def test_normalizes_trajectory_session_and_classifies_chat(self):
        transcript = Path(self.tmp.name) / "session-1.jsonl"
        transcript.write_text(json.dumps({
            "type": "message",
            "message": {"role": "user", "content": "telegram message_id 123"},
        }) + "\n")
        event = {
            "type": "model.completed",
            "ts": "2026-09-14T05:40:55.185Z",
            "runId": "run-normalize",
            "provider": "openai",
            "modelId": "gpt-5.6-sol",
            "modelApi": "openai-chatgpt-responses",
            "data": {"usage": {"input": 10, "output": 2, "cacheRead": 30, "total": 42}},
        }
        APP.parse_session_line(self.conn, json.dumps(event), "session-1.trajectory")
        repaired = APP.normalize_trajectory_rows(self.conn)
        row = self.conn.execute("SELECT session_id, job_id, session_type FROM token_runs").fetchone()
        self.assertEqual(repaired, 1)
        self.assertEqual(tuple(row), ("session-1", "session-1", "chat/main"))

    def test_dedupes_mirrored_assistant_usage(self):
        message = {
            "type": "message",
            "id": "message-1",
            "timestamp": "2026-09-14T05:40:55Z",
            "message": {
                "model": "gpt-5.6-sol",
                "usage": {"input": 10, "output": 2, "cacheRead": 30,
                          "cacheWrite": 0, "totalTokens": 42},
                "content": [{"type": "text", "text": "done"}],
            },
        }
        completion = {
            "type": "model.completed",
            "ts": "2026-09-14T05:40:55.185Z",
            "runId": "run-authoritative",
            "provider": "openai",
            "modelId": "gpt-5.6-sol",
            "modelApi": "openai-chatgpt-responses",
            "data": {"usage": {"input": 10, "output": 2, "cacheRead": 30,
                               "cacheWrite": 0, "total": 42}},
        }
        APP.parse_session_line(self.conn, json.dumps(message), "session-1")
        APP.parse_session_line(self.conn, json.dumps(completion), "session-1")
        removed = APP.dedupe_trajectory_mirrors(self.conn)
        rows = self.conn.execute("SELECT run_id, total_tokens FROM token_runs").fetchall()
        self.assertEqual(removed, 1)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["run_id"], "trajectory:run-authoritative")
        self.assertEqual(rows[0]["total_tokens"], 42)

    def test_ingests_glm_error_without_double_counting_cumulative_usage(self):
        event = {
            "type": "model.completed",
            "ts": "2026-10-10T19:17:40.452Z",
            "runId": "glm-run",
            "provider": "zai",
            "modelId": "glm-5",
            "modelApi": "openai-completions",
            "data": {
                "promptError": "upstream failed",
                "aborted": True,
                "usage": {"input": 100, "output": 20, "cacheRead": 300, "total": 420},
            },
        }
        APP.parse_session_line(self.conn, json.dumps(event), "session-1")
        row = self.conn.execute("SELECT * FROM token_runs").fetchone()
        self.assertEqual(row["status"], "error")
        self.assertEqual(row["provider"], "zai")
        self.assertEqual(row["total_tokens"], 0)
        self.assertEqual(row["cost_usd"], 0)

    def test_ingests_grok_zero_usage_error(self):
        event = {
            "type": "model.completed",
            "ts": "2026-10-10T21:12:17.278Z",
            "runId": "grok-run",
            "provider": "xai",
            "modelId": "grok-4.6",
            "modelApi": "openai-responses",
            "data": {"promptError": "capacity", "aborted": True},
        }
        APP.parse_session_line(self.conn, json.dumps(event), "session-1")
        row = self.conn.execute("SELECT * FROM token_runs").fetchone()
        self.assertEqual((row["status"], row["provider"], row["total_tokens"]),
                         ("error", "xai", 0))

    def test_ingests_chatgpt_zero_usage_error(self):
        event = {
            "type": "model.completed",
            "ts": "2026-10-10T22:00:00Z",
            "runId": "openai-error",
            "provider": "openai",
            "modelId": "gpt-5.6-terra",
            "modelApi": "openai-chatgpt-responses",
            "data": {"promptError": "request failed"},
        }
        APP.parse_session_line(self.conn, json.dumps(event), "session-1")
        row = self.conn.execute("SELECT * FROM token_runs").fetchone()
        self.assertEqual((row["status"], row["total_tokens"]), ("error", 0))

    def test_aborted_without_error_is_cancelled(self):
        event = {
            "type": "model.completed",
            "ts": "2026-10-10T22:26:06.013Z",
            "runId": "cancelled-run",
            "provider": "zai",
            "modelId": "glm-5",
            "modelApi": "openai-completions",
            "data": {"aborted": True, "usage": {"input": 10, "total": 10}},
        }
        APP.parse_session_line(self.conn, json.dumps(event), "session-1")
        row = self.conn.execute("SELECT * FROM token_runs").fetchone()
        self.assertEqual((row["status"], row["total_tokens"]), ("cancelled", 0))

    def test_normalizes_provider_from_model(self):
        self.assertEqual(APP.normalize_provider("glm-5"), "zai")
        self.assertEqual(APP.normalize_provider("grok-4.6"), "xai")
        self.assertEqual(APP.normalize_provider("kimi-for-coding"), "moonshot")

    def test_does_not_duplicate_legacy_mirrored_error(self):
        self.conn.execute("""
            INSERT INTO token_runs
              (run_id, session_id, model, provider, ts, status, total_tokens)
            VALUES ('legacy-error', 'session-1', 'glm-5', 'unknown',
                    1791660000, 'error', 12)
        """)
        event = {
            "type": "model.completed",
            "ts": "2026-10-10T17:00:01Z",
            "runId": "legacy-run",
            "provider": "zai",
            "modelId": "glm-5",
            "modelApi": "openai-completions",
            "data": {"promptError": "failed", "usage": {"total": 12}},
        }
        # Use the stored timestamp to avoid coupling the fixture to timezone.
        event["ts"] = __import__("datetime").datetime.fromtimestamp(
            1791660001, __import__("datetime").timezone.utc
        ).isoformat().replace("+00:00", "Z")
        APP.parse_session_line(self.conn, json.dumps(event), "session-1")
        count = self.conn.execute("SELECT COUNT(*) FROM token_runs").fetchone()[0]
        self.assertEqual(count, 1)


if __name__ == "__main__":
    unittest.main()
