"""Performance tests — bounded memory and no unbounded loops.

Category: Performance
"""

import os

import app
from conftest import user_record, write_session


class TestClassificationIsBounded:
    def test_heartbeat_scan_is_capped(self, sessions_dir, monkeypatch):
        # The heartbeat deep-scan uses fh.read(60000); it must never slurp a
        # multi-megabyte session file wholesale. Patch open() to a reader whose
        # read() asserts a bounded size argument.
        real_open = open
        seen = {"capped": True}

        class CappedFile:
            def __init__(self, f):
                self._f = f

            def read(self, n=-1):
                if n == -1:
                    seen["capped"] = False
                return self._f.read(n)

            def __iter__(self):
                return iter(self._f)

            def __enter__(self):
                return self

            def __exit__(self, *a):
                self._f.close()

        def guarded_open(path, *a, **k):
            return CappedFile(real_open(path, *a, **k))

        write_session(sessions_dir, "hb", [user_record("read heartbeat.md then check email inbox")])
        monkeypatch.setattr("builtins.open", guarded_open)
        assert app.classify_session("hb") == "heartbeat/email"
        assert seen["capped"] is True


class TestSessionTypeCache:
    def test_classify_runs_once_per_session(self, monkeypatch):
        calls = {"n": 0}

        def counting(sid):
            calls["n"] += 1
            return "chat/main"

        monkeypatch.setattr(app, "classify_session", counting)
        app._session_type_cache.clear()
        app.get_session_type("sid-1")
        app.get_session_type("sid-1")
        app.get_session_type("sid-1")
        assert calls["n"] == 1  # cached, not re-scanned every call


class TestSessionFilesEnumeration:
    def test_no_duplicate_files_and_locks_skipped(self, sessions_dir):
        write_session(sessions_dir, "a", [user_record("hi")])
        # A stale lock file must be ignored by the ingest enumerator.
        open(os.path.join(sessions_dir, "a.jsonl.lock"), "w").close()
        files = list(app.session_files())
        assert len(files) == len(set(files))  # no duplicates
        assert not any(f.endswith(".lock") for f in files)


class TestEstimateTokensLinear:
    def test_large_content_bounded_result(self):
        # 1 MB of text -> chars // 4, a single bounded integer, no growth per call.
        n = app.estimate_tokens_from_content("x" * 1_000_000)
        assert n == 250_000
