"""Tests for externalised MODEL_PRICING configuration.

MODEL_PRICING is built from the built-in `_DEFAULT_MODEL_PRICING` defaults with
optional per-model overrides layered on top via two env vars (matching app.py's
env-var config style):

    MODEL_PRICING_FILE  path to a JSON pricing file
    MODEL_PRICING_JSON  inline JSON (applied last, takes precedence)

This module is self-contained (it inserts the repo root on sys.path itself and
does not depend on a shared conftest) and exercises all 7 test categories.
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app  # noqa: E402


# ── Security: untrusted override input is validated, never crashes/executes ──
class TestSecurity:
    def test_non_dict_json_is_ignored(self, monkeypatch):
        monkeypatch.setenv("MODEL_PRICING_JSON", '["not", "an", "object"]')
        pricing = app._load_model_pricing()
        assert pricing == app._DEFAULT_MODEL_PRICING  # defaults preserved

    def test_malformed_json_is_ignored(self, monkeypatch):
        monkeypatch.setenv("MODEL_PRICING_JSON", "{ this is not json")
        pricing = app._load_model_pricing()
        assert pricing["claude-sonnet-4-6"]["input"] == 5.00

    def test_non_numeric_price_is_rejected(self, monkeypatch):
        # A price value that can't be coerced to float must not poison the table.
        monkeypatch.setenv("MODEL_PRICING_JSON",
                           '{"evil":{"input":"__import__","output":"os.system"}}')
        pricing = app._load_model_pricing()
        assert "evil" not in pricing

    def test_unreadable_file_path_is_ignored(self, monkeypatch):
        monkeypatch.setenv("MODEL_PRICING_FILE", "/no/such/pricing/file.json")
        pricing = app._load_model_pricing()
        assert pricing == app._DEFAULT_MODEL_PRICING


# ── Performance: bounded merge, defaults never mutated across loads ───────────
class TestPerformance:
    def test_defaults_not_mutated_by_override(self, monkeypatch):
        before = json.dumps(app._DEFAULT_MODEL_PRICING, sort_keys=True)
        monkeypatch.setenv("MODEL_PRICING_JSON", '{"claude-sonnet-4-6":{"input":99,"output":99}}')
        app._load_model_pricing()
        after = json.dumps(app._DEFAULT_MODEL_PRICING, sort_keys=True)
        assert before == after  # source-of-truth defaults untouched

    def test_repeated_loads_return_independent_tables(self, monkeypatch):
        monkeypatch.delenv("MODEL_PRICING_JSON", raising=False)
        monkeypatch.delenv("MODEL_PRICING_FILE", raising=False)
        a = app._load_model_pricing()
        b = app._load_model_pricing()
        a["claude-sonnet-4-6"]["input"] = 0.0
        assert b["claude-sonnet-4-6"]["input"] == 5.00  # no shared mutable state


# ── Retry: no external calls to retry (local file read) — see note ───────────
class TestRetry:
    # NOTE: pricing config is loaded from a local env var / local file only —
    # there is no network call to retry with backoff. The resilience contract is
    # graceful degradation: a missing/unreadable file falls back to defaults
    # rather than raising. This placeholder asserts that contract so the
    # category is explicit, not silently omitted.
    def test_missing_file_falls_back_to_defaults(self, monkeypatch):
        monkeypatch.setenv("MODEL_PRICING_FILE", "/definitely/not/here.json")
        monkeypatch.delenv("MODEL_PRICING_JSON", raising=False)
        assert app._load_model_pricing() == app._DEFAULT_MODEL_PRICING


# ── Unit: loader edge cases ───────────────────────────────────────────────────
class TestUnit:
    def test_default_when_no_env(self, monkeypatch):
        monkeypatch.delenv("MODEL_PRICING_JSON", raising=False)
        monkeypatch.delenv("MODEL_PRICING_FILE", raising=False)
        assert app._load_model_pricing() == app._DEFAULT_MODEL_PRICING

    def test_override_existing_model(self, monkeypatch):
        monkeypatch.setenv("MODEL_PRICING_JSON", '{"claude-sonnet-4-6":{"input":9,"output":40}}')
        p = app._load_model_pricing()
        assert p["claude-sonnet-4-6"] == {"input": 9.0, "output": 40.0}

    def test_add_new_model(self, monkeypatch):
        monkeypatch.setenv("MODEL_PRICING_JSON", '{"my-local-model":{"input":0,"output":0}}')
        p = app._load_model_pricing()
        assert p["my-local-model"] == {"input": 0.0, "output": 0.0}
        # existing defaults still present
        assert "claude-opus-4-6" in p

    def test_entry_missing_output_key_is_rejected(self, monkeypatch):
        monkeypatch.setenv("MODEL_PRICING_JSON", '{"partial":{"input":1.0}}')
        assert "partial" not in app._load_model_pricing()

    def test_json_takes_precedence_over_file(self, monkeypatch, tmp_path):
        f = tmp_path / "pricing.json"
        f.write_text(json.dumps({"claude-sonnet-4-6": {"input": 1, "output": 1}}))
        monkeypatch.setenv("MODEL_PRICING_FILE", str(f))
        monkeypatch.setenv("MODEL_PRICING_JSON", '{"claude-sonnet-4-6":{"input":2,"output":2}}')
        p = app._load_model_pricing()
        assert p["claude-sonnet-4-6"] == {"input": 2.0, "output": 2.0}


# ── Integration: overrides flow through cost_usd ─────────────────────────────
class TestIntegration:
    def test_cost_usd_uses_overridden_price(self, monkeypatch):
        monkeypatch.setenv("MODEL_PRICING_JSON", '{"claude-sonnet-4-6":{"input":10,"output":20}}')
        monkeypatch.setattr(app, "MODEL_PRICING", app._load_model_pricing())
        # 1M input @ $10/M + 1M output @ $20/M = 30.0
        assert app.cost_usd("claude-sonnet-4-6", 1_000_000, 1_000_000) == pytest.approx(30.0)

    def test_file_and_json_merge(self, monkeypatch, tmp_path):
        f = tmp_path / "pricing.json"
        f.write_text(json.dumps({"from-file": {"input": 1, "output": 1}}))
        monkeypatch.setenv("MODEL_PRICING_FILE", str(f))
        monkeypatch.setenv("MODEL_PRICING_JSON", '{"from-json":{"input":2,"output":2}}')
        p = app._load_model_pricing()
        assert "from-file" in p and "from-json" in p


# ── Functional: end-to-end golden + error path via a real file ───────────────
class TestFunctional:
    def test_golden_file_override(self, monkeypatch, tmp_path):
        f = tmp_path / "prices.json"
        f.write_text(json.dumps({"claude-haiku-4-5": {"input": 100, "output": 200}}))
        monkeypatch.setenv("MODEL_PRICING_FILE", str(f))
        monkeypatch.delenv("MODEL_PRICING_JSON", raising=False)
        monkeypatch.setattr(app, "MODEL_PRICING", app._load_model_pricing())
        assert app.cost_usd("claude-haiku-4-5", 1_000_000, 0) == pytest.approx(100.0)

    def test_error_path_bad_file_keeps_defaults(self, monkeypatch, tmp_path):
        f = tmp_path / "prices.json"
        f.write_text("<<< not json >>>")
        monkeypatch.setenv("MODEL_PRICING_FILE", str(f))
        monkeypatch.delenv("MODEL_PRICING_JSON", raising=False)
        p = app._load_model_pricing()
        assert p["claude-haiku-4-5"]["input"] == 0.80  # default retained


# ── Frame: smoke / wiring sanity ─────────────────────────────────────────────
class TestFrame:
    def test_symbols_present(self):
        assert callable(app._load_model_pricing)
        assert callable(app._read_pricing_file)
        assert isinstance(app._DEFAULT_MODEL_PRICING, dict)
        assert isinstance(app.MODEL_PRICING, dict)

    def test_defaults_present_in_table(self):
        for model in ("claude-sonnet-4-6", "claude-opus-4-6", "gpt-5.2"):
            assert model in app.MODEL_PRICING
