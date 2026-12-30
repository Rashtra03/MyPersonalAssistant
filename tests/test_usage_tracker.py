"""Unit tests for usage_tracker.py (Local Token & Inference Time Daily Budget Tracker)."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from usage_tracker import BudgetConfig, UsageRecord, UsageTracker, estimate_tokens


def test_estimate_tokens():
    assert estimate_tokens("") == 0
    assert estimate_tokens("   ") == 0
    assert estimate_tokens("hello") >= 1
    assert estimate_tokens("a" * 40) == 10


def test_record_persists_anonymized_metrics_only(tmp_path: Path):
    path = tmp_path / "usage_stats.json"
    tracker = UsageTracker(path)
    entry, alerts = tracker.record(
        model="local-alpha",
        prompt_tokens=120,
        completion_tokens=80,
        duration_ms=450.5,
        timestamp="2026-12-28T10:00:00",
    )
    assert entry.total_tokens == 200
    assert alerts == []
    assert path.exists()

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert "records" in raw and len(raw["records"]) == 1
    assert set(raw["records"][0].keys()) == {
        "timestamp",
        "model",
        "prompt_tokens",
        "completion_tokens",
        "duration_ms",
    }

    reloaded = UsageTracker(path)
    assert len(reloaded.records()) == 1
    assert reloaded.records()[0].model == "local-alpha"


def test_daily_and_weekly_summaries_with_model_breakdown(tmp_path: Path):
    tracker = UsageTracker(tmp_path / "usage_stats.json")
    today = date(2026, 12, 28)
    three_days_ago = today - timedelta(days=3)
    ten_days_ago = today - timedelta(days=10)

    tracker.record("model-a", 100, 50, 200.0, timestamp=f"{today.isoformat()}T09:00:00")
    tracker.record("model-b", 300, 200, 800.0, timestamp=f"{today.isoformat()}T10:00:00")
    tracker.record("model-a", 400, 100, 500.0, timestamp=f"{three_days_ago.isoformat()}T11:00:00")
    tracker.record("model-a", 999, 999, 999.0, timestamp=f"{ten_days_ago.isoformat()}T12:00:00")

    daily = tracker.summarize(days=1, ref_date=today)
    assert daily["prompts"] == 2
    assert daily["prompt_tokens"] == 400
    assert daily["completion_tokens"] == 250
    assert daily["total_tokens"] == 650
    assert daily["total_duration_ms"] == 1000.0
    assert daily["avg_duration_ms"] == 500.0
    assert list(daily["by_model"].keys()) == ["model-b", "model-a"]

    weekly = tracker.summarize(days=7, ref_date=today)
    assert weekly["prompts"] == 3
    assert weekly["total_tokens"] == 1150
    assert weekly["by_model"]["model-a"]["total_tokens"] == 650
    assert weekly["by_model"]["model-b"]["total_tokens"] == 500


def test_daily_soft_limit_warning_and_exceeded_alerts(tmp_path: Path):
    budget = BudgetConfig(
        daily_token_limit=1000,
        daily_prompt_limit=4,
        daily_duration_ms_limit=1000.0,
        warning_ratio=0.8,
    )
    tracker = UsageTracker(tmp_path / "usage_stats.json", budget=budget)
    day = "2026-12-28"

    # At 850/1000 tokens -> warning alert
    _, alerts = tracker.record("m1", 500, 350, 300.0, timestamp=f"{day}T08:00:00")
    assert any(a["metric"] == "tokens" and a["level"] == "warning" for a in alerts)

    # At 1150/1000 tokens and 1200/1000 ms -> exceeded alerts
    _, alerts2 = tracker.record("m1", 200, 100, 900.0, timestamp=f"{day}T09:00:00")
    levels = {a["metric"]: a["level"] for a in alerts2}
    assert levels["tokens"] == "exceeded"
    assert levels["duration_ms"] == "exceeded"

    summary_text = tracker.format_summary(days=1, ref_date=date(2026, 12, 28))
    assert "Usage Budget Summary" in summary_text
    assert "m1" in summary_text
    assert "Alerts:" in summary_text


def test_record_metrics_and_budget_update_and_clear(tmp_path: Path):
    path = tmp_path / "usage_stats.json"
    tracker = UsageTracker(path)
    fake_metrics = SimpleNamespace(
        model="fast-model",
        prompt_eval_count=60,
        eval_count=40,
        total_duration_ns=250_000_000,
    )
    rec, _ = tracker.record_metrics(fake_metrics, timestamp="2026-12-28T12:00:00")
    assert rec.model == "fast-model"
    assert rec.prompt_tokens == 60
    assert rec.completion_tokens == 40
    assert rec.duration_ms == 250.0

    tracker.set_budget(daily_token_limit=5000, daily_prompt_limit=20, daily_duration_ms_limit=120000)
    reloaded = UsageTracker(path)
    assert reloaded.budget.daily_token_limit == 5000
    assert reloaded.budget.daily_prompt_limit == 20

    assert reloaded.clear() == 1
    assert reloaded.records() == []
    assert reloaded.budget.daily_token_limit == 5000


def test_cli_usage_command_handler(tmp_path: Path):
    src = Path("assistant.py").read_text(encoding="utf-8")
    start = src.index("def handle_usage_command(")
    end = src.index("# ---------------- MAIN ASSISTANT ----------------")
    ns = {"UsageTracker": UsageTracker}
    exec(src[start:end], ns)
    handle = ns["handle_usage_command"]

    tracker = UsageTracker(tmp_path / "cli_usage.json")
    tracker.record("cli-model", 10, 20, 100.0)

    assert "Today" in handle("", tracker=tracker)
    assert "cli-model" in handle("today", tracker=tracker)
    assert "Last 7 days" in handle("week", tracker=tracker)
    assert "Updated daily soft limits" in handle("budget 10000 50 300", tracker=tracker)
    assert "tokens=10000" in handle("budget", tracker=tracker)
    assert "Cleared 1" in handle("reset", tracker=tracker)
    assert tracker.records() == []
