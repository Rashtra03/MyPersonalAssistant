"""Unit tests for usage_tracker.py observability dashboard, cost estimates, CSV/JSON export, and /stats CLI."""
import csv
import json
from datetime import date

from assistant import handle_stats_command
from usage_tracker import (
    EXPORT_COLUMNS,
    UsageRecord,
    UsageTracker,
    estimate_record_cost,
    export_usage,
    filter_by_date_range,
    format_stats_report,
    latency_percentiles,
    summarize_by_day,
    summarize_by_model,
)

PRICES = {
    "gpt-4o": {"input": 5.0, "output": 15.0},   # USD per 1M tokens
    "local-free": 0.0,                           # zero-rate model
}


def test_empty_and_single_entry_aggregates():
    assert latency_percentiles([]) == {"p50": 0.0, "p95": 0.0}
    assert summarize_by_model([]) == {}
    assert summarize_by_day([]) == {}
    assert "No usage metrics" in format_stats_report([], period="week")

    one = [UsageRecord("2026-12-01T10:00:00", "gpt-4o", 1000, 2000, 250.0)]
    assert latency_percentiles(one) == {"p50": 250.0, "p95": 250.0}
    by_m = summarize_by_model(one, price_table=PRICES)
    assert by_m["gpt-4o"]["total_tokens"] == 3000
    assert by_m["gpt-4o"]["measured_cost_usd"] == 0.035


def test_multiday_filter_and_percentiles():
    recs = [
        {"timestamp": "2026-12-01T08:00:00", "model": "gpt-4o", "prompt_tokens": 100, "completion_tokens": 100, "duration_ms": 100.0},
        {"timestamp": "2026-12-02T08:00:00", "model": "gpt-4o", "prompt_tokens": 200, "completion_tokens": 200, "duration_ms": 200.0},
        {"timestamp": "2026-12-03T08:00:00", "model": "local-free", "prompt_tokens": 300, "completion_tokens": 300, "duration_ms": 500.0},
    ]
    sub = filter_by_date_range(recs, start="2026-12-02", end="2026-12-03")
    assert len(sub) == 2
    assert list(summarize_by_day(recs).keys()) == ["2026-12-01", "2026-12-02", "2026-12-03"]
    assert latency_percentiles(recs) == {"p50": 200.0, "p95": 500.0}


def test_csv_and_json_export_cost_semantics_and_parity(tmp_path):
    recs = [
        # 1. Priced model, known usage -> (1000*5 + 2000*15)/1e6 = 0.035
        {"timestamp": "2026-12-01T10:00:00", "model": "gpt-4o", "prompt_tokens": 1000, "completion_tokens": 2000, "duration_ms": 120.0},
        # 2. Zero-rate model, known usage -> 0.0
        {"timestamp": "2026-12-01T11:00:00", "model": "local-free", "prompt_tokens": 500, "completion_tokens": 500, "duration_ms": 80.0},
        # 3. Unpriced model, known usage -> None / ""
        {"timestamp": "2026-12-01T12:00:00", "model": "mystery-llm", "prompt_tokens": 400, "completion_tokens": 600, "duration_ms": 150.0},
        # 4. Priced model, missing usage -> None / ""
        {"timestamp": "2026-12-01T13:00:00", "model": "gpt-4o", "prompt_tokens": None, "completion_tokens": None, "duration_ms": 90.0},
    ]

    assert estimate_record_cost(recs[0], PRICES) == 0.035
    assert estimate_record_cost(recs[1], PRICES) == 0.0
    assert estimate_record_cost(recs[2], PRICES) is None
    assert estimate_record_cost(recs[3], PRICES) is None

    json_path = str(tmp_path / "usage.json")
    csv_path = str(tmp_path / "usage.csv")
    export_usage(recs, json_path, price_table=PRICES, fmt="json")
    export_usage(recs, csv_path, price_table=PRICES, fmt="csv")

    jdata = json.loads(open(json_path, encoding="utf-8").read())
    assert jdata["count"] == 4
    assert jdata["measured_cost_subtotal"] == 0.035
    assert jdata["rows"][0]["cost_usd"] == 0.035
    assert jdata["rows"][1]["cost_usd"] == 0.0
    assert jdata["rows"][2]["cost_usd"] is None
    assert jdata["rows"][3]["cost_usd"] is None
    assert jdata["rows"][3]["prompt_tokens"] is None
    assert jdata["rows"][3]["total_tokens"] is None

    with open(csv_path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames) == EXPORT_COLUMNS
        crows = list(reader)

    assert len(crows) == 5  # 4 request rows + 1 summary row
    assert crows[0]["cost_usd"] == "0.035"
    assert crows[1]["cost_usd"] == "0.0"
    assert crows[2]["cost_usd"] == ""
    assert crows[3]["cost_usd"] == ""
    assert crows[3]["prompt_tokens"] == ""
    assert crows[3]["total_tokens"] == ""
    assert crows[4]["model"] == "MEASURED_COST_SUBTOTAL"
    assert float(crows[4]["cost_usd"]) == jdata["measured_cost_subtotal"]


def test_cli_stats_empty_state(tmp_path):
    tracker = UsageTracker(filepath=str(tmp_path / "empty_usage.json"))
    out = handle_stats_command("week", tracker=tracker, price_table=PRICES)
    assert "No usage metrics" in out

    tracker._records.append(UsageRecord(f"{date.today().isoformat()}T09:00:00", "local-free", 100, 100, 50.0))
    out2 = handle_stats_command("day", tracker=tracker, price_table=PRICES)
    assert "local-free" in out2 and "$0.000000" in out2
