"""Unit tests for eval_suite.py (Local LLM response quality & regression runner)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import patch

import pytest

import core
from eval_suite import (
    DEFAULT_EVAL_CASES,
    EvalCase,
    EvalReport,
    compare_reports,
    create_sample_suite,
    evaluate_case,
    format_comparison,
    load_eval_cases,
    run_eval_suite,
    save_eval_cases,
)


# ---------- EvalCase Validation & JSONL I/O ----------

def test_eval_case_validation():
    case = EvalCase(
        id="c1",
        prompt="What is 2 + 2?",
        expected_keywords=["4"],
        forbidden_patterns=[r"\b5\b"],
        max_latency_ms=500,
    )
    assert case.id == "c1"
    assert case.max_latency_ms == 500.0

    with pytest.raises(ValueError):
        EvalCase(prompt="   ")

    with pytest.raises(ValueError):
        EvalCase(prompt="hi", forbidden_patterns=["[unclosed"])

    with pytest.raises(ValueError):
        EvalCase(prompt="hi", max_latency_ms=-10)

    with pytest.raises(ValueError):
        EvalCase(prompt="hi", expected_keywords="not-a-list")  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        EvalCase(prompt="hi", max_latency_ms=True)  # type: ignore[arg-type]


def test_load_and_save_jsonl_roundtrip(tmp_path: Path):
    suite_path = tmp_path / "suite.jsonl"
    cases = [
        EvalCase(
            id="geo_1",
            prompt="Capital of France?",
            expected_keywords=["Paris"],
            forbidden_patterns=[r"London"],
            max_latency_ms=2000,
            tags=["geo"],
        ),
        EvalCase(
            id="math_1",
            prompt="Compute 6 * 7",
            expected_keywords=["42"],
        ),
    ]
    save_eval_cases(cases, suite_path)

    # Append blank line and comment to verify parser ignores them
    with open(suite_path, "a", encoding="utf-8") as f:
        f.write("\n# trailing comment\n")

    loaded = load_eval_cases(suite_path)
    assert len(loaded) == 2
    assert loaded[0].id == "geo_1"
    assert loaded[0].expected_keywords == ["Paris"]
    assert loaded[0].forbidden_patterns == [r"London"]
    assert loaded[0].max_latency_ms == 2000.0
    assert loaded[1].id == "math_1"


def test_load_jsonl_errors(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_eval_cases(tmp_path / "missing.jsonl")

    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text('{"prompt": "ok"}\nnot json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        load_eval_cases(bad_json)

    bad_schema = tmp_path / "schema.jsonl"
    bad_schema.write_text('{"prompt": ""}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_eval_cases(bad_schema)


def test_create_sample_suite(tmp_path: Path):
    out = create_sample_suite(tmp_path / "starter.jsonl")
    loaded = load_eval_cases(out)
    assert len(loaded) == len(DEFAULT_EVAL_CASES)
    assert loaded[0].id == DEFAULT_EVAL_CASES[0].id


# ---------- Scoring Logic ----------

def test_evaluate_case_pass_and_partial_keyword_score():
    case = EvalCase(
        id="kw_test",
        prompt="Name primary colors",
        expected_keywords=["red", "blue"],
        forbidden_patterns=[r"\bblack\b"],
        max_latency_ms=500,
    )
    ok = evaluate_case(case, "Red and Blue are primary colors.", latency_ms=120.0)
    assert ok.passed is True
    assert ok.score == 1.0
    assert ok.matched_keywords == ["red", "blue"]
    assert ok.missing_keywords == []
    assert ok.triggered_forbidden == []
    assert ok.latency_exceeded is False

    partial = evaluate_case(case, "Red is a primary color.", latency_ms=120.0)
    assert partial.passed is False
    assert partial.missing_keywords == ["blue"]
    # (0.5 keywords + 1.0 forbidden + 1.0 latency) / 3 = 0.8333
    assert partial.score == pytest.approx(0.8333, abs=1e-4)


def test_evaluate_case_forbidden_pattern_and_latency():
    case = EvalCase(
        id="strict",
        prompt="Say hello",
        expected_keywords=["hello"],
        forbidden_patterns=[r"sorry", r"```"],
        max_latency_ms=100,
    )
    res = evaluate_case(case, "Hello! Sorry, here is ```code```", latency_ms=250.0)
    assert res.passed is False
    assert res.triggered_forbidden == [r"sorry", r"```"]
    assert res.latency_exceeded is True
    assert res.checks["keywords"] is True
    assert res.checks["forbidden"] is False
    assert res.checks["latency"] is False
    assert res.score == pytest.approx(1 / 3, abs=1e-4)


def test_evaluate_case_case_sensitive_and_error():
    case = EvalCase(id="cs", prompt="Say PARIS", expected_keywords=["PARIS"], case_sensitive=True)
    assert evaluate_case(case, "paris", 10.0).passed is False
    assert evaluate_case(case, "PARIS", 10.0).passed is True

    err = evaluate_case(case, "", 5.0, error="connection: refused")
    assert err.passed is False
    assert err.score == 0.0
    assert err.error == "connection: refused"
    assert err.checks == {"backend": False}


# ---------- Runner & Backend Tests ----------

def test_run_eval_suite_with_mock_backend(tmp_path: Path):
    cases = [
        EvalCase(id="c1", prompt="Capital of France?", expected_keywords=["Paris"]),
        EvalCase(id="c2", prompt="What is 2+2?", expected_keywords=["4"], forbidden_patterns=[r"\b5\b"]),
    ]

    responses = {
        "Capital of France?": "The capital of France is Paris.",
        "What is 2+2?": "It is 5.",
    }

    def mock_backend(prompt: str, model: str | None, system_prompt: str | None) -> str:
        assert model == "mock-model"
        assert system_prompt == "Be concise."
        return responses[prompt]

    report_path = tmp_path / "report.json"
    report = run_eval_suite(
        cases,
        model="mock-model",
        system_prompt="Be concise.",
        suite_name="smoke",
        backend=mock_backend,
        save_report_path=report_path,
    )

    assert report.total == 2
    assert report.passed == 1
    assert report.failed == 1
    assert report.pass_rate == 50.0
    assert report.avg_score == pytest.approx(0.5, abs=1e-4)
    assert report_path.exists()

    reloaded = EvalReport.load_json(report_path)
    assert reloaded.model == "mock-model"
    assert reloaded.total == 2
    assert reloaded.results[1].missing_keywords == ["4"]
    assert reloaded.results[1].triggered_forbidden == [r"\b5\b"]


def test_run_eval_suite_handles_backend_exceptions_and_latency():
    cases = [
        EvalCase(id="ok", prompt="good", expected_keywords=["ok"]),
        EvalCase(id="boom", prompt="fail", expected_keywords=["ok"]),
        EvalCase(id="slow", prompt="sleep", expected_keywords=["done"], max_latency_ms=10),
    ]

    def flaky_backend(prompt: str, model: str | None, system_prompt: str | None):
        if prompt == "fail":
            raise RuntimeError("backend exploded")
        if prompt == "sleep":
            time.sleep(0.03)
            return core.ChatResult(answer="done")
        return core.ChatResult(answer="ok")

    report = run_eval_suite(cases, model="flaky", backend=flaky_backend)
    assert report.total == 3
    assert report.passed == 1
    assert report.failed == 2
    by_id = {r.case_id: r for r in report.results}
    assert by_id["ok"].passed is True
    assert by_id["boom"].error == "backend exploded"
    assert by_id["boom"].score == 0.0
    assert by_id["slow"].latency_exceeded is True


def test_run_eval_suite_default_backend_uses_core_chat():
    case = EvalCase(id="core_test", prompt="Say hi", expected_keywords=["hello"])
    with patch("eval_suite.core.build_messages", return_value=[
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "Say hi"},
    ]) as mock_build, patch(
        "eval_suite.core.chat",
        return_value=core.ChatResult(answer="Hello there!"),
    ) as mock_chat:
        report = run_eval_suite([case], model="test-model", system_prompt="SYS")

    assert report.passed == 1
    mock_build.assert_called_once_with("SYS", [{"role": "user", "content": "Say hi"}])
    assert mock_chat.call_count == 1
    assert mock_chat.call_args.args[0] == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "Say hi"},
    ]
    assert mock_chat.call_args.kwargs["model"] == "test-model"


def test_run_eval_suite_handles_chat_result_error():
    case = EvalCase(id="err_test", prompt="hi", expected_keywords=["hi"])
    with patch(
        "eval_suite.core.chat",
        return_value=core.ChatResult(error=core.ERROR_CONNECTION),
    ):
        report = run_eval_suite([case], model="offline-model")

    assert report.passed == 0
    assert report.failed == 1
    assert report.results[0].error == core.ERROR_CONNECTION
    assert report.results[0].score == 0.0


# ---------- Baseline Comparison & Summary Formatting ----------

def test_compare_reports_detects_regression_and_improvement(tmp_path: Path):
    cases = [
        EvalCase(id="c1", prompt="p1", expected_keywords=["alpha"]),
        EvalCase(id="c2", prompt="p2", expected_keywords=["beta"]),
    ]

    baseline = run_eval_suite(
        cases,
        model="model-v1",
        backend=lambda p, m, s: "alpha" if p == "p1" else "wrong",
    )
    baseline_file = tmp_path / "baseline.json"
    baseline.save_json(baseline_file)

    current = run_eval_suite(
        cases,
        model="model-v2",
        backend=lambda p, m, s: "wrong" if p == "p1" else "beta",
        baseline=baseline_file,
    )

    assert current.baseline_delta is not None
    delta = current.baseline_delta
    assert delta["baseline_model"] == "model-v1"
    assert delta["current_model"] == "model-v2"
    assert delta["pass_rate_delta"] == 0.0
    assert delta["avg_score_delta"] == 0.0
    assert delta["has_regression"] is True
    assert [x["case_id"] for x in delta["regressed_cases"]] == ["c1"]
    assert [x["case_id"] for x in delta["improved_cases"]] == ["c2"]

    summary = current.format_summary()
    assert "Eval Report" in summary
    assert "REGRESSION DETECTED" in summary
    assert "c1" in summary
    assert "c2" in summary


def test_compare_reports_no_regression():
    cases = [EvalCase(id="c1", prompt="p1", expected_keywords=["ok"])]
    baseline = run_eval_suite(cases, model="v1", backend=lambda p, m, s: "bad")
    current = run_eval_suite(cases, model="v2", backend=lambda p, m, s: "ok")
    delta = compare_reports(current, baseline)
    assert delta["has_regression"] is False
    assert delta["pass_rate_delta"] == 100.0
    assert delta["avg_score_delta"] == 1.0
    text = format_comparison(delta)
    assert "NO REGRESSION" in text
    assert "+100.0%" in text


def test_eval_case_from_dict_allows_null_lists():
    case = EvalCase.from_dict(
        {
            "id": "nulls",
            "prompt": "Hello?",
            "expected_keywords": None,
            "forbidden_patterns": None,
            "tags": None,
        }
    )
    assert case.expected_keywords == []
    assert case.forbidden_patterns == []
    assert case.tags == []


def test_eval_suite_respects_core_single_source_invariant():
    content = Path("eval_suite.py").read_text(encoding="utf-8")
    for forbidden in ("11434", "llama3.2", "requests.post("):
        assert forbidden not in content


def test_compare_reports_tracks_new_and_removed_cases():
    base_cases = [
        EvalCase(id="shared", prompt="p1", expected_keywords=["ok"]),
        EvalCase(id="old_only", prompt="p2", expected_keywords=["ok"]),
    ]
    curr_cases = [
        EvalCase(id="shared", prompt="p1", expected_keywords=["ok"]),
        EvalCase(id="new_only", prompt="p3", expected_keywords=["ok"]),
    ]
    baseline = run_eval_suite(base_cases, model="v1", backend=lambda p, m, s: "ok")
    current = run_eval_suite(curr_cases, model="v2", backend=lambda p, m, s: "ok")
    delta = compare_reports(current, baseline)
    assert delta["new_cases"] == ["new_only"]
    assert delta["removed_cases"] == ["old_only"]
    formatted = format_comparison(delta)
    assert "new_only" in formatted
    assert "old_only" in formatted


# ---------- CLI /eval Handler Tests ----------

def _load_handle_eval_command():
    """Extract handle_eval_command from assistant.py without importing unrelated syntax."""
    import os
    from types import SimpleNamespace

    source = Path("assistant.py").read_text(encoding="utf-8")
    marker = "\ndef handle_eval_command("
    start = source.index(marker) + 1
    end = source.index("\n\n# ---------------- MAIN ASSISTANT ----------------", start)
    func_source = source[start:end]

    ns = {
        "os": os,
        "Path": Path,
        "SYSTEM_PROMPT": "Default system prompt.",
        "DEFAULT_EVAL_CASES": DEFAULT_EVAL_CASES,
        "DEFAULT_SUITE_PATH": "eval_cases.jsonl",
        "EvalReport": EvalReport,
        "compare_reports": compare_reports,
        "create_sample_suite": create_sample_suite,
        "format_comparison": format_comparison,
        "load_eval_cases": load_eval_cases,
        "run_eval_suite": run_eval_suite,
        "SimpleNamespace": SimpleNamespace,
    }
    exec(compile(func_source, "assistant.py", "exec"), ns)
    return ns["handle_eval_command"]


def test_cli_eval_command_init_run_and_compare(tmp_path: Path):
    handle_eval_command = _load_handle_eval_command()

    help_out = handle_eval_command("help")
    assert "Usage:" in help_out
    assert "/eval init" in help_out
    assert "/eval compare" in help_out

    suite_path = tmp_path / "cli_suite.jsonl"
    init_out = handle_eval_command(f'init "{suite_path}"')
    assert "Created starter eval suite" in init_out
    assert suite_path.exists()

    base_report = tmp_path / "base.json"
    curr_report = tmp_path / "curr.json"

    def good_backend(prompt: str, model: str | None, system_prompt: str | None) -> str:
        return "96 Paris - red blue programming"

    def bad_backend(prompt: str, model: str | None, system_prompt: str | None) -> str:
        return "wrong answer"

    run_base = handle_eval_command(
        f'run "{suite_path}" --model m1 --save "{base_report}"',
        backend=good_backend,
    )
    assert "4/4 passed" in run_base
    assert base_report.exists()

    run_curr = handle_eval_command(
        f'"{suite_path}" --model m2 --baseline "{base_report}" --save "{curr_report}"',
        backend=bad_backend,
    )
    assert "0/4 passed" in run_curr
    assert "REGRESSION DETECTED" in run_curr
    assert curr_report.exists()

    cmp_out = handle_eval_command(f'compare "{base_report}" "{curr_report}"')
    assert "m1 -> m2" in cmp_out
    assert "REGRESSION DETECTED" in cmp_out


def test_cli_eval_command_errors():
    handle_eval_command = _load_handle_eval_command()
    assert "requires a value" in handle_eval_command("--model")
    assert "requires a value" in handle_eval_command("--baseline")
    assert "requires a value" in handle_eval_command("--save")
    assert "Unknown option" in handle_eval_command("--bogus")
    assert "Usage: /eval compare" in handle_eval_command("compare only_one.json")


def test_case_system_prompt_overrides_suite_prompt():
    cases = [
        EvalCase(id="override", prompt="p1", expected_keywords=["ok"], system_prompt="CASE_SYS"),
        EvalCase(id="inherit", prompt="p2", expected_keywords=["ok"]),
    ]
    seen: dict[str, str | None] = {}

    def spy_backend(prompt: str, model: str | None, system_prompt: str | None) -> str:
        seen[prompt] = system_prompt
        return "ok"

    report = run_eval_suite(
        cases,
        model="spy",
        system_prompt="SUITE_SYS",
        persona="coder",
        backend=spy_backend,
    )
    assert report.passed == 2
    assert report.persona == "coder"
    assert seen == {"p1": "CASE_SYS", "p2": "SUITE_SYS"}
