"""Local LLM response quality & regression evaluation suite runner for JUGNU.

Defines lightweight JSONL evaluation test cases (prompt, expected_keywords,
forbidden_patterns, max_latency_ms), runs them against any local Ollama model
via ``core.chat()`` or an injected mock backend, and generates pass/fail
summaries plus baseline score delta reports.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import core

BackendCallable = Callable[
    [str, Optional[str], Optional[str]],
    Union[str, core.ChatResult],
]

DEFAULT_SUITE_PATH = "eval_cases.jsonl"
DEFAULT_TIMEOUT = 120


@dataclass
class EvalCase:
    """A single evaluation test case loaded from JSONL or constructed in Python."""

    prompt: str
    id: str = ""
    expected_keywords: List[str] = field(default_factory=list)
    forbidden_patterns: List[str] = field(default_factory=list)
    max_latency_ms: Optional[float] = None
    system_prompt: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    case_sensitive: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("EvalCase 'prompt' must be a non-empty string.")
        self.prompt = self.prompt.strip()
        if not self.id:
            self.id = f"case_{uuid.uuid4().hex[:6]}"
        self.id = str(self.id).strip()

        if not isinstance(self.expected_keywords, list) or not all(
            isinstance(k, str) for k in self.expected_keywords
        ):
            raise ValueError(f"EvalCase '{self.id}': 'expected_keywords' must be a list of strings.")
        self.expected_keywords = [k for k in self.expected_keywords if k.strip()]

        if not isinstance(self.forbidden_patterns, list) or not all(
            isinstance(p, str) for p in self.forbidden_patterns
        ):
            raise ValueError(f"EvalCase '{self.id}': 'forbidden_patterns' must be a list of strings.")
        for pattern in self.forbidden_patterns:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(
                    f"EvalCase '{self.id}': invalid regex in 'forbidden_patterns': '{pattern}' ({exc})"
                ) from exc

        if self.max_latency_ms is not None:
            if isinstance(self.max_latency_ms, bool) or not isinstance(self.max_latency_ms, (int, float)):
                raise ValueError(f"EvalCase '{self.id}': 'max_latency_ms' must be a number or null.")
            if self.max_latency_ms < 0:
                raise ValueError(f"EvalCase '{self.id}': 'max_latency_ms' must be >= 0.")
            self.max_latency_ms = float(self.max_latency_ms)

        if self.system_prompt is not None and not isinstance(self.system_prompt, str):
            raise ValueError(f"EvalCase '{self.id}': 'system_prompt' must be a string or null.")

        if not isinstance(self.tags, list) or not all(isinstance(t, str) for t in self.tags):
            raise ValueError(f"EvalCase '{self.id}': 'tags' must be a list of strings.")

        self.case_sensitive = bool(self.case_sensitive)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any], default_id: str = "") -> EvalCase:
        if not isinstance(data, dict):
            raise ValueError("Each eval test case must be a JSON object.")
        return cls(
            id=str(data.get("id") or default_id or "").strip(),
            prompt=data.get("prompt", ""),
            expected_keywords=[] if data.get("expected_keywords") is None else data.get("expected_keywords"),
            forbidden_patterns=[] if data.get("forbidden_patterns") is None else data.get("forbidden_patterns"),
            max_latency_ms=data.get("max_latency_ms"),
            system_prompt=data.get("system_prompt"),
            tags=[] if data.get("tags") is None else data.get("tags"),
            case_sensitive=data.get("case_sensitive", False),
        )


@dataclass
class CaseResult:
    """Evaluation outcome for a single test case."""

    case_id: str
    prompt: str
    passed: bool
    score: float
    response: str
    latency_ms: float
    matched_keywords: List[str] = field(default_factory=list)
    missing_keywords: List[str] = field(default_factory=list)
    triggered_forbidden: List[str] = field(default_factory=list)
    latency_exceeded: bool = False
    error: Optional[str] = None
    checks: Dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CaseResult:
        return cls(
            case_id=str(data["case_id"]),
            prompt=str(data.get("prompt", "")),
            passed=bool(data["passed"]),
            score=float(data["score"]),
            response=str(data.get("response", "")),
            latency_ms=float(data.get("latency_ms", 0.0)),
            matched_keywords=list(data.get("matched_keywords", [])),
            missing_keywords=list(data.get("missing_keywords", [])),
            triggered_forbidden=list(data.get("triggered_forbidden", [])),
            latency_exceeded=bool(data.get("latency_exceeded", False)),
            error=data.get("error"),
            checks=dict(data.get("checks", {})),
        )


@dataclass
class EvalReport:
    """Aggregate report produced by running an evaluation suite."""

    model: str
    suite_name: str
    timestamp: str
    total: int
    passed: int
    failed: int
    pass_rate: float
    avg_score: float
    avg_latency_ms: float
    results: List[CaseResult] = field(default_factory=list)
    system_prompt: Optional[str] = None
    persona: Optional[str] = None
    baseline_delta: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "suite_name": self.suite_name,
            "timestamp": self.timestamp,
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "pass_rate": self.pass_rate,
            "avg_score": self.avg_score,
            "avg_latency_ms": self.avg_latency_ms,
            "system_prompt": self.system_prompt,
            "persona": self.persona,
            "baseline_delta": self.baseline_delta,
            "results": [r.to_dict() for r in self.results],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> EvalReport:
        if not isinstance(data, dict):
            raise ValueError("Eval report JSON must be an object.")
        results = [CaseResult.from_dict(item) for item in data.get("results", [])]
        return cls(
            model=str(data.get("model", "")),
            suite_name=str(data.get("suite_name", "default")),
            timestamp=str(data.get("timestamp", "")),
            total=int(data.get("total", len(results))),
            passed=int(data.get("passed", sum(1 for r in results if r.passed))),
            failed=int(data.get("failed", sum(1 for r in results if not r.passed))),
            pass_rate=float(data.get("pass_rate", 0.0)),
            avg_score=float(data.get("avg_score", 0.0)),
            avg_latency_ms=float(data.get("avg_latency_ms", 0.0)),
            results=results,
            system_prompt=data.get("system_prompt"),
            persona=data.get("persona"),
            baseline_delta=data.get("baseline_delta"),
        )

    def save_json(self, path: Union[str, Path]) -> Path:
        """Atomically persist report JSON to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f"{target.name}.tmp.{uuid.uuid4().hex[:6]}")
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise
        return target

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> EvalReport:
        """Load a previously saved evaluation report from JSON."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

    def format_summary(self) -> str:
        """Format a concise human-readable pass/fail summary and optional delta report."""
        lines = [
            f"=== Eval Report: {self.suite_name} ===",
            f"Model:      {self.model}",
            f"Timestamp:  {self.timestamp}",
            f"Results:    {self.passed}/{self.total} passed ({self.pass_rate:.1f}%), {self.failed} failed",
            f"Avg Score:  {self.avg_score:.4f}",
            f"Avg Time:   {self.avg_latency_ms:.1f} ms",
        ]
        if self.persona:
            lines.insert(2, f"Persona:    {self.persona}")

        if self.results:
            lines.append("")
            lines.append("Cases:")
            for r in self.results:
                status = "PASS" if r.passed else "FAIL"
                lines.append(f"  [{status}] {r.case_id} | score={r.score:.2f} | {r.latency_ms:.1f} ms")
                if not r.passed:
                    reasons: List[str] = []
                    if r.error:
                        reasons.append(f"error={r.error}")
                    if r.missing_keywords:
                        reasons.append(f"missing={r.missing_keywords}")
                    if r.triggered_forbidden:
                        reasons.append(f"forbidden={r.triggered_forbidden}")
                    if r.latency_exceeded:
                        reasons.append("latency exceeded")
                    if reasons:
                        lines.append(f"         -> {', '.join(reasons)}")

        if self.baseline_delta is not None:
            lines.append("")
            lines.append(format_comparison(self.baseline_delta))

        return "\n".join(lines)


DEFAULT_EVAL_CASES: List[EvalCase] = [
    EvalCase(
        id="math_basic",
        prompt="What is 12 * 8? Reply with just the number and a short sentence.",
        expected_keywords=["96"],
        forbidden_patterns=[r"\b95\b", r"\b97\b"],
        max_latency_ms=15000,
        tags=["reasoning", "math"],
    ),
    EvalCase(
        id="capital_france",
        prompt="What is the capital of France?",
        expected_keywords=["Paris"],
        forbidden_patterns=[r"\bLondon\b", r"\bBerlin\b"],
        max_latency_ms=15000,
        tags=["factual"],
    ),
    EvalCase(
        id="format_bullets",
        prompt="List exactly 3 primary colors as bullet points starting with '- '.",
        expected_keywords=["- ", "red", "blue"],
        forbidden_patterns=[],
        max_latency_ms=15000,
        tags=["formatting"],
    ),
    EvalCase(
        id="english_only",
        prompt="Explain in one simple sentence what Python is used for.",
        expected_keywords=["programming"],
        forbidden_patterns=[r"```", r"[\u0900-\u097F]"],
        max_latency_ms=15000,
        tags=["language", "conciseness"],
    ),
]


def load_eval_cases(path: Union[str, Path]) -> List[EvalCase]:
    """Load evaluation test cases from a JSONL file.

    Blank lines and lines starting with ``#`` are ignored.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Eval suite file not found: {file_path}")

    cases: List[EvalCase] = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of '{file_path}': {exc}") from exc
            try:
                case = EvalCase.from_dict(data, default_id=f"case_{line_no:03d}")
            except ValueError as exc:
                raise ValueError(f"Invalid eval case on line {line_no} of '{file_path}': {exc}") from exc
            cases.append(case)
    return cases


def save_eval_cases(cases: Sequence[EvalCase], path: Union[str, Path]) -> Path:
    """Save evaluation test cases to a JSONL file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        for case in cases:
            f.write(json.dumps(case.to_dict(), ensure_ascii=False) + "\n")
    return target


def create_sample_suite(path: Union[str, Path] = DEFAULT_SUITE_PATH) -> Path:
    """Write built-in starter JSONL test cases to *path*."""
    return save_eval_cases(DEFAULT_EVAL_CASES, path)


def evaluate_case(
    case: EvalCase,
    response: str,
    latency_ms: float,
    error: Optional[str] = None,
) -> CaseResult:
    """Score a single model response against an :class:`EvalCase`."""
    latency_ms = round(max(0.0, float(latency_ms)), 2)

    if error:
        return CaseResult(
            case_id=case.id,
            prompt=case.prompt,
            passed=False,
            score=0.0,
            response=response or "",
            latency_ms=latency_ms,
            error=str(error),
            checks={"backend": False},
        )

    text = response if isinstance(response, str) else str(response)
    haystack = text if case.case_sensitive else text.lower()
    re_flags = 0 if case.case_sensitive else re.IGNORECASE

    check_scores: List[float] = []
    checks: Dict[str, bool] = {"backend": True}

    matched_keywords: List[str] = []
    missing_keywords: List[str] = []
    if case.expected_keywords:
        for kw in case.expected_keywords:
            needle = kw if case.case_sensitive else kw.lower()
            if needle in haystack:
                matched_keywords.append(kw)
            else:
                missing_keywords.append(kw)
        kw_ok = len(missing_keywords) == 0
        checks["keywords"] = kw_ok
        check_scores.append(len(matched_keywords) / len(case.expected_keywords))

    triggered_forbidden: List[str] = []
    if case.forbidden_patterns:
        for pattern in case.forbidden_patterns:
            if re.search(pattern, text, flags=re_flags):
                triggered_forbidden.append(pattern)
        forb_ok = len(triggered_forbidden) == 0
        checks["forbidden"] = forb_ok
        check_scores.append(1.0 if forb_ok else 0.0)

    latency_exceeded = False
    if case.max_latency_ms is not None:
        latency_exceeded = latency_ms > case.max_latency_ms
        checks["latency"] = not latency_exceeded
        check_scores.append(1.0 if not latency_exceeded else 0.0)

    score = round(sum(check_scores) / len(check_scores), 4) if check_scores else 1.0
    passed = all(checks.values())

    return CaseResult(
        case_id=case.id,
        prompt=case.prompt,
        passed=passed,
        score=score,
        response=text,
        latency_ms=latency_ms,
        matched_keywords=matched_keywords,
        missing_keywords=missing_keywords,
        triggered_forbidden=triggered_forbidden,
        latency_exceeded=latency_exceeded,
        checks=checks,
    )


def compare_reports(current: EvalReport, baseline: EvalReport) -> Dict[str, Any]:
    """Compare *current* against *baseline* and compute pass/fail & score deltas."""
    baseline_map = {r.case_id: r for r in baseline.results}
    current_map = {r.case_id: r for r in current.results}

    regressed: List[Dict[str, Any]] = []
    improved: List[Dict[str, Any]] = []
    case_deltas: List[Dict[str, Any]] = []
    unchanged_count = 0

    for case_id in current_map:
        if case_id not in baseline_map:
            continue
        b = baseline_map[case_id]
        c = current_map[case_id]
        delta = round(c.score - b.score, 4)
        status_change = "unchanged"
        if (b.passed and not c.passed) or delta < 0:
            status_change = "regressed"
            regressed.append(
                {
                    "case_id": case_id,
                    "baseline_passed": b.passed,
                    "current_passed": c.passed,
                    "baseline_score": b.score,
                    "current_score": c.score,
                    "score_delta": delta,
                }
            )
        elif (not b.passed and c.passed) or delta > 0:
            status_change = "improved"
            improved.append(
                {
                    "case_id": case_id,
                    "baseline_passed": b.passed,
                    "current_passed": c.passed,
                    "baseline_score": b.score,
                    "current_score": c.score,
                    "score_delta": delta,
                }
            )
        else:
            unchanged_count += 1

        case_deltas.append(
            {
                "case_id": case_id,
                "status": status_change,
                "baseline_score": b.score,
                "current_score": c.score,
                "score_delta": delta,
                "latency_delta_ms": round(c.latency_ms - b.latency_ms, 2),
            }
        )

    avg_score_delta = round(current.avg_score - baseline.avg_score, 4)
    return {
        "baseline_model": baseline.model,
        "current_model": current.model,
        "baseline_timestamp": baseline.timestamp,
        "pass_rate_delta": round(current.pass_rate - baseline.pass_rate, 2),
        "avg_score_delta": avg_score_delta,
        "avg_latency_ms_delta": round(current.avg_latency_ms - baseline.avg_latency_ms, 2),
        "passed_delta": current.passed - baseline.passed,
        "regressed_cases": regressed,
        "improved_cases": improved,
        "unchanged_count": unchanged_count,
        "new_cases": [cid for cid in current_map if cid not in baseline_map],
        "removed_cases": [cid for cid in baseline_map if cid not in current_map],
        "case_deltas": case_deltas,
        "has_regression": bool(regressed) or avg_score_delta < 0,
    }


def format_comparison(delta: Dict[str, Any]) -> str:
    """Format a score delta dict returned by :func:`compare_reports`."""
    sign_score = "+" if delta["avg_score_delta"] >= 0 else ""
    sign_rate = "+" if delta["pass_rate_delta"] >= 0 else ""
    sign_lat = "+" if delta["avg_latency_ms_delta"] >= 0 else ""
    verdict = "REGRESSION DETECTED" if delta["has_regression"] else "NO REGRESSION"
    lines = [
        f"Delta vs Baseline ({delta['baseline_model']} -> {delta['current_model']}): {verdict}",
        f"  Pass Rate:  {sign_rate}{delta['pass_rate_delta']:.1f}% ({delta['passed_delta']:+d} passed)",
        f"  Avg Score:  {sign_score}{delta['avg_score_delta']:.4f}",
        f"  Avg Time:   {sign_lat}{delta['avg_latency_ms_delta']:.1f} ms",
    ]
    if delta["regressed_cases"]:
        lines.append("  Regressed:")
        for item in delta["regressed_cases"]:
            lines.append(
                f"    - {item['case_id']}: {item['baseline_score']:.2f} -> {item['current_score']:.2f} ({item['score_delta']:+.2f})"
            )
    if delta["improved_cases"]:
        lines.append("  Improved:")
        for item in delta["improved_cases"]:
            lines.append(
                f"    - {item['case_id']}: {item['baseline_score']:.2f} -> {item['current_score']:.2f} ({item['score_delta']:+.2f})"
            )
    if delta.get("new_cases"):
        lines.append(f"  New cases:     {', '.join(delta['new_cases'])}")
    if delta.get("removed_cases"):
        lines.append(f"  Removed cases: {', '.join(delta['removed_cases'])}")
    return "\n".join(lines)


def _default_ollama_backend(
    prompt: str,
    model: Optional[str],
    system_prompt: Optional[str],
    *,
    timeout: int = DEFAULT_TIMEOUT,
    options: Optional[Dict[str, Any]] = None,
) -> core.ChatResult:
    sys_msg = system_prompt if system_prompt is not None else "You are a helpful assistant."
    messages = core.build_messages(sys_msg, [{"role": "user", "content": prompt}])
    return core.chat(messages, model=model, timeout=timeout, options=options)


def run_eval_suite(
    cases: Sequence[EvalCase],
    *,
    model: Optional[str] = None,
    system_prompt: Optional[str] = None,
    persona: Optional[str] = None,
    suite_name: str = "default",
    backend: Optional[BackendCallable] = None,
    baseline: Optional[Union[EvalReport, str, Path]] = None,
    timeout: int = DEFAULT_TIMEOUT,
    options: Optional[Dict[str, Any]] = None,
    save_report_path: Optional[Union[str, Path]] = None,
) -> EvalReport:
    """Execute *cases* against a local model (via ``core.chat()``) or *backend*.

    If *baseline* is provided (an :class:`EvalReport` or JSON report path),
    the returned report includes ``baseline_delta``.
    """
    active_model = (model or "").strip() or core.MODEL
    results: List[CaseResult] = []

    for case in cases:
        effective_sys = case.system_prompt if case.system_prompt is not None else system_prompt
        start = time.perf_counter()
        response_text = ""
        error_text: Optional[str] = None

        try:
            if backend is not None:
                raw = backend(case.prompt, active_model, effective_sys)
            else:
                raw = _default_ollama_backend(
                    case.prompt,
                    active_model,
                    effective_sys,
                    timeout=timeout,
                    options=options,
                )

            if isinstance(raw, core.ChatResult):
                if raw.ok:
                    response_text = raw.answer
                else:
                    error_text = f"{raw.error}: {raw.detail}" if raw.detail else str(raw.error)
            elif isinstance(raw, str):
                response_text = raw
            else:
                error_text = f"Unsupported backend return type: {type(raw).__name__}"
        except Exception as exc:
            error_text = str(exc) or type(exc).__name__

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        results.append(evaluate_case(case, response_text, elapsed_ms, error=error_text))

    total = len(results)
    passed = sum(1 for r in results if r.passed)
    failed = total - passed
    pass_rate = round((passed / total) * 100.0, 2) if total else 0.0
    avg_score = round(sum(r.score for r in results) / total, 4) if total else 0.0
    avg_latency_ms = round(sum(r.latency_ms for r in results) / total, 2) if total else 0.0

    report = EvalReport(
        model=active_model,
        suite_name=suite_name,
        timestamp=datetime.now().isoformat(timespec="seconds"),
        total=total,
        passed=passed,
        failed=failed,
        pass_rate=pass_rate,
        avg_score=avg_score,
        avg_latency_ms=avg_latency_ms,
        results=results,
        system_prompt=system_prompt,
        persona=persona,
    )

    if baseline is not None:
        baseline_report = (
            baseline if isinstance(baseline, EvalReport) else EvalReport.load_json(baseline)
        )
        report.baseline_delta = compare_reports(report, baseline_report)

    if save_report_path is not None:
        report.save_json(save_report_path)

    return report
