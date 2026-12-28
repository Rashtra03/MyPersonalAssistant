"""Local anonymized token & inference-time daily budget tracker for JUGNU.

Logs privacy-preserving per-request inference metrics (timestamp, model,
prompt_tokens, completion_tokens, duration_ms) in ``usage_stats.json`` with
NO prompt or reply text stored. Supports daily/weekly summaries, per-model
breakdowns, and configurable daily soft-limit alerts.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

USAGE_FILE = "usage_stats.json"
DEFAULT_DAILY_TOKEN_LIMIT = 50000
DEFAULT_DAILY_PROMPT_LIMIT = 100
DEFAULT_DAILY_DURATION_MS_LIMIT = 600_000.0  # 10 minutes of compute time


def estimate_tokens(text: str) -> int:
    """Estimate token count offline using a lightweight ~4 chars/token heuristic."""
    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, round(len(cleaned) / 4))


def _parse_record_date(ts: str) -> Optional[date]:
    if not isinstance(ts, str) or not ts.strip():
        return None
    try:
        return datetime.fromisoformat(ts.strip().replace("Z", "+00:00")).date()
    except ValueError:
        return None


@dataclass
class UsageRecord:
    """Anonymized telemetry record for a single local inference call."""

    timestamp: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    duration_ms: float

    def __post_init__(self) -> None:
        self.model = str(self.model or "unknown").strip() or "unknown"
        self.prompt_tokens = max(0, int(self.prompt_tokens))
        self.completion_tokens = max(0, int(self.completion_tokens))
        self.duration_ms = round(max(0.0, float(self.duration_ms)), 2)
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat(timespec="seconds")

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "duration_ms": self.duration_ms,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> UsageRecord:
        if not isinstance(data, dict):
            raise ValueError("Usage record must be a JSON object.")
        return cls(
            timestamp=str(data.get("timestamp") or datetime.now().isoformat(timespec="seconds")),
            model=str(data.get("model") or "unknown"),
            prompt_tokens=int(data.get("prompt_tokens", 0)),
            completion_tokens=int(data.get("completion_tokens", 0)),
            duration_ms=float(data.get("duration_ms", 0.0)),
        )


@dataclass
class BudgetConfig:
    """Configurable daily soft limits and warning threshold ratio."""

    daily_token_limit: Optional[int] = DEFAULT_DAILY_TOKEN_LIMIT
    daily_prompt_limit: Optional[int] = DEFAULT_DAILY_PROMPT_LIMIT
    daily_duration_ms_limit: Optional[float] = DEFAULT_DAILY_DURATION_MS_LIMIT
    warning_ratio: float = 0.8

    def __post_init__(self) -> None:
        if self.daily_token_limit is not None:
            val = int(self.daily_token_limit)
            self.daily_token_limit = val if val > 0 else None
        if self.daily_prompt_limit is not None:
            val = int(self.daily_prompt_limit)
            self.daily_prompt_limit = val if val > 0 else None
        if self.daily_duration_ms_limit is not None:
            val = float(self.daily_duration_ms_limit)
            self.daily_duration_ms_limit = val if val > 0 else None
        self.warning_ratio = min(1.0, max(0.1, float(self.warning_ratio)))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> BudgetConfig:
        if not isinstance(data, dict):
            return cls()
        return cls(
            daily_token_limit=data.get("daily_token_limit", DEFAULT_DAILY_TOKEN_LIMIT),
            daily_prompt_limit=data.get("daily_prompt_limit", DEFAULT_DAILY_PROMPT_LIMIT),
            daily_duration_ms_limit=data.get("daily_duration_ms_limit", DEFAULT_DAILY_DURATION_MS_LIMIT),
            warning_ratio=data.get("warning_ratio", 0.8),
        )


class UsageTracker:
    """Thread-safe anonymized inference usage log and daily budget monitor."""

    def __init__(
        self,
        filepath: Union[str, Path] = USAGE_FILE,
        budget: Optional[BudgetConfig] = None,
    ):
        self.filepath = Path(filepath)
        self._lock = threading.Lock()
        self.budget: BudgetConfig = budget if budget is not None else BudgetConfig()
        self._explicit_budget = budget is not None
        self._records: List[UsageRecord] = []
        self.load()

    def load(self) -> List[UsageRecord]:
        """Load persisted metrics and budget config from disk."""
        with self._lock:
            self._records.clear()
            if not self.filepath.exists():
                return []
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, json.JSONDecodeError):
                return []

            raw_records: Any = []
            if isinstance(data, dict):
                if not self._explicit_budget and isinstance(data.get("budget"), dict):
                    self.budget = BudgetConfig.from_dict(data["budget"])
                raw_records = data.get("records", [])
            elif isinstance(data, list):
                raw_records = data

            if isinstance(raw_records, list):
                for item in raw_records:
                    if isinstance(item, dict):
                        try:
                            self._records.append(UsageRecord.from_dict(item))
                        except (ValueError, TypeError):
                            continue
            return list(self._records)

    def save(self) -> None:
        """Atomically persist usage metrics and budget configuration to disk."""
        with self._lock:
            self.filepath.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "budget": self.budget.to_dict(),
                "records": [r.to_dict() for r in self._records],
            }
            tmp_path = self.filepath.with_name(f"{self.filepath.name}.tmp.{uuid.uuid4().hex[:6]}")
            try:
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2, ensure_ascii=False)
                os.replace(tmp_path, self.filepath)
            except Exception:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                raise

    def record(
        self,
        model: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        duration_ms: float = 0.0,
        timestamp: Optional[str] = None,
    ) -> Tuple[UsageRecord, List[Dict[str, Any]]]:
        """Append an anonymized inference record and return ``(record, alerts)``."""
        entry = UsageRecord(
            timestamp=timestamp or datetime.now().isoformat(timespec="seconds"),
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            duration_ms=duration_ms,
        )
        with self._lock:
            self._records.append(entry)
        self.save()
        rec_date = _parse_record_date(entry.timestamp)
        return entry, self.check_alerts(ref_date=rec_date)

    def record_metrics(
        self,
        metrics: Any,
        fallback_model: str = "unknown",
        timestamp: Optional[str] = None,
    ) -> Tuple[UsageRecord, List[Dict[str, Any]]]:
        """Record an ``analytics.InferenceMetrics`` instance."""
        model = getattr(metrics, "model", "") or fallback_model
        prompt_tokens = int(getattr(metrics, "prompt_eval_count", 0) or 0)
        completion_tokens = int(getattr(metrics, "eval_count", 0) or 0)
        total_ns = int(getattr(metrics, "total_duration_ns", 0) or 0)
        duration_ms = total_ns / 1e6 if total_ns > 0 else 0.0
        return self.record(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            duration_ms=duration_ms,
            timestamp=timestamp,
        )

    def set_budget(
        self,
        *,
        daily_token_limit: Any = ...,
        daily_prompt_limit: Any = ...,
        daily_duration_ms_limit: Any = ...,
        warning_ratio: Any = ...,
    ) -> BudgetConfig:
        """Update daily soft-limit settings and persist to disk."""
        with self._lock:
            tok = self.budget.daily_token_limit if daily_token_limit is ... else daily_token_limit
            prm = self.budget.daily_prompt_limit if daily_prompt_limit is ... else daily_prompt_limit
            dur = self.budget.daily_duration_ms_limit if daily_duration_ms_limit is ... else daily_duration_ms_limit
            rat = self.budget.warning_ratio if warning_ratio is ... else warning_ratio
            self.budget = BudgetConfig(
                daily_token_limit=tok,
                daily_prompt_limit=prm,
                daily_duration_ms_limit=dur,
                warning_ratio=rat,
            )
            self._explicit_budget = True
        self.save()
        return self.budget

    def records(self) -> List[UsageRecord]:
        with self._lock:
            return list(self._records)

    def summarize(self, days: int = 1, ref_date: Optional[date] = None) -> Dict[str, Any]:
        """Summarize usage over the last *days* calendar days ending on *ref_date*."""
        span = max(1, int(days))
        end_day = ref_date or date.today()
        start_day = end_day - timedelta(days=span - 1)

        with self._lock:
            snapshot = list(self._records)
            budget = self.budget

        prompts = 0
        prompt_tokens = 0
        completion_tokens = 0
        total_duration_ms = 0.0
        by_model: Dict[str, Dict[str, Any]] = {}

        for rec in snapshot:
            rec_day = _parse_record_date(rec.timestamp)
            if rec_day is None or rec_day < start_day or rec_day > end_day:
                continue
            prompts += 1
            prompt_tokens += rec.prompt_tokens
            completion_tokens += rec.completion_tokens
            total_duration_ms += rec.duration_ms
            bucket = by_model.setdefault(
                rec.model,
                {
                    "prompts": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "duration_ms": 0.0,
                },
            )
            bucket["prompts"] += 1
            bucket["prompt_tokens"] += rec.prompt_tokens
            bucket["completion_tokens"] += rec.completion_tokens
            bucket["total_tokens"] += rec.total_tokens
            bucket["duration_ms"] = round(bucket["duration_ms"] + rec.duration_ms, 2)

        sorted_models = dict(
            sorted(by_model.items(), key=lambda kv: kv[1]["total_tokens"], reverse=True)
        )
        total_tokens = prompt_tokens + completion_tokens
        avg_duration_ms = round(total_duration_ms / prompts, 2) if prompts else 0.0
        alerts = (
            self._evaluate_alerts(prompts, total_tokens, total_duration_ms, budget)
            if span == 1
            else []
        )

        return {
            "days": span,
            "start_date": start_day.isoformat(),
            "end_date": end_day.isoformat(),
            "prompts": prompts,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "total_duration_ms": round(total_duration_ms, 2),
            "avg_duration_ms": avg_duration_ms,
            "by_model": sorted_models,
            "alerts": alerts,
        }

    @staticmethod
    def _evaluate_alerts(
        prompts: int,
        total_tokens: int,
        total_duration_ms: float,
        budget: BudgetConfig,
    ) -> List[Dict[str, Any]]:
        alerts: List[Dict[str, Any]] = []
        checks = [
            ("tokens", total_tokens, budget.daily_token_limit, "tokens"),
            ("prompts", prompts, budget.daily_prompt_limit, "prompts"),
            ("duration_ms", total_duration_ms, budget.daily_duration_ms_limit, "ms"),
        ]
        for metric, current, limit, unit in checks:
            if not limit or limit <= 0:
                continue
            ratio = current / limit
            if ratio >= 1.0:
                level = "exceeded"
                label = "Daily limit reached"
            elif ratio >= budget.warning_ratio:
                level = "warning"
                label = "Approaching daily limit"
            else:
                continue
            alerts.append(
                {
                    "metric": metric,
                    "level": level,
                    "current": round(current, 2) if isinstance(current, float) else current,
                    "limit": limit,
                    "ratio": round(ratio, 3),
                    "message": f"{label} ({metric}): {current:.0f}/{limit:.0f} {unit} ({ratio * 100:.0f}%)",
                }
            )
        return alerts

    def check_alerts(self, ref_date: Optional[date] = None) -> List[Dict[str, Any]]:
        """Evaluate daily soft-limit alerts for *ref_date* (defaults to today)."""
        return self.summarize(days=1, ref_date=ref_date)["alerts"]

    def format_summary(self, days: int = 1, ref_date: Optional[date] = None) -> str:
        """Format a compact human-readable daily/weekly usage summary."""
        s = self.summarize(days=days, ref_date=ref_date)
        heading = "Today" if s["days"] == 1 else f"Last {s['days']} days ({s['start_date']} to {s['end_date']})"
        secs = s["total_duration_ms"] / 1000.0
        lines = [
            f"=== Usage Budget Summary ({heading}) ===",
            f"Prompts:       {s['prompts']}",
            f"Tokens:        {s['total_tokens']} (in: {s['prompt_tokens']}, out: {s['completion_tokens']})",
            f"Compute Time:  {secs:.2f}s (avg {s['avg_duration_ms']:.1f} ms/prompt)",
        ]
        if s["by_model"]:
            lines.append("By Model:")
            for model, stats in s["by_model"].items():
                m_secs = stats["duration_ms"] / 1000.0
                lines.append(
                    f"  - {model}: {stats['prompts']} prompts, {stats['total_tokens']} tokens, {m_secs:.2f}s"
                )
        if s["alerts"]:
            lines.append("Alerts:")
            for alert in s["alerts"]:
                prefix = "[!]" if alert["level"] == "exceeded" else "[~]"
                lines.append(f"  {prefix} {alert['message']}")
        return "\n".join(lines)

    def clear(self) -> int:
        """Remove all recorded usage entries (keeps budget config)."""
        with self._lock:
            removed = len(self._records)
            self._records.clear()
        if removed:
            self.save()
        return removed
