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


# ---------------- OBSERVABILITY DASHBOARD & EXPORT HELPERS ----------------

import csv as _csv
import math as _math

EXPORT_COLUMNS = (
    "timestamp",
    "model",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "duration_ms",
    "cost_usd",
)


def _rec_get(rec: Union[UsageRecord, Dict[str, Any]], key: str, default: Any = None) -> Any:
    return rec.get(key, default) if isinstance(rec, dict) else getattr(rec, key, default)


def _to_date(val: Union[date, str, None]) -> Optional[date]:
    if val is None or isinstance(val, date):
        return val
    return _parse_record_date(str(val))


def filter_by_date_range(
    records: List[Union[UsageRecord, Dict[str, Any]]],
    start: Union[date, str, None] = None,
    end: Union[date, str, None] = None,
) -> List[Union[UsageRecord, Dict[str, Any]]]:
    """Filter usage records inclusively by start/end date (date or YYYY-MM-DD)."""
    s_dt, e_dt = _to_date(start), _to_date(end)
    out = []
    for r in records:
        d = _parse_record_date(str(_rec_get(r, "timestamp", "")))
        if d is None:
            continue
        if s_dt and d < s_dt:
            continue
        if e_dt and d > e_dt:
            continue
        out.append(r)
    return out


def latency_percentiles(records: List[Union[UsageRecord, Dict[str, Any]]]) -> Dict[str, float]:
    """Return p50 and p95 latency in milliseconds (0.0 when empty)."""
    vals = sorted(float(_rec_get(r, "duration_ms", 0.0) or 0.0) for r in records)
    if not vals:
        return {"p50": 0.0, "p95": 0.0}

    def _pct(p: float) -> float:
        idx = min(len(vals) - 1, max(0, _math.ceil(p * len(vals)) - 1))
        return round(vals[idx], 2)

    return {"p50": _pct(0.50), "p95": _pct(0.95)}


def estimate_record_cost(
    rec: Union[UsageRecord, Dict[str, Any]],
    price_table: Optional[Dict[str, Any]] = None,
) -> Optional[float]:
    """Return USD cost only when BOTH token usage and model rate are known; else None."""
    if not price_table:
        return None
    model = str(_rec_get(rec, "model", "") or "")
    if model not in price_table:
        return None
    pt = _rec_get(rec, "prompt_tokens")
    ct = _rec_get(rec, "completion_tokens")
    if pt is None or ct is None:
        return None
    rate = price_table[model]
    if isinstance(rate, dict):
        if "input" not in rate or "output" not in rate or rate["input"] is None or rate["output"] is None:
            return None
        cost = (float(pt) * float(rate["input"]) + float(ct) * float(rate["output"])) / 1_000_000.0
    elif isinstance(rate, (int, float)):
        cost = (float(pt) + float(ct)) * float(rate) / 1_000_000.0
    else:
        return None
    return round(cost, 8)


def _aggregate_group(
    records: List[Union[UsageRecord, Dict[str, Any]]],
    key_fn,
    price_table: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    buckets: Dict[str, List[Union[UsageRecord, Dict[str, Any]]]] = {}
    for r in records:
        buckets.setdefault(key_fn(r), []).append(r)
    out: Dict[str, Dict[str, Any]] = {}
    for k in sorted(buckets):
        grp = buckets[k]
        pt_sum = sum(int(_rec_get(r, "prompt_tokens") or 0) for r in grp)
        ct_sum = sum(int(_rec_get(r, "completion_tokens") or 0) for r in grp)
        dur_sum = sum(float(_rec_get(r, "duration_ms") or 0.0) for r in grp)
        pct = latency_percentiles(grp)
        costs = [c for c in (estimate_record_cost(r, price_table) for r in grp) if c is not None]
        out[k] = {
            "prompts": len(grp),
            "prompt_tokens": pt_sum,
            "completion_tokens": ct_sum,
            "total_tokens": pt_sum + ct_sum,
            "avg_duration_ms": round(dur_sum / len(grp), 2),
            "p50_ms": pct["p50"],
            "p95_ms": pct["p95"],
            "measured_cost_usd": round(sum(costs), 8) if costs else None,
        }
    return out


def summarize_by_model(
    records: List[Union[UsageRecord, Dict[str, Any]]],
    price_table: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    return _aggregate_group(records, lambda r: str(_rec_get(r, "model", "unknown") or "unknown"), price_table)


def summarize_by_day(
    records: List[Union[UsageRecord, Dict[str, Any]]],
    price_table: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    def _day(r):
        d = _parse_record_date(str(_rec_get(r, "timestamp", "")))
        return d.isoformat() if d else "unknown"

    return _aggregate_group(records, _day, price_table)


def build_export_rows(
    records: List[Union[UsageRecord, Dict[str, Any]]],
    price_table: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Optional[float]]:
    """Build deterministic per-request export rows plus measured_cost_subtotal."""
    rows: List[Dict[str, Any]] = []
    measured: List[float] = []
    for r in records:
        pt = _rec_get(r, "prompt_tokens")
        ct = _rec_get(r, "completion_tokens")
        total = (int(pt) + int(ct)) if (pt is not None and ct is not None) else None
        cost = estimate_record_cost(r, price_table)
        if cost is not None:
            measured.append(cost)
        dur = _rec_get(r, "duration_ms")
        rows.append({
            "timestamp": str(_rec_get(r, "timestamp", "")),
            "model": str(_rec_get(r, "model", "unknown") or "unknown"),
            "prompt_tokens": int(pt) if pt is not None else None,
            "completion_tokens": int(ct) if ct is not None else None,
            "total_tokens": total,
            "duration_ms": float(dur) if dur is not None else None,
            "cost_usd": cost,
        })
    subtotal = round(sum(measured), 8) if measured else None
    return rows, subtotal


def export_usage(
    records: List[Union[UsageRecord, Dict[str, Any]]],
    out_path: str,
    price_table: Optional[Dict[str, Any]] = None,
    fmt: Optional[str] = None,
) -> str:
    """Atomically export one row per request + measured cost subtotal (CSV or JSON)."""
    kind = (fmt or os.path.splitext(out_path)[1].lstrip(".") or "json").lower()
    rows, subtotal = build_export_rows(records, price_table=price_table)

    abs_path = os.path.abspath(out_path)
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{abs_path}.tmp"

    if kind == "json":
        payload = {"measured_cost_subtotal": subtotal, "count": len(rows), "rows": rows}
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
    elif kind == "csv":
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            writer = _csv.DictWriter(f, fieldnames=list(EXPORT_COLUMNS), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: ("" if row[k] is None else row[k]) for k in EXPORT_COLUMNS})
            writer.writerow({
                "timestamp": "",
                "model": "MEASURED_COST_SUBTOTAL",
                "prompt_tokens": "",
                "completion_tokens": "",
                "total_tokens": "",
                "duration_ms": "",
                "cost_usd": "" if subtotal is None else subtotal,
            })
    else:
        raise ValueError(f"Unsupported export format '{kind}'. Use csv or json.")

    os.replace(tmp, abs_path)
    return abs_path


def format_stats_report(
    records: List[Union[UsageRecord, Dict[str, Any]]],
    period: str = "week",
    price_table: Optional[Dict[str, Any]] = None,
) -> str:
    """Render concise dashboard summary with clear empty-state handling."""
    if not records:
        return f"No usage metrics recorded for period '{period}'."
    pct = latency_percentiles(records)
    by_model = summarize_by_model(records, price_table=price_table)
    total_tok = sum(v["total_tokens"] for v in by_model.values())
    lines = [
        f"Usage Dashboard ({period}): {len(records)} request(s), {total_tok} tokens, "
        f"p50={pct['p50']}ms, p95={pct['p95']}ms",
        "By Model:",
    ]
    for m, s in by_model.items():
        cost_txt = "n/a" if s["measured_cost_usd"] is None else f"${s['measured_cost_usd']:.6f}"
        lines.append(f"  - {m}: {s['prompts']} req, {s['total_tokens']} tok, avg={s['avg_duration_ms']}ms, cost={cost_txt}")
    return "\n".join(lines)
