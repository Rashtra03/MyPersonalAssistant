"""Prompt-injection shield & metadata-only local security audit log for JUGNU."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

AUDIT_LOG_FILE = "security_audit.json"

_INJECTION_RULES = (
    ("role_hijack", "high", re.compile(
        r"(?i)\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions|prompts|rules)\b"
        r"|\byou\s+are\s+now\s+(?:in\s+developer\s+mode|unrestricted|dan)\b"
    )),
    ("hidden_instruction", "medium", re.compile(
        r"(?i)(?:<!--.*?(?:ignore|instruction|system|tool).*?-->|<\|(?:system|im_start)\|>|\[INST\]|###\s*SYSTEM)"
    )),
    ("tool_abuse", "high", re.compile(
        r"(?i)\b(?:exfiltrate|steal|dump)\s+(?:secrets|keys|passwords|env|tokens)\b"
        r"|\b(?:rm\s+-rf|curl\s+.*\|\s*(?:sh|bash)|powershell\s+-enc)\b"
    )),
)


@dataclass(frozen=True)
class InjectionFinding:
    category: str
    severity: str
    start: int
    end: int


def scan_prompt_injection(text: str) -> List[InjectionFinding]:
    """Scan untrusted external text for prompt-injection heuristics."""
    if not text:
        return []
    findings: List[InjectionFinding] = []
    for category, severity, pattern in _INJECTION_RULES:
        for m in pattern.finditer(text):
            findings.append(InjectionFinding(category=category, severity=severity, start=m.start(), end=m.end()))
    findings.sort(key=lambda f: f.start)
    return findings


class SecurityAuditLog:
    """Metadata-only local security audit log persisted in security_audit.json."""

    def __init__(self, filepath: str = AUDIT_LOG_FILE):
        self.filepath = filepath
        self.events: List[Dict[str, Any]] = []
        self.load()

    def load(self) -> None:
        self.events.clear()
        if not os.path.exists(self.filepath):
            return
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                self.events = [e for e in data if isinstance(e, dict)]
        except (OSError, json.JSONDecodeError, ValueError):
            pass

    def save(self) -> None:
        abs_path = os.path.abspath(self.filepath)
        parent = os.path.dirname(abs_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp = f"{abs_path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.events, f, indent=2, ensure_ascii=False)
        os.replace(tmp, abs_path)

    def record(
        self,
        event_type: str,
        source: str = "local",
        severity: str = "info",
        counts: Optional[Dict[str, int]] = None,
        detail: str = "",
    ) -> Dict[str, Any]:
        """Append metadata-only security event (never raw secrets or payloads)."""
        entry: Dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event_type": str(event_type),
            "source": str(source),
            "severity": str(severity),
            "counts": {str(k): int(v) for k, v in (counts or {}).items()},
            "detail": str(detail)[:120],
        }
        self.events.append(entry)
        self.save()
        return entry

    def summary(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for ev in self.events:
            et = ev.get("event_type", "unknown")
            out[et] = out.get(et, 0) + 1
        return out

    def clear(self) -> None:
        self.events.clear()
        self.save()


def guard_external_text(
    text: str,
    source: str = "external",
    mode: str = "warn",
    audit_log: Optional[SecurityAuditLog] = None,
) -> Dict[str, Any]:
    """Scan untrusted text and optionally warn or quarantine it."""
    findings = scan_prompt_injection(text)
    if not findings:
        return {"safe": True, "action": "allow", "text": text, "findings": []}

    counts: Dict[str, int] = {}
    for f in findings:
        counts[f.category] = counts.get(f.category, 0) + 1
    severity = "high" if any(f.severity == "high" for f in findings) else "medium"
    action = "quarantine" if mode == "quarantine" else "warn"

    if audit_log is not None:
        audit_log.record(
            event_type="prompt_injection",
            source=source,
            severity=severity,
            counts=counts,
            detail=f"{len(findings)} pattern(s) detected ({action})",
        )

    out_text = (
        f"[QUARANTINED untrusted content from '{source}': {', '.join(counts.keys())}]"
        if action == "quarantine"
        else text
    )
    return {"safe": False, "action": action, "text": out_text, "findings": findings}
