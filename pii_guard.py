"""100% Offline Local Privacy & PII Guard for JUGNU.

Detects sensitive data (emails, phone numbers, IPv4 addresses, JWTs, API keys,
Bearer tokens, private key headers, secret assignments, SSNs, and high-entropy
secrets) before prompts are persisted to chat history or sent to an LLM.
Supports deterministic reversible token masking ([EMAIL_1], [API_KEY_1], etc.)
and three configurable modes: "off", "warn", and "redact".
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


GUARD_MODES = ("off", "warn", "redact")
DEFAULT_GUARD_MODE = "warn"


def shannon_entropy(text: str) -> float:
    """Compute Shannon entropy (bits per character) for secret detection."""
    if not text:
        return 0.0
    length = len(text)
    counts = Counter(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


# Compiled patterns ordered from most specific to general
_PRIVATE_KEY_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")
_AWS_KEY_RE = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
_API_KEY_RE = re.compile(
    r"\b(?:"
    r"sk-(?:proj-|ant-|live_|test_)?[A-Za-z0-9_-]{20,}|"
    r"gh[pousr]_[A-Za-z0-9_]{20,}|"
    r"github_pat_[A-Za-z0-9_]{22,}|"
    r"AIza[0-9A-Za-z_-]{35}|"
    r"xox[baprs]-[A-Za-z0-9-]{10,}"
    r")\b"
)
_BEARER_RE = re.compile(r"(?i)\bBearer\s+([A-Za-z0-9._\-+/=]{16,})")
_SECRET_ASSIGN_RE = re.compile(
    r"(?i)\b(?:password|passwd|pwd|secret|api_key|apikey|access_token|auth_token|private_key)\b"
    r"\s*[:=]\s*(?:(['\"])([^\s'\"]{6,})\1|([^\s,;'\")\]\}]{8,}))"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:"
    r"(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}|"
    r"\+\d{1,3}[\s.-]?\d{8,12}"
    r")(?!\w)"
)
_IPV4_RE = re.compile(
    r"(?<!\d\.)(?<!\d)(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?!\.\d)(?!\d)"
)
_SSN_RE = re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
_QUOTED_HIGH_ENTROPY_RE = re.compile(r"(['\"])([A-Za-z0-9+/=_\-]{24,})\1")

_PLACEHOLDER_LITERAL_RE = re.compile(
    r"^(?:\*+|x+|your[_-].*|<.*>|\[[A-Z0-9_]+\]|changeme|example|placeholder|none|null)$",
    re.IGNORECASE,
)
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)
_MASKED_TOKEN_RE = re.compile(r"\[([A-Z_]+_\d+)\]")


@dataclass(frozen=True)
class PIIMatch:
    """Represents a single sensitive item detected in text."""
    entity_type: str
    value: str
    start: int
    end: int


@dataclass(frozen=True)
class RedactionResult:
    """Result returned by PIIGuard.redact()."""
    original_text: str
    redacted_text: str
    matches: Tuple[PIIMatch, ...]
    counts_by_type: Dict[str, int]

    @property
    def has_pii(self) -> bool:
        return len(self.matches) > 0


def _looks_like_secret_value(val: str) -> bool:
    """Filter out obvious code expressions, placeholders, URLs, and file paths."""
    if not val or _PLACEHOLDER_LITERAL_RE.match(val) or _UUID_RE.match(val):
        return False
    if val.startswith(("/", "\\", "http://", "https://", "os.getenv", "config.")):
        return False
    return True


def _is_high_entropy_secret(val: str) -> bool:
    """Heuristic entropy check avoiding false positives on normal identifiers."""
    if not _looks_like_secret_value(val) or len(val) < 24:
        return False
    if "/" in val or "\\" in val or "." in val:
        return False
    has_digit = any(c.isdigit() for c in val)
    has_upper = any(c.isupper() for c in val)
    has_lower = any(c.islower() for c in val)
    if not (has_digit and (has_upper or has_lower)):
        return False
    return shannon_entropy(val) >= 3.8


class PIIGuard:
    """Offline PII scanner and deterministic reversible token masker."""

    def __init__(self, mode: str = DEFAULT_GUARD_MODE):
        self.mode = self.normalize_mode(mode)
        self._value_to_token: Dict[str, str] = {}
        self._token_to_value: Dict[str, str] = {}
        self._type_counts: Dict[str, int] = {}

    @staticmethod
    def normalize_mode(mode: Optional[str]) -> str:
        if isinstance(mode, str) and mode.lower().strip() in GUARD_MODES:
            return mode.lower().strip()
        return DEFAULT_GUARD_MODE

    def set_mode(self, mode: str) -> str:
        self.mode = self.normalize_mode(mode)
        return self.mode

    def cycle_mode(self) -> str:
        idx = GUARD_MODES.index(self.mode)
        self.mode = GUARD_MODES[(idx + 1) % len(GUARD_MODES)]
        return self.mode

    def clear_session(self):
        self._value_to_token.clear()
        self._token_to_value.clear()
        self._type_counts.clear()

    def session_map(self) -> Dict[str, str]:
        return dict(self._token_to_value)

    def scan(self, text: str) -> List[PIIMatch]:
        """Scan text and return non-overlapping detected PII/secret spans sorted by position."""
        if not text or not isinstance(text, str):
            return []

        candidates: List[Tuple[int, PIIMatch]] = []

        def add_match(priority: int, entity: str, start: int, end: int, val: str):
            if val and not _MASKED_TOKEN_RE.fullmatch(val):
                candidates.append((priority, PIIMatch(entity, val, start, end)))

        for m in _PRIVATE_KEY_RE.finditer(text):
            add_match(10, "PRIVATE_KEY", m.start(), m.end(), m.group(0))
        for m in _JWT_RE.finditer(text):
            add_match(10, "JWT", m.start(), m.end(), m.group(0))
        for m in _AWS_KEY_RE.finditer(text):
            add_match(10, "AWS_KEY", m.start(), m.end(), m.group(0))
        for m in _API_KEY_RE.finditer(text):
            add_match(10, "API_KEY", m.start(), m.end(), m.group(0))
        for m in _BEARER_RE.finditer(text):
            add_match(9, "AUTH_TOKEN", m.start(1), m.end(1), m.group(1))
        for m in _SECRET_ASSIGN_RE.finditer(text):
            grp = 2 if m.group(2) is not None else 3
            val = m.group(grp)
            if _looks_like_secret_value(val):
                add_match(8, "SECRET", m.start(grp), m.end(grp), val)
        for m in _EMAIL_RE.finditer(text):
            add_match(7, "EMAIL", m.start(), m.end(), m.group(0))
        for m in _SSN_RE.finditer(text):
            add_match(7, "SSN", m.start(), m.end(), m.group(0))
        for m in _PHONE_RE.finditer(text):
            add_match(6, "PHONE", m.start(), m.end(), m.group(0))
        for m in _IPV4_RE.finditer(text):
            add_match(5, "IP_ADDRESS", m.start(), m.end(), m.group(0))
        for m in _QUOTED_HIGH_ENTROPY_RE.finditer(text):
            val = m.group(2)
            if _is_high_entropy_secret(val):
                add_match(4, "SECRET", m.start(2), m.end(2), val)

        # Sort by higher priority first, then longer span, then earlier start
        candidates.sort(key=lambda item: (-item[0], -(item[1].end - item[1].start), item[1].start))
        accepted: List[PIIMatch] = []
        for _, match in candidates:
            if any(not (match.end <= existing.start or match.start >= existing.end) for existing in accepted):
                continue
            accepted.append(match)

        accepted.sort(key=lambda m: m.start)
        return accepted

    def _token_for(self, entity_type: str, raw_value: str) -> str:
        key = f"{entity_type}::{raw_value}"
        if key in self._value_to_token:
            return self._value_to_token[key]
        count = self._type_counts.get(entity_type, 0) + 1
        self._type_counts[entity_type] = count
        token = f"[{entity_type}_{count}]"
        self._value_to_token[key] = token
        self._token_to_value[token] = raw_value
        return token

    def redact(self, text: str) -> RedactionResult:
        """Mask all detected sensitive values with deterministic session placeholders."""
        matches = self.scan(text)
        if not matches:
            return RedactionResult(text, text, (), {})

        parts: List[str] = []
        counts: Dict[str, int] = {}
        cursor = 0
        for m in matches:
            parts.append(text[cursor:m.start])
            parts.append(self._token_for(m.entity_type, m.value))
            counts[m.entity_type] = counts.get(m.entity_type, 0) + 1
            cursor = m.end
        parts.append(text[cursor:])

        return RedactionResult(
            original_text=text,
            redacted_text="".join(parts),
            matches=tuple(matches),
            counts_by_type=counts,
        )

    def unmask(self, text: str) -> str:
        """Restore masked placeholders using the in-memory session mapping."""
        if not text or not self._token_to_value:
            return text
        return _MASKED_TOKEN_RE.sub(lambda m: self._token_to_value.get(m.group(0), m.group(0)), text)

    def clear_tokens(self) -> None:
        """Wipe session-scoped reversible token mappings from memory."""
        self._value_to_token.clear()
        self._token_to_value.clear()
        self._type_counts.clear()

    @property
    def token_count(self) -> int:
        return len(self._token_to_value)

    def tokenize_for_llm(self, text: str, audit_log=None, source: str = "prompt") -> RedactionResult:
        """Mask sensitive values for LLM payloads and optionally record metadata-only audit counts."""
        res = self.redact(text)
        if res.has_pii and audit_log is not None:
            audit_log.record(
                event_type="pii_redacted",
                source=source,
                severity="info",
                counts=res.counts_by_type,
                detail=f"{len(res.matches)} token(s) masked",
            )
        return res

    @staticmethod
    def format_summary(matches: List[PIIMatch] | Tuple[PIIMatch, ...]) -> str:
        """Format detected entity types and counts cleanly for UI/CLI notices."""
        counts: Dict[str, int] = {}
        for m in matches:
            counts[m.entity_type] = counts.get(m.entity_type, 0) + 1
        return ", ".join(f"{k} ({v})" for k, v in counts.items())
