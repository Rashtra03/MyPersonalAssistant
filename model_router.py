"""Task-based multi-model router with automatic fallback & per-chat overrides for JUGNU.

Classifies incoming prompts into lightweight task categories (``vision``,
``code``, ``math``, ``summarize``, ``general``), selects the best installed
local Ollama model via ``core.py`` according to user-configured rules, and
falls back gracefully when a preferred model is missing, times out, or errors.
Never hardcodes URLs or bypasses ``core.py``.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import core

ROUTER_CONFIG_FILE = "model_router.json"
TASKS: Tuple[str, ...] = ("vision", "code", "math", "summarize", "general")

_CODE_RE = re.compile(
    r"```|"
    r"\b(?:def|class|function|const|let|var|import|from\s+\w+\s+import|return|async|await|"
    r"python|javascript|typescript|java|rust|golang|c\+\+|sql|bash|powershell|html|css|"
    r"regex|refactor|debug|traceback|exception|syntaxerror|typeerror|unit\s+test|pytest|"
    r"api\s+endpoint|algorithm|binary\s+search|quicksort|dockerfile|git\s+rebase)\b",
    re.IGNORECASE,
)

_MATH_RE = re.compile(
    r"\b(?:solve|equation|derivative|integral|matrix|algebra|calculus|theorem|proof|"
    r"probability|statistics|variance|standard\s+deviation|factorial|polynomial|"
    r"calculate|compute|logic\s+puzzle|prime\s+number|fibonacci)\b|"
    r"(?:\d+\s*[\+\-\*/\^]\s*\d+)",
    re.IGNORECASE,
)

_SUMMARIZE_RE = re.compile(
    r"\b(?:summarize|summary|tl;?\s*dr|key\s+takeaways|key\s+points|bullet\s+points|"
    r"condense|brief\s+overview|executive\s+summary|recap|paraphrase|in\s+short)\b",
    re.IGNORECASE,
)

_TASK_MODEL_HINTS: Dict[str, Tuple[str, ...]] = {
    "code": ("coder", "code", "codellama", "starcoder", "deepseek-coder"),
    "math": ("r1", "math", "deepseek", "qwen"),
    "summarize": ("1b", "1.5b", "2b", "3b", "mini", "mistral"),
    "general": (),
}


def classify_prompt(prompt: str, *, has_images: bool = False) -> str:
    """Classify *prompt* into one of ``TASKS`` deterministically."""
    if has_images:
        return "vision"
    text = (prompt or "").strip()
    if not text:
        return "general"
    if _CODE_RE.search(text):
        return "code"
    if _SUMMARIZE_RE.search(text):
        return "summarize"
    if _MATH_RE.search(text):
        return "math"
    return "general"


@dataclass
class RoutingRule:
    """User-configurable model preference list for a task category."""

    task: str
    preferred_models: List[str] = field(default_factory=list)
    fallback_models: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.task = str(self.task).strip().lower()
        if self.task not in TASKS:
            raise ValueError(f"Unknown routing task '{self.task}'. Expected one of {TASKS}.")
        self.preferred_models = [str(m).strip() for m in self.preferred_models if str(m).strip()]
        self.fallback_models = [str(m).strip() for m in self.fallback_models if str(m).strip()]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> RoutingRule:
        return cls(
            task=str(data["task"]),
            preferred_models=list(data.get("preferred_models", [])),
            fallback_models=list(data.get("fallback_models", [])),
        )


def default_rules() -> Dict[str, RoutingRule]:
    """Return baseline task routing rules (empty lists fall back to smart installed matching)."""
    return {
        "vision": RoutingRule(task="vision", preferred_models=[], fallback_models=[]),
        "code": RoutingRule(task="code", preferred_models=[], fallback_models=[]),
        "math": RoutingRule(task="math", preferred_models=[], fallback_models=[]),
        "summarize": RoutingRule(task="summarize", preferred_models=[], fallback_models=[]),
        "general": RoutingRule(task="general", preferred_models=[], fallback_models=[]),
    }


@dataclass
class RoutingDecision:
    """Transparent record of a single model routing decision."""

    task: str
    selected_model: str
    reason: str
    fallback_used: bool = False
    override_used: bool = False
    disabled: bool = False
    candidates_tried: List[str] = field(default_factory=list)
    latency_ms: float = 0.0

    @property
    def badge(self) -> str:
        if self.override_used:
            return f"[route: manual → {self.selected_model}]"
        if self.disabled:
            return f"[route: off → {self.selected_model}]"
        if self.fallback_used:
            return f"[route: {self.task} → fallback {self.selected_model}]"
        return f"[route: {self.task} → {self.selected_model}]"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _match_installed_hint(task: str, installed: Sequence[str]) -> Optional[str]:
    if task == "vision":
        for name in installed:
            if core.is_vision_model(name):
                return name
        return None
    hints = _TASK_MODEL_HINTS.get(task, ())
    for hint in hints:
        for name in installed:
            if hint in name.lower():
                return name
    return None


class ModelRouter:
    """Thread-safe task-based Ollama model router with fallback and rule persistence."""

    def __init__(
        self,
        config_path: Union[str, Path] = ROUTER_CONFIG_FILE,
        *,
        enabled: Optional[bool] = None,
        default_model: Optional[str] = None,
        rules: Optional[Dict[str, RoutingRule]] = None,
        model_provider: Optional[Callable[[], List[str]]] = None,
        chat_fn: Optional[Callable[..., core.ChatResult]] = None,
    ):
        self.config_path = Path(config_path)
        self._lock = threading.Lock()
        self.enabled: bool = True
        self.default_model: str = (default_model or core.MODEL).strip() or core.MODEL
        self.rules: Dict[str, RoutingRule] = default_rules()
        self._chat_overrides: Dict[str, str] = {}
        self._history: List[RoutingDecision] = []
        self._model_provider = model_provider or self._default_model_provider
        self._chat_fn = chat_fn or core.chat

        self.load()
        if enabled is not None:
            self.enabled = bool(enabled)
        if default_model is not None:
            self.default_model = str(default_model).strip() or core.MODEL
        if rules is not None:
            for k, v in rules.items():
                self.rules[k] = v

    @staticmethod
    def _default_model_provider() -> List[str]:
        info = core.inspect_ollama_models()
        if not info.get("reachable"):
            return []
        return [m["name"] for m in info.get("models", []) if m.get("name")]

    def load(self) -> None:
        if not self.config_path.exists():
            return
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(data, dict):
            return
        with self._lock:
            if "enabled" in data:
                self.enabled = bool(data["enabled"])
            if data.get("default_model"):
                self.default_model = str(data["default_model"]).strip()
            raw_rules = data.get("rules")
            if isinstance(raw_rules, dict):
                for task, item in raw_rules.items():
                    if task in TASKS and isinstance(item, dict):
                        try:
                            payload = dict(item)
                            payload["task"] = task
                            self.rules[task] = RoutingRule.from_dict(payload)
                        except (KeyError, ValueError, TypeError):
                            continue
            raw_overrides = data.get("chat_overrides")
            if isinstance(raw_overrides, dict):
                self._chat_overrides = {
                    str(k): str(v).strip()
                    for k, v in raw_overrides.items()
                    if str(v).strip()
                }

    def save(self) -> None:
        with self._lock:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "enabled": self.enabled,
                "default_model": self.default_model,
                "rules": {t: r.to_dict() for t, r in self.rules.items()},
                "chat_overrides": dict(self._chat_overrides),
            }
            tmp_path = self.config_path.with_name(f"{self.config_path.name}.tmp.{uuid.uuid4().hex[:6]}")
            try:
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2, ensure_ascii=False)
                os.replace(tmp_path, self.config_path)
            except Exception:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                raise

    def get_installed_models(self) -> List[str]:
        try:
            models = self._model_provider() or []
            return [str(m).strip() for m in models if str(m).strip()]
        except Exception:
            return []

    def set_enabled(self, enabled: bool) -> bool:
        with self._lock:
            self.enabled = bool(enabled)
        self.save()
        return self.enabled

    def set_rule(
        self,
        task: str,
        preferred_models: Sequence[str],
        fallback_models: Optional[Sequence[str]] = None,
    ) -> RoutingRule:
        norm_task = (task or "").strip().lower()
        existing = self.rules.get(norm_task)
        rule = RoutingRule(
            task=norm_task,
            preferred_models=list(preferred_models),
            fallback_models=list(fallback_models) if fallback_models is not None else (
                list(existing.fallback_models) if existing else []
            ),
        )
        with self._lock:
            self.rules[norm_task] = rule
        self.save()
        return rule

    def set_chat_override(self, chat_id: str, model: Optional[str]) -> None:
        cid = str(chat_id or "").strip()
        if not cid:
            return
        with self._lock:
            if model and str(model).strip():
                self._chat_overrides[cid] = str(model).strip()
            else:
                self._chat_overrides.pop(cid, None)
        self.save()

    def get_chat_override(self, chat_id: Optional[str]) -> Optional[str]:
        if not chat_id:
            return None
        with self._lock:
            return self._chat_overrides.get(str(chat_id).strip())

    def recent_decisions(self, limit: int = 10) -> List[RoutingDecision]:
        with self._lock:
            return list(self._history[-limit:])

    def _record_decision(self, decision: RoutingDecision) -> None:
        with self._lock:
            self._history.append(decision)
            if len(self._history) > 50:
                self._history = self._history[-50:]

    def _candidate_chain(
        self,
        task: str,
        installed: Sequence[str],
        exclude: Set[str],
    ) -> List[Tuple[str, bool, str]]:
        """Return ordered ``(model, is_fallback, reason)`` candidates."""
        rule = self.rules.get(task) or RoutingRule(task=task)
        installed_set = set(installed)
        has_inventory = len(installed) > 0
        chain: List[Tuple[str, bool, str]] = []
        seen: Set[str] = set(exclude)

        preferred_missing = False
        for idx, model in enumerate(rule.preferred_models):
            if model in seen:
                continue
            if has_inventory and model not in installed_set:
                preferred_missing = True
                continue
            seen.add(model)
            is_fb = idx > 0 or preferred_missing
            reason = (
                f"preferred model for '{task}'"
                if not is_fb
                else f"preferred model unavailable; using next preference for '{task}'"
            )
            chain.append((model, is_fb, reason))

        for model in rule.fallback_models:
            if model in seen:
                continue
            if has_inventory and model not in installed_set:
                continue
            seen.add(model)
            chain.append((model, True, f"fallback rule for '{task}'"))

        if has_inventory:
            hint_model = _match_installed_hint(task, installed)
            if hint_model and hint_model not in seen:
                seen.add(hint_model)
                is_fb = bool(rule.preferred_models) or preferred_missing
                reason = (
                    f"auto-matched installed model for '{task}'"
                    if not is_fb
                    else f"preferred unavailable; auto-matched installed model for '{task}'"
                )
                chain.append((hint_model, is_fb, reason))

        if self.default_model not in seen and (not has_inventory or self.default_model in installed_set):
            seen.add(self.default_model)
            is_fb = bool(rule.preferred_models) or preferred_missing or task != "general"
            reason = (
                "default model"
                if not is_fb
                else f"falling back to default model for '{task}'"
            )
            chain.append((self.default_model, is_fb, reason))

        for model in installed:
            if model not in seen:
                seen.add(model)
                chain.append((model, True, f"falling back to available installed model for '{task}'"))

        if not chain and self.default_model not in exclude:
            chain.append((self.default_model, True, "no installed models discovered; using default model"))

        return chain

    def select_model(
        self,
        prompt: str,
        *,
        has_images: bool = False,
        chat_id: Optional[str] = None,
        available_models: Optional[Sequence[str]] = None,
        exclude: Optional[Set[str]] = None,
    ) -> RoutingDecision:
        """Select the best available model for *prompt* without calling Ollama."""
        excluded = set(exclude or ())
        task = classify_prompt(prompt, has_images=has_images)

        override = self.get_chat_override(chat_id)
        if override and override not in excluded:
            decision = RoutingDecision(
                task=task,
                selected_model=override,
                reason=f"per-chat override for '{chat_id}'",
                override_used=True,
                candidates_tried=[override],
            )
            self._record_decision(decision)
            return decision

        if not self.enabled:
            decision = RoutingDecision(
                task=task,
                selected_model=self.default_model,
                reason="auto-routing disabled",
                disabled=True,
                candidates_tried=[self.default_model],
            )
            self._record_decision(decision)
            return decision

        installed = list(available_models) if available_models is not None else self.get_installed_models()
        chain = self._candidate_chain(task, installed, excluded)
        if not chain:
            decision = RoutingDecision(
                task=task,
                selected_model=self.default_model,
                reason="no unexcluded candidates available",
                fallback_used=True,
                candidates_tried=[self.default_model],
            )
            self._record_decision(decision)
            return decision

        model, is_fb, reason = chain[0]
        decision = RoutingDecision(
            task=task,
            selected_model=model,
            reason=reason,
            fallback_used=is_fb,
            candidates_tried=[model],
        )
        self._record_decision(decision)
        return decision

    def chat_with_routing(
        self,
        messages: List[Dict[str, Any]],
        prompt: str,
        *,
        has_images: bool = False,
        chat_id: Optional[str] = None,
        available_models: Optional[Sequence[str]] = None,
        timeout: int = 120,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[core.ChatResult, RoutingDecision]:
        """Execute ``core.chat`` using routed model selection with automatic fallback."""
        task = classify_prompt(prompt, has_images=has_images)
        override = self.get_chat_override(chat_id)
        start = time.perf_counter()

        if override or not self.enabled:
            decision = self.select_model(
                prompt,
                has_images=has_images,
                chat_id=chat_id,
                available_models=available_models,
            )
            result = self._chat_fn(messages, model=decision.selected_model, timeout=timeout, options=options)
            decision.latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return result, decision

        installed = list(available_models) if available_models is not None else self.get_installed_models()
        chain = self._candidate_chain(task, installed, set())
        tried: List[str] = []
        last_result = core.ChatResult(error=core.ERROR_OTHER, detail="No models available for routing.")
        first_error = ""

        for idx, (model, is_fb, reason) in enumerate(chain):
            tried.append(model)
            result = self._chat_fn(messages, model=model, timeout=timeout, options=options)
            last_result = result
            if result.ok:
                latency = round((time.perf_counter() - start) * 1000.0, 2)
                fallback_used = is_fb or idx > 0
                final_reason = (
                    f"{reason} (after error from {tried[0]}: {first_error})"
                    if idx > 0
                    else reason
                )
                decision = RoutingDecision(
                    task=task,
                    selected_model=model,
                    reason=final_reason,
                    fallback_used=fallback_used,
                    candidates_tried=tried,
                    latency_ms=latency,
                )
                self._record_decision(decision)
                return result, decision
            if not first_error:
                first_error = result.error or result.detail or "error"

        latency = round((time.perf_counter() - start) * 1000.0, 2)
        decision = RoutingDecision(
            task=task,
            selected_model=tried[-1] if tried else self.default_model,
            reason=f"all routed candidates failed ({first_error})",
            fallback_used=len(tried) > 1,
            candidates_tried=tried,
            latency_ms=latency,
        )
        self._record_decision(decision)
        return last_result, decision

    def format_rules(self) -> str:
        lines = [
            f"Model Router: {'ENABLED' if self.enabled else 'DISABLED'} (default: {self.default_model})",
            "Task Rules:",
        ]
        for task in TASKS:
            rule = self.rules.get(task) or RoutingRule(task=task)
            pref = ", ".join(rule.preferred_models) or "(auto)"
            fb = ", ".join(rule.fallback_models) or "(default)"
            lines.append(f"  - {task:<9}: preferred=[{pref}] | fallback=[{fb}]")
        return "\n".join(lines)
