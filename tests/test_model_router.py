"""Unit tests for model_router.py (task classification, rules, fallback & overrides)."""

from __future__ import annotations

from pathlib import Path

import pytest

import core
from model_router import ModelRouter, RoutingRule, classify_prompt


@pytest.mark.parametrize(
    "prompt,has_images,expected",
    [
        ("Describe this screenshot", True, "vision"),
        ("Write a Python function to sort a list", False, "code"),
        ("Fix this Traceback in my unit test", False, "code"),
        ("Solve 25 * 48 + 12", False, "math"),
        ("Prove the derivative of sin(x)", False, "math"),
        ("Summarize this article in bullet points", False, "summarize"),
        ("Give me a TL;DR of the meeting", False, "summarize"),
        ("Good morning, how are you today?", False, "general"),
    ],
)
def test_classify_prompt(prompt: str, has_images: bool, expected: str):
    assert classify_prompt(prompt, has_images=has_images) == expected


def test_select_model_prefers_rules_and_falls_back_when_missing(tmp_path: Path):
    installed = ["coder-small:1.5b", "balanced:3b", "vision-mini:2b"]
    router = ModelRouter(
        tmp_path / "router.json",
        default_model="balanced:3b",
        model_provider=lambda: installed,
    )
    router.set_rule("code", ["missing-coder:7b", "coder-small:1.5b"], ["balanced:3b"])

    dec = router.select_model("Refactor this python function")
    assert dec.task == "code"
    assert dec.selected_model == "coder-small:1.5b"
    assert dec.fallback_used is True
    assert "fallback" in dec.badge

    # Vision auto-matches installed vision model via core.is_vision_model
    v_dec = router.select_model("What is in this image?", has_images=True)
    assert v_dec.task == "vision"
    assert v_dec.selected_model == "vision-mini:2b"


def test_chat_with_routing_retries_fallback_on_error(tmp_path: Path):
    calls = []

    def mock_chat(messages, *, model=None, timeout=120, options=None):
        calls.append(model)
        if model == "primary-coder":
            return core.ChatResult(error=core.ERROR_TIMEOUT)
        return core.ChatResult(answer="Here is the fixed code.")

    router = ModelRouter(
        tmp_path / "router.json",
        default_model="general-3b",
        model_provider=lambda: ["primary-coder", "backup-coder", "general-3b"],
        chat_fn=mock_chat,
    )
    router.set_rule("code", ["primary-coder"], ["backup-coder"])

    result, decision = router.chat_with_routing(
        [{"role": "user", "content": "Debug this python exception"}],
        "Debug this python exception",
    )
    assert result.ok is True
    assert result.answer == "Here is the fixed code."
    assert calls == ["primary-coder", "backup-coder"]
    assert decision.selected_model == "backup-coder"
    assert decision.fallback_used is True
    assert decision.candidates_tried == ["primary-coder", "backup-coder"]
    assert "primary-coder" in decision.reason


def test_per_chat_override_and_disable_routing_persist(tmp_path: Path):
    cfg = tmp_path / "router.json"
    router = ModelRouter(
        cfg,
        default_model="default-3b",
        model_provider=lambda: ["default-3b", "special-7b", "coder-3b"],
    )
    router.set_rule("code", ["coder-3b"])
    router.set_chat_override("chat_99", "special-7b")

    ov = router.select_model("Write python code", chat_id="chat_99")
    assert ov.override_used is True
    assert ov.selected_model == "special-7b"
    assert "manual" in ov.badge

    # Disable routing
    router.set_enabled(False)
    off = router.select_model("Write python code")
    assert off.disabled is True
    assert off.selected_model == "default-3b"

    # Reload persists rules, overrides, and enabled flag
    reloaded = ModelRouter(cfg, model_provider=lambda: ["default-3b", "special-7b", "coder-3b"])
    assert reloaded.enabled is False
    assert reloaded.get_chat_override("chat_99") == "special-7b"
    assert reloaded.rules["code"].preferred_models == ["coder-3b"]


def test_invalid_rule_and_core_invariant():
    with pytest.raises(ValueError):
        RoutingRule(task="nonexistent", preferred_models=["x"])

    src = Path("model_router.py").read_text(encoding="utf-8")
    for forbidden in ("11434", "llama3.2", "requests.post("):
        assert forbidden not in src


def test_cli_route_command_handler(tmp_path: Path):
    src = Path("assistant.py").read_text(encoding="utf-8")
    start = src.index("def handle_route_command(")
    end = src.index("# ---------------- MAIN ASSISTANT ----------------")
    ns = {"ModelRouter": ModelRouter, "ROUTER_TASKS": ("vision", "code", "math", "summarize", "general")}
    exec(src[start:end], ns)
    handle = ns["handle_route_command"]

    router = ModelRouter(
        tmp_path / "cli_router.json",
        default_model="base-3b",
        model_provider=lambda: ["base-3b", "coder-3b"],
    )
    assert "ENABLED" in handle("rules", router=router)
    assert "Updated route for 'code'" in handle("set code coder-3b base-3b", router=router)
    assert "coder-3b" in handle("test refactor this python class", router=router)
    assert "disabled" in handle("off", router=router).lower()
    assert "DISABLED" in handle("rules", router=router)
    assert "enabled" in handle("on", router=router).lower()
    assert "coder-3b" in handle("log", router=router)
