"""Unit tests for context_manager.py: token budgeting, compaction, non-mutation, and /show lookup."""
import copy

from context_manager import (
    DEFAULT_CONTEXT_WINDOW,
    format_context_budget,
    get_model_context_window,
    message_tokens,
    pack_context,
)


def test_pack_never_exceeds_budget_and_preserves_original_history():
    history = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"Turn {i}: " + ("word " * 40)}
        for i in range(12)
    ]
    snapshot = copy.deepcopy(history)

    res = pack_context(
        system_prompt="You are JUGNU.",
        history=history,
        memory="User likes Python.",
        rag="Relevant doc snippet. " * 20,
        files="print('hello world')\n" * 20,
        max_tokens=400,
        reserve_tokens=100,
        compact=True,
    )
    b = res["budget"]
    actual_tokens = sum(message_tokens(m) for m in res["messages"])
    assert actual_tokens <= b["available"] == 300
    assert b["total_used"] == actual_tokens
    assert res["dropped_count"] > 0
    assert res["rolling_summary"] != ""
    assert history == snapshot  # original messages preserved verbatim

    summary_text = format_context_budget(b)
    assert "system=" in summary_text and "remaining=" in summary_text


def test_oversized_single_message_fits_budget():
    history = [{"role": "user", "content": "X" * 2000}]
    snapshot = copy.deepcopy(history)
    res = pack_context("Sys", history, max_tokens=200, reserve_tokens=50)
    assert sum(message_tokens(m) for m in res["messages"]) <= 150
    assert history == snapshot


def test_get_model_context_window_from_show_metadata(monkeypatch):
    monkeypatch.setattr("context_manager.show_ollama_model", lambda *_a, **_kw: {"parameters": "num_ctx 8192"})
    assert get_model_context_window("llama3") == 8192

    monkeypatch.setattr("context_manager.show_ollama_model", lambda *_a, **_kw: {"model_info": {"llama.context_length": 16384}})
    assert get_model_context_window("llama3") == 16384

    def boom(*_a, **_kw):
        raise RuntimeError("offline")

    monkeypatch.setattr("context_manager.show_ollama_model", boom)
    assert get_model_context_window("llama3") == DEFAULT_CONTEXT_WINDOW
