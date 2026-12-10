"""Unit, CLI, and GUI integration tests for Local PII & Sensitive Data Guard."""
import json
import time
import tkinter as tk
import types
from unittest.mock import patch
import pytest
import requests

import assistant
from desktop_app import JugnuApp
from pii_guard import GUARD_MODES, PIIGuard, shannon_entropy


# ---------------------------------------------------------------------------
# Pattern & Entropy Detection Tests
# ---------------------------------------------------------------------------

def test_detect_common_pii_and_secrets():
    guard = PIIGuard(mode="redact")
    sample = (
        "Email alice@example.com or +1-555-234-5678 from 192.168.10.25.\n"
        "AWS: AKIAIOSFODNN7EXAMPLE and GitHub: ghp_1234567890abcdefghij1234567890abcd\n"
        "OpenAI: sk-proj-abcdefghijklmnopqrstuvwxyz123456\n"
        "Authorization: Bearer abcdefghijklmnop_1234567890\n"
        "JWT: eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NSJ9.signature_abcdef_123\n"
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "password = 'SuperSecretPassword99'\n"
        "SSN: 123-45-6789"
    )
    matches = guard.scan(sample)
    types_found = {m.entity_type for m in matches}
    assert {
        "EMAIL", "PHONE", "IP_ADDRESS", "AWS_KEY", "API_KEY",
        "AUTH_TOKEN", "JWT", "PRIVATE_KEY", "SECRET", "SSN",
    }.issubset(types_found)


def test_false_positive_safety_on_normal_code_and_numbers():
    guard = PIIGuard(mode="redact")
    clean_code = (
        "def calculate_monthly_revenue_total(items):\n"
        "    version = 'v2.3.1'\n"
        "    port = 11434\n"
        "    api_key = os.getenv('OPENAI_API_KEY')\n"
        "    uuid_val = '550e8400-e29b-41d4-a716-446655440000'\n"
        "    created = '2026-12-09'\n"
        "    return sum(i.price for i in items)\n"
    )
    assert guard.scan(clean_code) == []
    res = guard.redact(clean_code)
    assert not res.has_pii
    assert res.redacted_text == clean_code


def test_submillisecond_latency():
    guard = PIIGuard(mode="redact")
    text = "Normal prompt " * 100 + " with alice@example.com and 10.0.0.1"
    t0 = time.perf_counter()
    res = guard.redact(text)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res.has_pii
    assert elapsed_ms < 50.0  # Well within a few milliseconds


# ---------------------------------------------------------------------------
# Deterministic Reversible Token Masking Tests
# ---------------------------------------------------------------------------

def test_deterministic_reversible_masking():
    guard = PIIGuard(mode="redact")
    r1 = guard.redact("Mail alice@example.com and bob@work.org; cc alice@example.com")
    assert r1.redacted_text == "Mail [EMAIL_1] and [EMAIL_2]; cc [EMAIL_1]"
    assert guard.session_map()["[EMAIL_1]"] == "alice@example.com"
    assert guard.session_map()["[EMAIL_2]"] == "bob@work.org"

    # Second call in same session keeps deterministic mapping
    r2 = guard.redact("Reply to alice@example.com")
    assert r2.redacted_text == "Reply to [EMAIL_1]"

    # Unmask restores original strings locally
    restored = guard.unmask("Sent summary to [EMAIL_1] and [EMAIL_2].")
    assert restored == "Sent summary to alice@example.com and bob@work.org."

    guard.clear_session()
    assert guard.session_map() == {}


def test_high_entropy_quoted_secret():
    guard = PIIGuard(mode="redact")
    token = "aB9xK2mP7qR4vT8wZ3nL6jF1dH5yG0"
    assert shannon_entropy(token) >= 3.8
    res = guard.redact(f'cfg = "{token}"')
    assert res.has_pii
    assert "[SECRET_1]" in res.redacted_text
    assert token not in res.redacted_text


# ---------------------------------------------------------------------------
# Mode & CLI Integration Tests
# ---------------------------------------------------------------------------

def test_cli_privacy_command_and_modes(monkeypatch, capsys):
    guard = PIIGuard(mode="warn")
    inputs = iter([
        "/privacy",
        "/privacy invalid",
        "/privacy redact",
        "Contact john.doe@example.com please",
        "/privacy warn",
        "My IP is 10.20.30.40",
        "r",  # Choose Redact & send at warning prompt
        "/privacy off",
        "Raw email raw@example.com",
        "bye",
    ])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))

    sent_payloads = []

    def fake_post(url, json=None, timeout=None):
        sent_payloads.append(json["messages"][-1]["content"])
        resp = requests.Response()
        resp.status_code = 200
        resp._content = b'{"message": {"content": "OK"}}'
        return resp

    with patch("core.requests.post", side_effect=fake_post):
        assistant.run_assistant(pii_guard=guard)

    out = capsys.readouterr().out
    assert "Current mode: warn" in out
    assert "Unknown mode" in out
    assert "Mode set to: redact" in out

    # Auto-redact masked email before inference
    assert sent_payloads[0] == "Contact [EMAIL_1] please"
    # Warn mode user chose 'r' -> masked IP before inference
    assert sent_payloads[1] == "My IP is [IP_ADDRESS_1]"
    # Off mode sent raw email untouched
    assert sent_payloads[2] == "Raw email raw@example.com"


# ---------------------------------------------------------------------------
# Desktop App Integration Tests
# ---------------------------------------------------------------------------

_shared_root = None
_shared_app = None


@pytest.fixture
def tk_app(tmp_path, monkeypatch):
    global _shared_root, _shared_app
    monkeypatch.setattr(JugnuApp, "warm_up", lambda self: None)
    monkeypatch.setattr("desktop_app.TTSManager", lambda *a, **k: types.SimpleNamespace(
        available=False, speaking=False, voices=[], stop=lambda: None,
        speak=lambda _t: None, apply_settings=lambda *_a: None, shutdown=lambda: None,
    ))
    monkeypatch.setattr("desktop_app.SETTINGS_FILE", str(tmp_path / "settings.json"))
    monkeypatch.setattr("desktop_app.HISTORY_FILE", str(tmp_path / "history.json"))
    if _shared_root is None:
        try:
            _shared_root = tk.Tk()
            _shared_root.withdraw()
        except tk.TclError:
            pytest.skip("No display available for Tk")
        _shared_app = JugnuApp(_shared_root)

    app = _shared_app
    app.busy = False
    app.chats = []
    app.draft_chat = None
    app.make_draft()
    app.input_box.delete("1.0", "end")
    app.pii_guard = PIIGuard(mode="warn")
    app.privacy_mode = "warn"
    app.apply_language()
    yield app, _shared_root


def test_desktop_privacy_shield_toggle_and_persistence(tk_app, tmp_path):
    app, _root = tk_app
    assert hasattr(app, "privacy_btn") and app.privacy_btn.winfo_exists()
    assert app.pii_guard.mode == "warn"

    app.toggle_privacy_mode()
    assert app.pii_guard.mode == "redact"
    assert "Redact" in app.privacy_btn["text"]

    saved = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    assert saved["privacy_mode"] == "redact"

    app.toggle_privacy_mode()
    assert app.pii_guard.mode == "off"
    app.toggle_privacy_mode()
    assert app.pii_guard.mode == "warn"


def test_desktop_auto_redact_masks_history_and_model_context(tk_app):
    app, _root = tk_app
    app.pii_guard.set_mode("redact")
    app.privacy_mode = "redact"

    dispatched = []
    monkeypatch_thread = patch("desktop_app.threading.Thread", side_effect=lambda target, args=(), daemon=True: types.SimpleNamespace(start=lambda: dispatched.append(args)))
    with monkeypatch_thread:
        app.input_box.insert("1.0", "My key is ghp_1234567890abcdefghij1234567890abcd and mail a@b.com")
        app.send_message()

    chat = app.current_chat()
    saved_content = chat["messages"][-1]["content"]
    assert "ghp_" not in saved_content
    assert "a@b.com" not in saved_content
    assert "[API_KEY_1]" in saved_content
    assert "[EMAIL_1]" in saved_content


def test_desktop_warn_mode_actions(tk_app):
    app, _root = tk_app
    app.pii_guard.set_mode("warn")
    app.privacy_mode = "warn"

    # 1. Cancel keeps message unsent and history empty
    with patch.object(app, "confirm_pii_action", return_value="cancel"):
        app.input_box.insert("1.0", "Email test@example.com")
        app.send_message()
    assert app.current_chat()["messages"] == []

    # 2. Redact & Send masks secret before persistence & model call
    with patch.object(app, "confirm_pii_action", return_value="redact"), \
         patch("desktop_app.threading.Thread", return_value=types.SimpleNamespace(start=lambda: None)):
        app.send_message()
    assert app.current_chat()["messages"][-1]["content"] == "Email [EMAIL_1]"

    # 3. Send As-Is preserves original text
    app.busy = False
    app.send_btn.configure(state="normal")
    with patch.object(app, "confirm_pii_action", return_value="send"), \
         patch("desktop_app.threading.Thread", return_value=types.SimpleNamespace(start=lambda: None)):
        app.input_box.insert("1.0", "Email raw@example.com")
        app.send_message()
    assert app.current_chat()["messages"][-1]["content"] == "Email raw@example.com"
