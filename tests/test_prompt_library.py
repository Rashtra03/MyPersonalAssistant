"""Unit, CLI, and GUI tests for prompt_library.py and prompt_dialog.py."""
import json
import os
import tkinter as tk
import types
from unittest.mock import patch
import pytest
import requests

import assistant
from desktop_app import JugnuApp
from prompt_library import (
    BUILTIN_TEMPLATES,
    PromptLibraryManager,
    PromptTemplate,
    extract_variables,
    render_template,
)


# ---------------------------------------------------------------------------
# Placeholder Extraction & Variable Substitution Tests
# ---------------------------------------------------------------------------

def test_extract_variables_and_defaults():
    tpl = "Analyze {{ language : Python }} code for {{issue}} in {{language}} with {{context:}}."
    vars_info = extract_variables(tpl)
    assert [v["name"] for v in vars_info] == ["language", "issue", "context"]
    assert vars_info[0] == {"name": "language", "default": "Python", "required": False}
    assert vars_info[1] == {"name": "issue", "default": None, "required": True}
    assert vars_info[2] == {"name": "context", "default": "", "required": False}


def test_render_template_with_defaults_and_overrides():
    tpl = "Write a {{tone:friendly}} note to {{name}} about {{topic}}."
    rendered = render_template(tpl, {"name": "Alex", "topic": "launch"})
    assert rendered == "Write a friendly note to Alex about launch."

    overridden = render_template(tpl, {"tone": "formal", "name": "Alex", "topic": "launch"})
    assert overridden == "Write a formal note to Alex about launch."


def test_render_template_missing_required_raises():
    tpl = "Review {{language:Python}} code: {{code}} by {{author}}"
    with pytest.raises(ValueError, match="code, author"):
        render_template(tpl, {"language": "Go"})


def test_render_template_single_pass_safety():
    # A substituted value containing {{...}} must not be re-interpolated
    tpl = "Echo: {{msg}} and {{other:fallback}}"
    out = render_template(tpl, {"msg": "literal {{other}} tag"})
    assert out == "Echo: literal {{other}} tag and fallback"


# ---------------------------------------------------------------------------
# Built-in Starter Templates & CRUD Persistence Tests
# ---------------------------------------------------------------------------

def test_builtin_templates_integrity():
    ids = {t.id for t in BUILTIN_TEMPLATES}
    assert {"code_review", "bug_triage", "email_draft", "summarize", "study_notes"}.issubset(ids)
    for tpl in BUILTIN_TEMPLATES:
        ok, err = tpl.validate()
        assert ok, err


def test_crud_persistence_across_restarts(tmp_path):
    store = str(tmp_path / "prompts_library.json")
    mgr = PromptLibraryManager(filepath=store)

    created = mgr.create_template(
        name="SQL Helper",
        template_text="Optimize {{dialect:PostgreSQL}} query:\n{{query}}",
        category="Coding",
        description="Tune slow SQL queries",
    )
    assert created.id.startswith("custom_")
    assert os.path.exists(store)

    # Reload in a fresh manager instance
    mgr2 = PromptLibraryManager(filepath=store)
    loaded = mgr2.get_template("SQL Helper")
    assert loaded is not None
    assert loaded.id == created.id
    assert [v["name"] for v in loaded.variables] == ["dialect", "query"]

    # Update custom template
    updated = mgr2.update_template(created.id, name="SQL Tuner", category="Analysis")
    assert updated.name == "SQL Tuner"
    assert updated.category == "Analysis"

    # Delete custom template
    assert mgr2.delete_template(created.id) is True
    assert mgr2.get_template(created.id) is None


def test_builtin_protection_and_filtering(tmp_path):
    mgr = PromptLibraryManager(filepath=str(tmp_path / "prompts.json"))
    with pytest.raises(PermissionError):
        mgr.update_template("code_review", name="Hacked")
    with pytest.raises(PermissionError):
        mgr.delete_template("code_review")

    coding = mgr.list_templates(category="Coding")
    assert len(coding) >= 2
    assert all(t.category == "Coding" for t in coding)

    searched = mgr.list_templates(query="root cause")
    assert any(t.id == "bug_triage" for t in searched)


def test_corrupted_json_recovery(tmp_path):
    bad_file = tmp_path / "broken.json"
    bad_file.write_text("{broken json!!", encoding="utf-8")
    mgr = PromptLibraryManager(filepath=str(bad_file))
    assert len(mgr.list_templates()) >= len(BUILTIN_TEMPLATES)


# ---------------------------------------------------------------------------
# JSON Import / Export & Schema Validation Tests
# ---------------------------------------------------------------------------

def test_export_and_import_validation(tmp_path):
    mgr1 = PromptLibraryManager(filepath=str(tmp_path / "m1.json"))
    mgr1.create_template("Release Notes", "Summarize PRs for {{version}}", category="Writing")

    bundle = str(tmp_path / "export.json")
    count = mgr1.export_to_file(bundle, include_builtin=False)
    assert count == 1

    mgr2 = PromptLibraryManager(filepath=str(tmp_path / "m2.json"))
    imported, errors = mgr2.import_from_file(bundle)
    assert imported == 1
    assert errors == []
    assert mgr2.get_template("Release Notes") is not None

    # Invalid entries inside bundle report errors without failing valid ones
    mixed = tmp_path / "mixed.json"
    mixed.write_text(json.dumps({
        "schema_version": "1.0",
        "templates": [
            {"name": "", "template_text": "bad"},
            {"name": "Valid Imported", "template_text": "Explain {{x}}", "category": "Study"},
        ],
    }), encoding="utf-8")
    imported2, errors2 = mgr2.import_from_file(str(mixed))
    assert imported2 == 1
    assert len(errors2) == 1


# ---------------------------------------------------------------------------
# CLI (/prompts & /use) Tests
# ---------------------------------------------------------------------------

def test_cli_prompts_and_use_flow(tmp_path, monkeypatch, capsys):
    mgr = PromptLibraryManager(filepath=str(tmp_path / "cli_prompts.json"))
    mgr.create_template("Quick Greeting", "Say hello to {{person}} in {{lang:English}}.")

    inputs = iter([
        "/prompts",
        "/use Missing Template",
        "/use Quick Greeting",
        "Alice",
        "",  # Accept default lang: English
        "bye",
    ])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))

    fake_resp = requests.Response()
    fake_resp.status_code = 200
    fake_resp._content = json.dumps({"message": {"content": "Hello Alice!"}}).encode()

    with patch("core.requests.post", return_value=fake_resp) as post:
        assistant.run_assistant(prompt_manager=mgr)

    out = capsys.readouterr().out
    assert "Prompt Templates:" in out
    assert "Quick Greeting" in out
    assert "not found" in out
    assert "Say hello to Alice in English." in out
    assert "Assistant: Hello Alice!" in out
    assert post.call_count == 1


# ---------------------------------------------------------------------------
# Desktop GUI PromptLibraryDialog Tests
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
    if _shared_root is None:
        try:
            _shared_root = tk.Tk()
            _shared_root.withdraw()
        except tk.TclError:
            pytest.skip("No display available for Tk")
        _shared_app = JugnuApp(_shared_root)

    app = _shared_app
    app.prompt_library = PromptLibraryManager(filepath=str(tmp_path / "gui_prompts.json"))
    app.input_box.delete("1.0", "end")
    yield app, _shared_root

    if getattr(app, "prompt_win", None) and app.prompt_win.winfo_exists():
        app.prompt_win.destroy()


def test_prompt_library_dialog_insert_and_crud(tk_app):
    app, _root = tk_app
    assert hasattr(app, "prompts_btn") and app.prompts_btn.winfo_exists()

    dlg = app.open_prompt_library()
    assert dlg.winfo_exists()

    # Select Study Notes starter template and verify variable inputs + default
    dlg.select_template_by_id("study_notes")
    assert "topic" in dlg.var_entries
    assert dlg.var_entries["level"].get() == "intermediate"

    # Missing required 'topic' should show error and keep dialog open
    with patch("prompt_dialog.messagebox.showerror") as mock_err:
        dlg.do_insert()
        assert mock_err.called
        assert dlg.winfo_exists()

    # Fill required variable and insert cleanly into input_box
    dlg.var_entries["topic"].insert(0, "Binary Trees")
    dlg._update_preview()
    assert "Binary Trees" in dlg.preview_text.get("1.0", "end-1c")

    dlg.do_insert()
    assert "Binary Trees" in app.input_box.get("1.0", "end-1c")


def test_prompt_library_dialog_create_delete_and_hinglish(tk_app):
    app, _root = tk_app
    app.language = "hinglish"
    app.apply_language()

    dlg = app.open_prompt_library()
    dlg.do_new()
    dlg.name_entry.delete(0, "end")
    dlg.name_entry.insert(0, "Hinglish Note")
    dlg.do_save()

    assert app.prompt_library.get_template("Hinglish Note") is not None
    with patch("prompt_dialog.messagebox.askyesno", return_value=True):
        dlg.do_delete()
    assert app.prompt_library.get_template("Hinglish Note") is None

    app.language = "en"
    app.apply_language()
