"""Unit, CLI, and Desktop GUI tests for Smart Code & Answer Snippet Shelf."""
import json
import os
import tkinter as tk
import types
from unittest.mock import patch
import pytest
import requests

import assistant
from desktop_app import JugnuApp
from snippet_shelf import (
    SnippetShelfManager,
    detect_language,
    extract_code_blocks,
)
from strings import STRINGS


# ---------------------------------------------------------------------------
# Fenced Code Extraction & Language Detection Tests
# ---------------------------------------------------------------------------

def test_extract_code_blocks_and_language_detection():
    md = (
        "Here is Python:\n```py\ndef hello():\n    return 'hi'\n```\n\n"
        "And SQL:\n```sql\nSELECT id, name FROM users;\n```\n"
        "And Shell:\n```sh\npip install pytest\n```"
    )
    blocks = extract_code_blocks(md)
    assert len(blocks) == 3
    assert blocks[0]["language"] == "python"
    assert "def hello():" in blocks[0]["code"]
    assert blocks[1]["language"] == "sql"
    assert blocks[2]["language"] == "bash"

    assert detect_language("def foo():\n    pass") == "python"
    assert detect_language("SELECT * FROM orders") == "sql"
    assert detect_language("const x = 1;") == "javascript"


# ---------------------------------------------------------------------------
# Persistence, Tagging, Pinning & Filtering Tests
# ---------------------------------------------------------------------------

def test_persistence_tagging_pinning_and_filtering(tmp_path):
    store = str(tmp_path / "snippets.json")
    mgr = SnippetShelfManager(filepath=store)

    s1 = mgr.add_snippet(
        "SELECT * FROM events;", title="Events Query", language="sql",
        tags="DB, Analytics , db", pinned=False, source_chat_id="chat-1",
    )
    s2 = mgr.add_snippet(
        "def fib(n):\n    return n", title="Fibonacci", language="py",
        tags=["math", "algo"], pinned=True, source_chat_id="chat-2",
    )
    assert os.path.exists(store)
    assert s1.tags == ["db", "analytics"]
    assert s2.language == "python"

    # Reload across restart
    mgr2 = SnippetShelfManager(filepath=store)
    all_snips = mgr2.list_snippets()
    assert len(all_snips) == 2
    assert all_snips[0].id == s2.id  # Pinned item sorted to top

    # Toggle pin changes order
    mgr2.toggle_pin(s1.id)
    mgr2.toggle_pin(s2.id)
    assert mgr2.list_snippets()[0].id == s1.id

    # Filter by keyword, language, tag, pinned_only
    assert [s.id for s in mgr2.list_snippets(language="sql")] == [s1.id]
    assert [s.id for s in mgr2.list_snippets(tag="math")] == [s2.id]
    assert [s.id for s in mgr2.list_snippets(query="fibonacci")] == [s2.id]
    assert [s.id for s in mgr2.list_snippets(pinned_only=True)] == [s1.id]

    assert mgr2.delete_snippet(s2.id) is True
    assert mgr2.get_snippet(s2.id) is None


def test_corrupted_snippets_json_handled(tmp_path):
    bad = tmp_path / "snippets.json"
    bad.write_text("{corrupt", encoding="utf-8")
    mgr = SnippetShelfManager(filepath=str(bad))
    assert mgr.list_snippets() == []


# ---------------------------------------------------------------------------
# Markdown & TXT Export Tests
# ---------------------------------------------------------------------------

def test_export_markdown_and_txt(tmp_path):
    mgr = SnippetShelfManager(filepath=str(tmp_path / "s.json"))
    s1 = mgr.add_snippet("print('hello')", title="Hello Py", language="python", tags=["demo"], pinned=True)
    mgr.add_snippet("echo hi", title="Shell Echo", language="bash")

    md_path = str(tmp_path / "export.md")
    count_md = mgr.export_snippets(md_path, fmt="md")
    assert count_md == 2
    md_body = open(md_path, encoding="utf-8").read()
    assert "## 📌 Hello Py" in md_body
    assert "```python\nprint('hello')\n```" in md_body
    assert "#demo" in md_body

    txt_path = str(tmp_path / "export.txt")
    count_txt = mgr.export_snippets(txt_path, fmt="txt", snippet_ids=[s1.id])
    assert count_txt == 1
    txt_body = open(txt_path, encoding="utf-8").read()
    assert "=== 📌 Hello Py [python] ===" in txt_body
    assert "Shell Echo" not in txt_body


# ---------------------------------------------------------------------------
# CLI (/snippets & /snippet save) Tests
# ---------------------------------------------------------------------------

def test_cli_snippets_commands(tmp_path, monkeypatch, capsys):
    shelf = SnippetShelfManager(filepath=str(tmp_path / "cli_snips.json"))
    inputs = iter([
        "/snippets",
        "Show me python code",
        "/snippet save",
        "/snippet save git status -s",
        "/snippets git",
        "bye",
    ])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))

    resp = requests.Response()
    resp.status_code = 200
    resp._content = json.dumps({"message": {"content": "```python\nx = 42\n```"}}).encode()

    with patch("core.requests.post", return_value=resp):
        assistant.run_assistant(snippet_manager=shelf)

    out = capsys.readouterr().out
    assert "No snippets saved yet" in out
    assert "Saved snippet:" in out
    assert "git status -s [bash]" in out
    items = shelf.list_snippets()
    assert len(items) == 2
    assert any(s.content == "x = 42" and s.language == "python" for s in items)


# ---------------------------------------------------------------------------
# Desktop Bubble Pin & SnippetShelfDialog UI Tests
# ---------------------------------------------------------------------------

@pytest.fixture
def tk_app(tmp_path, monkeypatch):
    monkeypatch.setattr(JugnuApp, "warm_up", lambda self: None)
    monkeypatch.setattr("desktop_app.TTSManager", lambda *a, **k: types.SimpleNamespace(
        available=False, speaking=False, voices=[], stop=lambda: None,
        speak=lambda _t: None, apply_settings=lambda *_a: None, shutdown=lambda: None,
    ))
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("No display available for Tk")
    root.withdraw()
    app = JugnuApp(root)
    app.snippet_shelf = SnippetShelfManager(filepath=str(tmp_path / "gui_snippets.json"))
    app.input_box.delete("1.0", "end")
    yield app, root

    for timer in root.tk.splitlist(root.tk.call("after", "info")):
        try:
            root.after_cancel(timer)
        except tk.TclError:
            pass
    root.destroy()


def test_desktop_bubble_pin_and_shelf_dialog(tk_app):
    assert not (set(STRINGS["en"]) ^ set(STRINGS["hinglish"]))
    app, _root = tk_app
    assert hasattr(app, "snippets_btn") and app.snippets_btn.winfo_exists()

    # Render an assistant bubble with fenced Python code and pin it directly
    app.add_bubble("assistant", "Try this:\n```python\ndef square(n):\n    return n * n\n```")
    last_bubble = app.bubble_items[-1][0]
    assert hasattr(last_bubble, "pin_btn")
    last_bubble.pin_btn.invoke()

    snips = app.snippet_shelf.list_snippets()
    assert len(snips) == 1
    assert snips[0].pinned is True
    assert snips[0].language == "python"
    assert "def square(n):" in snips[0].content

    # Open Snippet Shelf dialog, add tag, copy, and insert into chat input
    dlg = app.open_snippet_shelf()
    assert dlg.winfo_exists()
    dlg.tags_entry.insert(0, "helper")
    dlg.do_save()
    assert "helper" in app.snippet_shelf.get_snippet(snips[0].id).tags

    dlg.do_insert()
    assert "def square(n):" in app.input_box.get("1.0", "end-1c")
