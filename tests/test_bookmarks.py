"""Unit tests for bookmarks.py (Message Pinning & Topic-Tagged Bookmarks)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from bookmarks import Bookmark, BookmarkStore, make_excerpt, normalize_tags


def test_normalize_tags_and_excerpt():
    assert normalize_tags(["#Python", "python", "  ML ", ""]) == ["python", "ml"]
    assert normalize_tags("#FastAPI, backend, FASTAPI") == ["fastapi", "backend"]
    assert normalize_tags(None) == []

    excerpt = make_excerpt("Hello\n\n   world   " + ("x" * 200), max_len=20)
    assert excerpt.startswith("Hello world ")
    assert excerpt.endswith("…")
    assert len(excerpt) <= 20


def test_pin_and_unpin_lifecycle(tmp_path: Path):
    store = BookmarkStore(tmp_path / "bookmarks.json")
    assert store.list_bookmarks() == []

    bm = store.pin(
        chat_id="chat_1",
        message_index=3,
        excerpt="Use pytest fixtures to isolate temporary directories.",
        tags=["#Testing", "pytest"],
        role="assistant",
        chat_title="Pytest Tips",
    )
    assert bm.chat_id == "chat_1"
    assert bm.message_index == 3
    assert bm.tags == ["testing", "pytest"]
    assert store.is_pinned("chat_1", 3) is True
    assert store.find_by_ref("chat_1", 3).id == bm.id

    # Pinning the same (chat_id, message_index) again updates instead of duplicating
    updated = store.pin(
        chat_id="chat_1",
        message_index=3,
        excerpt="Updated excerpt",
        tags=["testing", "updated"],
    )
    assert updated.id == bm.id
    assert len(store.list_bookmarks()) == 1
    assert updated.excerpt == "Updated excerpt"
    assert updated.tags == ["testing", "updated"]

    # Unpin by ID
    assert store.unpin(bm.id) is True
    assert store.is_pinned("chat_1", 3) is False
    assert store.unpin("missing") is False


def test_toggle_pin_and_unpin_by_ref(tmp_path: Path):
    store = BookmarkStore(tmp_path / "bookmarks.json")
    pinned, bm = store.toggle_pin("c1", 1, "Important answer", tags=["python"])
    assert pinned is True
    assert bm is not None
    assert store.is_pinned("c1", 1) is True

    pinned2, bm2 = store.toggle_pin("c1", 1, "Important answer")
    assert pinned2 is False
    assert bm2 is None
    assert store.is_pinned("c1", 1) is False

    # Re-pin and unpin by reference
    store.pin("c1", 2, "Second answer")
    assert store.unpin(chat_id="c1", message_index=2) is True
    assert store.is_pinned("c1", 2) is False


def test_tag_filtering_search_and_tag_updates(tmp_path: Path):
    store = BookmarkStore(tmp_path / "bookmarks.json")
    b1 = store.pin("c1", 0, "Asyncio gather runs coroutines concurrently", tags=["python", "async"], chat_title="Concurrency")
    b2 = store.pin("c2", 2, "Use indexes for faster SQL queries", tags=["sql", "perf"], chat_title="DB Notes")
    b3 = store.pin("c1", 5, "Profile Python loops with cProfile", tags=["python", "perf"], chat_title="Optimization")

    assert store.all_tags() == ["async", "perf", "python", "sql"]
    assert {b.id for b in store.list_bookmarks(tag="#Python")} == {b1.id, b3.id}
    assert {b.id for b in store.list_bookmarks(tag="perf")} == {b2.id, b3.id}
    assert [b.id for b in store.list_bookmarks(chat_id="c2")] == [b2.id]
    assert [b.id for b in store.list_bookmarks(query="coroutines")] == [b1.id]
    assert [b.id for b in store.list_bookmarks(tag="python", query="cprofile")] == [b3.id]

    store.update_tags(b2.id, ["database", "sql"])
    assert store.get(b2.id).tags == ["database", "sql"]
    assert "database" in store.all_tags()


def test_persistence_across_reload_and_corrupt_entries(tmp_path: Path):
    path = tmp_path / "bookmarks.json"
    store = BookmarkStore(path)
    bm = store.pin("chat_42", 7, "Saved across restart", tags=["ops", "tips"], chat_title="Deploy")
    assert path.exists()

    reloaded = BookmarkStore(path)
    assert len(reloaded.list_bookmarks()) == 1
    item = reloaded.get(bm.id)
    assert item is not None
    assert item.chat_id == "chat_42"
    assert item.message_index == 7
    assert item.excerpt == "Saved across restart"
    assert item.tags == ["ops", "tips"]
    assert item.created_at == bm.created_at

    # Corrupt entries are skipped safely on load
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw.append({"chat_id": "", "message_index": 0, "excerpt": "invalid"})
    raw.append("not-a-dict")
    path.write_text(json.dumps(raw), encoding="utf-8")

    safe_reload = BookmarkStore(path)
    assert len(safe_reload.list_bookmarks()) == 1


def test_clear_and_validation(tmp_path: Path):
    store = BookmarkStore(tmp_path / "bookmarks.json")
    store.pin("c1", 0, "a")
    store.pin("c1", 1, "b")
    store.pin("c2", 0, "c")

    assert store.clear(chat_id="c1") == 2
    assert len(store.list_bookmarks()) == 1
    assert store.clear() == 1
    assert store.list_bookmarks() == []

    with pytest.raises(ValueError):
        Bookmark(id="x", chat_id="   ", message_index=0, excerpt="hi")
    with pytest.raises(ValueError):
        Bookmark(id="x", chat_id="c1", message_index=-1, excerpt="hi")
    with pytest.raises(ValueError):
        Bookmark(id="x", chat_id="c1", message_index=True, excerpt="hi")  # type: ignore[arg-type]


def test_cli_bookmarks_command_handler(tmp_path: Path):
    """Exercise handle_bookmarks_command extracted from assistant.py."""
    src = Path("assistant.py").read_text(encoding="utf-8")
    start = src.index("def handle_bookmarks_command(")
    end = src.index("# ---------------- MAIN ASSISTANT ----------------")
    ns = {"os": os, "BookmarkStore": BookmarkStore}
    exec(src[start:end], ns)
    handle = ns["handle_bookmarks_command"]

    store = BookmarkStore(tmp_path / "cli_bookmarks.json")
    assert "No bookmarks found." in handle("", store=store)
    pin_out = handle('pin chat_a 2 "Useful SQL tip" --tags sql,db', store=store)
    assert "Pinned" in pin_out
    assert "#sql" in pin_out

    bm = store.find_by_ref("chat_a", 2)
    assert bm is not None
    assert "Useful SQL tip" in handle("list --tag sql", store=store)
    assert "No bookmarks found." in handle("list --tag python", store=store)
    assert "#db" in handle("tags", store=store)
    assert "Unpinned" in handle(f"unpin {bm.id}", store=store)
    assert store.list_bookmarks() == []
