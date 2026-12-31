"""Unit tests for incremental SHA-256 RAG indexing, pruning, source/ext filters, and citations."""
import os

from rag_engine import KnowledgeBase


def _make_kb(tmp_path, monkeypatch):
    kb = KnowledgeBase(data_dir=str(tmp_path / "kb"))
    monkeypatch.setattr(kb.embed_client, "embed_batch", lambda texts: [[1.0, 0.0] for _ in texts])
    monkeypatch.setattr(kb.embed_client, "embed_single", lambda _text: [1.0, 0.0])
    return kb


def test_incremental_skip_modify_and_prune(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    note = docs / "guide.md"
    note.write_text("# Setup\nInstall python dependencies cleanly.", encoding="utf-8")

    kb = _make_kb(tmp_path, monkeypatch)
    added_first = kb.add_file(str(note))
    assert added_first > 0
    assert kb.add_file(str(note)) == 0  # unchanged file skipped

    note.write_text("# Setup\nUpdated rust compiler instructions.", encoding="utf-8")
    added_mod = kb.add_file(str(note))
    assert added_mod > 0
    all_text = " ".join(c.text for c in kb.chunks.values())
    assert "rust compiler" in all_text and "dependencies cleanly" not in all_text

    os.remove(str(note))
    pruned = kb.prune_missing(under_dir=str(docs))
    assert len(pruned) == 1
    assert len(kb.chunks) == 0
    assert kb.get_kb_stats()["files"] == 0


def test_source_and_ext_filtering_with_citations(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    py_file = docs / "helper.py"
    md_file = docs / "notes.md"
    py_file.write_text("def compute():\n    return 'alpha token'", encoding="utf-8")
    md_file.write_text("# Notes\nDocumentation about alpha token usage.", encoding="utf-8")

    kb = _make_kb(tmp_path, monkeypatch)
    kb.add_directory(str(docs))

    st = kb.get_kb_stats()
    assert st["files"] == 2 and st["extensions"] == {".md": 1, ".py": 1}

    only_py = kb.query("alpha token ext:.py", top_k=5)
    assert len(only_py) >= 1
    assert all(r["chunk"].doc_name.endswith(".py") for r in only_py)
    assert "citation" in only_py[0]
    assert only_py[0]["citation"]["source"] == "helper.py"
    assert "[helper.py #chunk-" in only_py[0]["citation"]["formatted"]

    only_notes = kb.query("alpha source:notes", top_k=5)
    assert len(only_notes) >= 1
    assert all(r["chunk"].doc_name == "notes.md" for r in only_notes)
