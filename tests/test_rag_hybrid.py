"""Unit tests for rag_watcher.py (incremental sync, citation anchors & hybrid RRF)."""

from __future__ import annotations

from pathlib import Path
from typing import List

import pytest

from rag_watcher import (
    RAGWatcher,
    bm25_scores,
    chunk_with_anchors,
    cosine_similarity,
    format_grounded_prompt,
    hybrid_rrf_search,
)


def _fake_embed(texts: List[str]) -> List[List[float]]:
    """Deterministic 3-dim embedding mapping domain keywords to orthogonal axes."""
    vectors = []
    for text in texts:
        low = text.lower()
        vectors.append([
            float("python" in low or "pytest" in low) + 0.01,
            float("database" in low or "sql" in low or "postgres" in low) + 0.01,
            float("docker" in low or "container" in low) + 0.01,
        ])
    return vectors


def test_chunk_with_anchors_preserves_lines_headings_and_hashes(tmp_path: Path):
    md_path = tmp_path / "guide.md"
    content = (
        "# Setup\n"
        "Install dependencies first.\n"
        "Run pip install.\n"
        "# Testing\n"
        "Use pytest to run unit tests.\n"
        "All checks must pass.\n"
    )
    md_path.write_text(content, encoding="utf-8")

    chunks = chunk_with_anchors(content, str(md_path), max_chars=400)
    assert len(chunks) == 2

    c1, c2 = chunks
    assert c1.section_heading == "Setup"
    assert c1.line_start == 1
    assert c1.line_end == 3
    assert len(c1.content_hash) == 64
    assert c1.file_hash == c2.file_hash
    assert "guide.md:L1-L3 | Setup" in c1.citation_label

    assert c2.section_heading == "Testing"
    assert c2.line_start == 4
    assert c2.line_end == 6


def test_chunk_with_anchors_python_symbols(tmp_path: Path):
    py_path = tmp_path / "mod.py"
    content = (
        "class Alpha:\n"
        "    pass\n"
        "\n"
        "def compute_value(x):\n"
        "    return x * 2\n"
    )
    chunks = chunk_with_anchors(content, str(py_path))
    assert len(chunks) == 2
    assert chunks[0].section_heading == "class Alpha"
    assert chunks[0].line_start == 1
    assert chunks[1].section_heading == "def compute_value"
    assert chunks[1].line_start == 4


def test_incremental_sync_reembeds_only_changed_and_prunes_deleted(tmp_path: Path):
    docs = tmp_path / "docs"
    docs.mkdir()
    f1 = docs / "a.md"
    f2 = docs / "b.md"
    f1.write_text("# Python\nUse pytest fixtures for clean tests.", encoding="utf-8")
    f2.write_text("# Database\nPostgres indexes accelerate SQL queries.", encoding="utf-8")

    embed_calls: List[List[str]] = []

    def counting_embed(texts: List[str]) -> List[List[float]]:
        embed_calls.append(list(texts))
        return _fake_embed(texts)

    index_file = tmp_path / "watch_index.json"
    watcher = RAGWatcher(index_file, embed_fn=counting_embed)
    watcher.add_watch_dir(docs)

    # Initial sync embeds both files
    r1 = watcher.sync()
    assert len(r1["added"]) == 2
    assert r1["modified"] == []
    assert r1["deleted"] == []
    assert r1["reembedded_files"] == 2
    assert len(embed_calls) == 2

    # Second sync with no changes does NOT re-embed anything
    embed_calls.clear()
    r2 = watcher.sync()
    assert r2["added"] == []
    assert r2["modified"] == []
    assert r2["deleted"] == []
    assert len(r2["unchanged"]) == 2
    assert r2["reembedded_files"] == 0
    assert embed_calls == []

    # Modify only f1 -> only f1 is re-embedded
    f1.write_text("# Python\nUpdated guide for async pytest fixtures.", encoding="utf-8")
    r3 = watcher.sync()
    assert r3["modified"] == [str(f1.resolve())]
    assert r3["unchanged"] == [str(f2.resolve())]
    assert r3["reembedded_files"] == 1
    assert len(embed_calls) == 1

    # Delete f2 -> cleanly pruned from index and disk
    f2.unlink()
    r4 = watcher.sync()
    assert r4["deleted"] == [str(f2.resolve())]
    assert r4["reembedded_files"] == 0
    assert all(c.file_path != str(f2.resolve()) for c in watcher.chunks)

    # Persisted reload preserves pruned state
    reloaded = RAGWatcher(index_file, embed_fn=counting_embed)
    assert reloaded.status()["total_files"] == 1
    assert reloaded.status()["total_chunks"] == len(watcher.chunks)


def test_hybrid_rrf_deterministic_scores_and_weights(tmp_path: Path):
    f1 = tmp_path / "py.md"
    f2 = tmp_path / "db.md"
    f3 = tmp_path / "dk.md"

    c1 = chunk_with_anchors("# Python\nPython pytest tips for developers.", str(f1))[0]
    c2 = chunk_with_anchors("# Database\nSQL database tuning with postgres indexes.", str(f2))[0]
    c3 = chunk_with_anchors("# Docker\nContainer builds with docker layers.", str(f3))[0]
    chunks = [c1, c2, c3]
    for c, vec in zip(chunks, _fake_embed([c.text for c in chunks])):
        c.embedding = vec

    q_vec = _fake_embed(["postgres sql database"])[0]
    res_a = hybrid_rrf_search(
        "postgres database",
        chunks,
        query_embedding=q_vec,
        bm25_weight=0.4,
        vector_weight=0.6,
        rrf_k=60,
        top_k=3,
    )
    res_b = hybrid_rrf_search(
        "postgres database",
        chunks,
        query_embedding=q_vec,
        bm25_weight=0.4,
        vector_weight=0.6,
        rrf_k=60,
        top_k=3,
    )
    assert [r.to_dict() for r in res_a] == [r.to_dict() for r in res_b]
    assert res_a[0].chunk.file_path == str(f2)
    assert res_a[0].citation_id == "[SRC #1]"
    assert "db.md:L1-L2 | Database" in res_a[0].citation_anchor
    assert res_a[0].bm25_score > 0
    assert res_a[0].vector_score > 0.9

    # Expected exact weighted RRF score for rank 1 in both lists
    expected = round(0.4 / 61 + 0.6 / 61, 8)
    assert res_a[0].hybrid_score == expected


def test_format_grounded_prompt_contains_citations(tmp_path: Path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "notes.md").write_text("# Deploy\nUse docker compose up -d.", encoding="utf-8")

    watcher = RAGWatcher(tmp_path / "idx.json", embed_fn=_fake_embed)
    watcher.add_watch_dir(docs)
    watcher.sync()

    prompt = watcher.format_grounded_context("docker compose", top_k=2)
    assert "[SRC #1]" in prompt
    assert "notes.md:L1-L2 | Deploy" in prompt
    assert "Question: docker compose" in prompt
