"""Incremental document watcher, line/section citation anchors, and hybrid RRF reranker.

Complements ``rag_engine.py`` with:
- SHA-256 content-hash incremental sync across watched folders (only added or
  modified files are re-chunked/re-embedded; deleted files are pruned cleanly).
- Exact chunk metadata: ``file_path``, ``line_start``, ``line_end``,
  ``section_heading``, ``content_hash``.
- Deterministic hybrid Reciprocal Rank Fusion (BM25 + cosine similarity) with
  configurable weights and citation-grounded prompt formatting.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

RAG_WATCH_INDEX_FILE = "rag_watch_index.json"
SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt", ".py", ".json", ".csv", ".rst"}
IGNORE_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache", ".mypy_cache"}
_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}", re.IGNORECASE)

EmbedFn = Callable[[List[str]], List[List[float]]]


def sha256_text(text: str) -> str:
    """Return hex SHA-256 digest for UTF-8 text."""
    return hashlib.sha256((text or "").encode("utf-8", errors="replace")).hexdigest()


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokenizer for BM25 lexical matching."""
    return _TOKEN_RE.findall((text or "").lower())


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute non-negative cosine similarity between two equal-length vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


@dataclass
class IndexedChunk:
    """A document chunk with exact source citation anchors and optional embedding."""

    id: str
    file_path: str
    line_start: int
    line_end: int
    section_heading: str
    content_hash: str
    file_hash: str
    text: str
    embedding: Optional[List[float]] = None

    @property
    def citation_label(self) -> str:
        name = os.path.basename(self.file_path) or self.file_path
        return f"{name}:L{self.line_start}-L{self.line_end} | {self.section_heading}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "file_path": self.file_path,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "section_heading": self.section_heading,
            "content_hash": self.content_hash,
            "file_hash": self.file_hash,
            "text": self.text,
            "embedding": self.embedding,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> IndexedChunk:
        emb = data.get("embedding")
        return cls(
            id=str(data["id"]),
            file_path=str(data["file_path"]),
            line_start=int(data.get("line_start", 1)),
            line_end=int(data.get("line_end", 1)),
            section_heading=str(data.get("section_heading", "")),
            content_hash=str(data.get("content_hash", "")),
            file_hash=str(data.get("file_hash", "")),
            text=str(data.get("text", "")),
            embedding=[float(x) for x in emb] if isinstance(emb, list) else None,
        )


@dataclass
class HybridSearchResult:
    """Single ranked result from hybrid BM25 + cosine Reciprocal Rank Fusion."""

    rank: int
    chunk: IndexedChunk
    hybrid_score: float
    bm25_score: float = 0.0
    vector_score: float = 0.0
    bm25_rank: Optional[int] = None
    vector_rank: Optional[int] = None

    @property
    def citation_id(self) -> str:
        return f"[SRC #{self.rank}]"

    @property
    def citation_anchor(self) -> str:
        return f"{self.citation_id} {self.chunk.citation_label}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": self.rank,
            "citation_id": self.citation_id,
            "citation_anchor": self.citation_anchor,
            "hybrid_score": self.hybrid_score,
            "bm25_score": self.bm25_score,
            "vector_score": self.vector_score,
            "bm25_rank": self.bm25_rank,
            "vector_rank": self.vector_rank,
            "file_path": self.chunk.file_path,
            "line_start": self.chunk.line_start,
            "line_end": self.chunk.line_end,
            "section_heading": self.chunk.section_heading,
            "content_hash": self.chunk.content_hash,
            "text": self.chunk.text,
        }


def chunk_with_anchors(
    text: str,
    file_path: str,
    *,
    max_chars: int = 800,
    file_hash: Optional[str] = None,
) -> List[IndexedChunk]:
    """Split *text* into chunks preserving exact 1-based lines, heading, and hashes."""
    norm_path = os.path.normpath(file_path)
    full_hash = file_hash or sha256_text(text)
    lines = (text or "").splitlines()
    if not lines:
        return []

    ext = os.path.splitext(norm_path)[1].lower()
    default_heading = os.path.basename(norm_path) or "Document"
    current_heading = default_heading
    buf_lines: List[str] = []
    buf_len = 0
    start_line = 1
    chunks: List[IndexedChunk] = []

    def _emit(end_line: int, body: str) -> None:
        cleaned = body.strip()
        if not cleaned:
            return
        c_hash = sha256_text(cleaned)
        chunk_id = sha256_text(f"{norm_path}:{start_line}-{end_line}:{c_hash}")[:16]
        chunks.append(
            IndexedChunk(
                id=chunk_id,
                file_path=norm_path,
                line_start=start_line,
                line_end=end_line,
                section_heading=current_heading,
                content_hash=c_hash,
                file_hash=full_hash,
                text=cleaned,
            )
        )

    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        is_boundary = False
        next_heading = current_heading

        if ext in (".md", ".markdown") and re.match(r"^#{1,4}\s+\S+", stripped):
            is_boundary = True
            next_heading = re.sub(r"^#{1,4}\s+", "", stripped).strip()
        elif ext == ".py" and re.match(r"^(?:async\s+def|def|class)\s+[A-Za-z_]\w*", stripped):
            is_boundary = True
            next_heading = stripped.split("(", 1)[0].split(":", 1)[0].strip()

        if is_boundary and buf_lines:
            _emit(lineno - 1, "\n".join(buf_lines))
            buf_lines = []
            buf_len = 0
            start_line = lineno
        if is_boundary:
            current_heading = next_heading

        if not buf_lines:
            start_line = lineno

        if len(line) > max_chars:
            if buf_lines:
                _emit(lineno - 1, "\n".join(buf_lines))
                buf_lines = []
                buf_len = 0
            for offset in range(0, len(line), max_chars):
                start_line = lineno
                _emit(lineno, line[offset : offset + max_chars])
            start_line = lineno + 1
            continue

        if buf_len + len(line) + 1 > max_chars and buf_lines:
            _emit(lineno - 1, "\n".join(buf_lines))
            buf_lines = []
            buf_len = 0
            start_line = lineno

        buf_lines.append(line)
        buf_len += len(line) + 1

    if buf_lines:
        _emit(len(lines), "\n".join(buf_lines))

    return chunks


def bm25_scores(
    query: str,
    chunks: Sequence[IndexedChunk],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> Dict[str, float]:
    """Compute pure-Python BM25 scores mapping ``chunk.id -> score``."""
    q_terms = tokenize(query)
    if not q_terms or not chunks:
        return {}

    doc_tokens = [tokenize(f"{c.section_heading} {c.text}") for c in chunks]
    doc_lens = [len(toks) for toks in doc_tokens]
    avg_len = (sum(doc_lens) / len(doc_lens)) if doc_lens else 1.0
    n_docs = len(chunks)

    df: Counter[str] = Counter()
    tfs: List[Counter[str]] = []
    for toks in doc_tokens:
        counts = Counter(toks)
        tfs.append(counts)
        for term in counts:
            df[term] += 1

    results: Dict[str, float] = {}
    for chunk, tf, dlen in zip(chunks, tfs, doc_lens):
        score = 0.0
        for term in q_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            doc_freq = df.get(term, 0)
            idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dlen / (avg_len or 1.0)))
            score += idf * ((freq * (k1 + 1.0)) / denom)
        if score > 0.0:
            results[chunk.id] = round(score, 6)
    return results


def hybrid_rrf_search(
    query: str,
    chunks: Sequence[IndexedChunk],
    *,
    query_embedding: Optional[Sequence[float]] = None,
    bm25_weight: float = 0.5,
    vector_weight: float = 0.5,
    rrf_k: int = 60,
    top_k: int = 5,
) -> List[HybridSearchResult]:
    """Rank *chunks* via deterministic weighted Reciprocal Rank Fusion (BM25 + cosine)."""
    if not chunks or not (query or "").strip() or top_k <= 0:
        return []

    k = max(1, int(rrf_k))
    w_bm25 = max(0.0, float(bm25_weight))
    w_vec = max(0.0, float(vector_weight))
    by_id = {c.id: c for c in chunks}

    lex_map = bm25_scores(query, chunks)
    bm25_ordered = sorted(
        lex_map.keys(),
        key=lambda cid: (-lex_map[cid], by_id[cid].file_path, by_id[cid].line_start, cid),
    )
    bm25_ranks = {cid: idx + 1 for idx, cid in enumerate(bm25_ordered)}

    vec_map: Dict[str, float] = {}
    vec_ranks: Dict[str, int] = {}
    if query_embedding is not None and w_vec > 0.0:
        for c in chunks:
            if c.embedding:
                sim = cosine_similarity(query_embedding, c.embedding)
                if sim > 0.0:
                    vec_map[c.id] = round(sim, 6)
        vec_ordered = sorted(
            vec_map.keys(),
            key=lambda cid: (-vec_map[cid], by_id[cid].file_path, by_id[cid].line_start, cid),
        )
        vec_ranks = {cid: idx + 1 for idx, cid in enumerate(vec_ordered)}

    candidate_ids = set(bm25_ranks.keys()) | set(vec_ranks.keys())
    scored: List[Tuple[str, float]] = []
    for cid in candidate_ids:
        h_score = 0.0
        if cid in bm25_ranks and w_bm25 > 0.0:
            h_score += w_bm25 / (k + bm25_ranks[cid])
        if cid in vec_ranks and w_vec > 0.0:
            h_score += w_vec / (k + vec_ranks[cid])
        if h_score > 0.0:
            scored.append((cid, round(h_score, 8)))

    scored.sort(
        key=lambda item: (-item[1], by_id[item[0]].file_path, by_id[item[0]].line_start, item[0])
    )

    out: List[HybridSearchResult] = []
    for rank, (cid, h_score) in enumerate(scored[:top_k], start=1):
        out.append(
            HybridSearchResult(
                rank=rank,
                chunk=by_id[cid],
                hybrid_score=h_score,
                bm25_score=lex_map.get(cid, 0.0),
                vector_score=vec_map.get(cid, 0.0),
                bm25_rank=bm25_ranks.get(cid),
                vector_rank=vec_ranks.get(cid),
            )
        )
    return out


def format_grounded_prompt(
    query: str,
    results: Sequence[HybridSearchResult],
    *,
    max_context_chars: int = 4000,
) -> str:
    """Build a citation-grounded prompt block referencing exact line/section anchors."""
    if not results:
        return query

    sections: List[str] = [
        "Use the following cited local sources to answer the question. "
        "Reference source IDs like [SRC #1] when citing facts."
    ]
    used = len(sections[0])
    for res in results:
        block = f"\n{res.citation_anchor}\n{res.chunk.text}\n"
        if used + len(block) > max_context_chars and len(sections) > 1:
            break
        sections.append(block)
        used += len(block)

    sections.append(f"\nQuestion: {query}")
    return "\n".join(sections)


class RAGWatcher:
    """Incremental SHA-256 document watcher with hybrid RRF retrieval and persistence."""

    def __init__(
        self,
        index_path: Union[str, Path] = RAG_WATCH_INDEX_FILE,
        *,
        embed_fn: Optional[EmbedFn] = None,
        bm25_weight: float = 0.5,
        vector_weight: float = 0.5,
        rrf_k: int = 60,
        max_chars: int = 800,
    ):
        self.index_path = Path(index_path)
        self.embed_fn = embed_fn
        self.bm25_weight = max(0.0, float(bm25_weight))
        self.vector_weight = max(0.0, float(vector_weight))
        self.rrf_k = max(1, int(rrf_k))
        self.max_chars = max(100, int(max_chars))
        self._lock = threading.Lock()
        self._watched_dirs: List[str] = []
        self._file_hashes: Dict[str, str] = {}
        self._chunks: List[IndexedChunk] = []
        self.last_sync: Optional[str] = None
        self.load()

    @property
    def watched_dirs(self) -> List[str]:
        with self._lock:
            return list(self._watched_dirs)

    @property
    def chunks(self) -> List[IndexedChunk]:
        with self._lock:
            return list(self._chunks)

    def load(self) -> None:
        if not self.index_path.exists():
            return
        try:
            with open(self.index_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(data, dict):
            return
        with self._lock:
            self._watched_dirs = [os.path.normpath(str(d)) for d in data.get("watched_dirs", [])]
            self._file_hashes = {
                os.path.normpath(str(k)): str(v) for k, v in (data.get("file_hashes") or {}).items()
            }
            self._chunks = []
            for item in data.get("chunks", []):
                if isinstance(item, dict) and "id" in item and "file_path" in item:
                    try:
                        self._chunks.append(IndexedChunk.from_dict(item))
                    except (KeyError, ValueError, TypeError):
                        continue
            self.last_sync = data.get("last_sync")

    def save(self) -> None:
        with self._lock:
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "watched_dirs": list(self._watched_dirs),
                "file_hashes": dict(self._file_hashes),
                "last_sync": self.last_sync,
                "bm25_weight": self.bm25_weight,
                "vector_weight": self.vector_weight,
                "rrf_k": self.rrf_k,
                "chunks": [c.to_dict() for c in self._chunks],
            }
            tmp_path = self.index_path.with_name(f"{self.index_path.name}.tmp.{uuid.uuid4().hex[:6]}")
            try:
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2, ensure_ascii=False)
                os.replace(tmp_path, self.index_path)
            except Exception:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                raise

    def add_watch_dir(self, directory: Union[str, Path]) -> str:
        norm = os.path.normpath(os.path.abspath(str(directory)))
        if not os.path.isdir(norm):
            raise NotADirectoryError(f"Watch directory does not exist: {norm}")
        with self._lock:
            if norm not in self._watched_dirs:
                self._watched_dirs.append(norm)
        self.save()
        return norm

    def remove_watch_dir(self, directory: Union[str, Path], *, prune: bool = True) -> bool:
        norm = os.path.normpath(os.path.abspath(str(directory)))
        with self._lock:
            if norm not in self._watched_dirs:
                return False
            self._watched_dirs.remove(norm)
            if prune:
                self._chunks = [c for c in self._chunks if not c.file_path.startswith(norm + os.sep) and c.file_path != norm]
                self._file_hashes = {
                    p: h for p, h in self._file_hashes.items()
                    if not p.startswith(norm + os.sep) and p != norm
                }
        self.save()
        return True

    def _discover_files(self, directories: Sequence[str]) -> List[str]:
        found: List[str] = []
        seen = set()
        for root_dir in directories:
            if not os.path.isdir(root_dir):
                continue
            for dirpath, dirnames, filenames in os.walk(root_dir):
                dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS)
                for fname in sorted(filenames):
                    if os.path.splitext(fname)[1].lower() not in SUPPORTED_EXTENSIONS:
                        continue
                    full = os.path.normpath(os.path.join(dirpath, fname))
                    if full not in seen:
                        seen.add(full)
                        found.append(full)
        return sorted(found)

    def sync(self) -> Dict[str, Any]:
        """Incrementally sync watched directories using SHA-256 content hashes.

        Only newly added or modified files are re-chunked and passed to
        ``embed_fn``. Deleted files are cleanly pruned from the index.
        """
        with self._lock:
            dirs = list(self._watched_dirs)
            old_hashes = dict(self._file_hashes)
            old_chunks = list(self._chunks)

        discovered = self._discover_files(dirs)
        discovered_set = set(discovered)

        added: List[str] = []
        modified: List[str] = []
        unchanged: List[str] = []
        deleted = sorted(p for p in old_hashes if p not in discovered_set)

        new_hashes: Dict[str, str] = {}
        changed_paths: List[str] = []
        new_chunks_by_file: Dict[str, List[IndexedChunk]] = {}

        for fpath in discovered:
            try:
                content = Path(fpath).read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            fhash = sha256_text(content)
            new_hashes[fpath] = fhash
            prev_hash = old_hashes.get(fpath)
            if prev_hash == fhash:
                unchanged.append(fpath)
                continue
            if prev_hash is None:
                added.append(fpath)
            else:
                modified.append(fpath)
            changed_paths.append(fpath)
            new_chunks_by_file[fpath] = chunk_with_anchors(
                content,
                fpath,
                max_chars=self.max_chars,
                file_hash=fhash,
            )

        reembedded_files = 0
        if self.embed_fn is not None and changed_paths:
            for fpath in changed_paths:
                file_chunks = new_chunks_by_file[fpath]
                if not file_chunks:
                    continue
                vectors = self.embed_fn([c.text for c in file_chunks])
                for chunk, vec in zip(file_chunks, vectors):
                    chunk.embedding = [float(x) for x in vec]
                reembedded_files += 1

        unchanged_set = set(unchanged)
        retained_chunks = [c for c in old_chunks if c.file_path in unchanged_set]
        for fpath in changed_paths:
            retained_chunks.extend(new_chunks_by_file[fpath])

        now_iso = datetime.now().isoformat(timespec="seconds")
        dirty = bool(added or modified or deleted or self.last_sync is None)

        with self._lock:
            self._file_hashes = new_hashes
            self._chunks = retained_chunks
            self.last_sync = now_iso

        if dirty:
            self.save()

        return {
            "added": added,
            "modified": modified,
            "deleted": deleted,
            "unchanged": unchanged,
            "reembedded_files": reembedded_files,
            "total_files": len(new_hashes),
            "total_chunks": len(retained_chunks),
            "synced_at": now_iso,
        }

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        bm25_weight: Optional[float] = None,
        vector_weight: Optional[float] = None,
        rrf_k: Optional[int] = None,
    ) -> List[HybridSearchResult]:
        """Run deterministic hybrid BM25 + cosine RRF search over indexed chunks."""
        with self._lock:
            snapshot = list(self._chunks)
            w_bm25 = self.bm25_weight if bm25_weight is None else bm25_weight
            w_vec = self.vector_weight if vector_weight is None else vector_weight
            k = self.rrf_k if rrf_k is None else rrf_k

        query_vec: Optional[List[float]] = None
        if self.embed_fn is not None and w_vec > 0.0 and (query or "").strip():
            try:
                vecs = self.embed_fn([query])
                if vecs and vecs[0]:
                    query_vec = [float(x) for x in vecs[0]]
            except Exception:
                query_vec = None

        return hybrid_rrf_search(
            query,
            snapshot,
            query_embedding=query_vec,
            bm25_weight=w_bm25,
            vector_weight=w_vec,
            rrf_k=k,
            top_k=top_k,
        )

    def format_grounded_context(self, query: str, *, top_k: int = 5, max_context_chars: int = 4000) -> str:
        results = self.search(query, top_k=top_k)
        return format_grounded_prompt(query, results, max_context_chars=max_context_chars)

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "watched_dirs": list(self._watched_dirs),
                "total_files": len(self._file_hashes),
                "total_chunks": len(self._chunks),
                "last_sync": self.last_sync,
                "bm25_weight": self.bm25_weight,
                "vector_weight": self.vector_weight,
                "rrf_k": self.rrf_k,
            }

    def clear(self) -> None:
        with self._lock:
            self._file_hashes.clear()
            self._chunks.clear()
            self.last_sync = None
        self.save()
