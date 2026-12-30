"""Persistent message pinning & topic-tagged bookmarks for JUGNU.

Stores references to pinned chat messages (chat_id, message_index, excerpt,
tags, created_at) in ``bookmarks.json`` with atomic writes and thread-safe access.
"""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

BOOKMARKS_FILE = "bookmarks.json"
DEFAULT_EXCERPT_LEN = 180


def normalize_tags(tags: Optional[Union[str, Iterable[str]]]) -> List[str]:
    """Normalize tags to lowercase, deduplicated strings without leading '#'."""
    if not tags:
        return []
    raw_items = tags.split(",") if isinstance(tags, str) else list(tags)
    seen = set()
    result: List[str] = []
    for item in raw_items:
        tag = str(item).strip().lower().lstrip("#")
        if tag and tag not in seen:
            seen.add(tag)
            result.append(tag)
    return result


def make_excerpt(text: str, max_len: int = DEFAULT_EXCERPT_LEN) -> str:
    """Collapse whitespace and trim *text* to a compact bookmark excerpt."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if max_len > 1 and len(cleaned) > max_len:
        return cleaned[: max_len - 1].rstrip() + "…"
    return cleaned


@dataclass
class Bookmark:
    """A pinned reference to an important chat message."""

    id: str
    chat_id: str
    message_index: int
    excerpt: str
    tags: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    role: str = "assistant"
    chat_title: str = ""

    def __post_init__(self) -> None:
        self.chat_id = str(self.chat_id).strip()
        if not self.chat_id:
            raise ValueError("Bookmark 'chat_id' must be non-empty.")
        if isinstance(self.message_index, bool) or not isinstance(self.message_index, int) or self.message_index < 0:
            raise ValueError("Bookmark 'message_index' must be a non-negative integer.")
        self.excerpt = make_excerpt(str(self.excerpt))
        self.tags = normalize_tags(self.tags)
        self.role = str(self.role or "assistant").strip().lower()
        self.chat_title = str(self.chat_title or "").strip()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "chat_id": self.chat_id,
            "message_index": self.message_index,
            "excerpt": self.excerpt,
            "tags": list(self.tags),
            "created_at": self.created_at,
            "role": self.role,
            "chat_title": self.chat_title,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Bookmark:
        if not isinstance(data, dict):
            raise ValueError("Bookmark entry must be a JSON object.")
        return cls(
            id=str(data.get("id") or f"bm_{uuid.uuid4().hex[:8]}"),
            chat_id=data.get("chat_id", ""),
            message_index=int(data.get("message_index", 0)),
            excerpt=str(data.get("excerpt", "")),
            tags=normalize_tags(data.get("tags")),
            created_at=str(data.get("created_at") or datetime.now().isoformat(timespec="seconds")),
            role=str(data.get("role", "assistant")),
            chat_title=str(data.get("chat_title", "")),
        )


class BookmarkStore:
    """Thread-safe persistent store for pinned message bookmarks."""

    def __init__(self, filepath: Union[str, Path] = BOOKMARKS_FILE):
        self.filepath = Path(filepath)
        self._lock = threading.Lock()
        self._bookmarks: Dict[str, Bookmark] = {}
        self.load()

    def load(self) -> List[Bookmark]:
        """Load bookmarks from disk, ignoring corrupt or malformed entries."""
        with self._lock:
            self._bookmarks.clear()
            if not self.filepath.exists():
                return []
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    for item in data:
                        if isinstance(item, dict):
                            try:
                                bm = Bookmark.from_dict(item)
                                self._bookmarks[bm.id] = bm
                            except (ValueError, TypeError):
                                continue
            except (OSError, json.JSONDecodeError):
                return []
            return list(self._bookmarks.values())

    def save(self) -> None:
        """Atomically persist bookmarks to disk."""
        with self._lock:
            self.filepath.parent.mkdir(parents=True, exist_ok=True)
            data = [bm.to_dict() for bm in self._bookmarks.values()]
            tmp_path = self.filepath.with_name(f"{self.filepath.name}.tmp.{uuid.uuid4().hex[:6]}")
            try:
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                os.replace(tmp_path, self.filepath)
            except Exception:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                raise

    def _find_locked(self, chat_id: str, message_index: int) -> Optional[Bookmark]:
        cid = str(chat_id).strip()
        for bm in self._bookmarks.values():
            if bm.chat_id == cid and bm.message_index == message_index:
                return bm
        return None

    def find_by_ref(self, chat_id: str, message_index: int) -> Optional[Bookmark]:
        with self._lock:
            return self._find_locked(chat_id, message_index)

    def get(self, bookmark_id: str) -> Optional[Bookmark]:
        with self._lock:
            return self._bookmarks.get(bookmark_id)

    def is_pinned(self, chat_id: str, message_index: int) -> bool:
        return self.find_by_ref(chat_id, message_index) is not None

    def pin(
        self,
        chat_id: str,
        message_index: int,
        excerpt: str,
        tags: Optional[Union[str, Iterable[str]]] = None,
        role: str = "assistant",
        chat_title: str = "",
    ) -> Bookmark:
        """Pin a message reference. Idempotent per ``(chat_id, message_index)``."""
        norm_tags = normalize_tags(tags)
        with self._lock:
            existing = self._find_locked(chat_id, message_index)
            if existing is not None:
                if excerpt:
                    existing.excerpt = make_excerpt(excerpt)
                if tags is not None:
                    existing.tags = norm_tags
                if chat_title:
                    existing.chat_title = str(chat_title).strip()
                bm = existing
            else:
                bm = Bookmark(
                    id=f"bm_{uuid.uuid4().hex[:8]}",
                    chat_id=chat_id,
                    message_index=message_index,
                    excerpt=excerpt,
                    tags=norm_tags,
                    role=role,
                    chat_title=chat_title,
                )
                self._bookmarks[bm.id] = bm
        self.save()
        return bm

    def unpin(
        self,
        bookmark_id: Optional[str] = None,
        *,
        chat_id: Optional[str] = None,
        message_index: Optional[int] = None,
    ) -> bool:
        """Remove a bookmark by ID or by ``(chat_id, message_index)``."""
        removed = False
        with self._lock:
            if bookmark_id and bookmark_id in self._bookmarks:
                del self._bookmarks[bookmark_id]
                removed = True
            elif chat_id is not None and message_index is not None:
                existing = self._find_locked(chat_id, message_index)
                if existing is not None:
                    del self._bookmarks[existing.id]
                    removed = True
        if removed:
            self.save()
        return removed

    def toggle_pin(
        self,
        chat_id: str,
        message_index: int,
        excerpt: str,
        tags: Optional[Union[str, Iterable[str]]] = None,
        role: str = "assistant",
        chat_title: str = "",
    ) -> Tuple[bool, Optional[Bookmark]]:
        """Toggle pin state for ``(chat_id, message_index)``.

        Returns ``(True, bookmark)`` when newly pinned or ``(False, None)`` when unpinned.
        """
        if self.is_pinned(chat_id, message_index):
            self.unpin(chat_id=chat_id, message_index=message_index)
            return False, None
        return True, self.pin(
            chat_id=chat_id,
            message_index=message_index,
            excerpt=excerpt,
            tags=tags,
            role=role,
            chat_title=chat_title,
        )

    def update_tags(
        self,
        bookmark_id: str,
        tags: Optional[Union[str, Iterable[str]]],
    ) -> Optional[Bookmark]:
        """Replace topic tags on an existing bookmark."""
        with self._lock:
            bm = self._bookmarks.get(bookmark_id)
            if bm is None:
                return None
            bm.tags = normalize_tags(tags)
        self.save()
        return bm

    def list_bookmarks(
        self,
        *,
        tag: Optional[str] = None,
        chat_id: Optional[str] = None,
        query: Optional[str] = None,
    ) -> List[Bookmark]:
        """List bookmarks filtered by tag, chat_id, and/or text query (newest first)."""
        norm_tag = (tag or "").strip().lower().lstrip("#")
        cid = (chat_id or "").strip()
        needle = (query or "").strip().lower()

        with self._lock:
            items = list(self._bookmarks.values())

        filtered: List[Bookmark] = []
        for bm in items:
            if norm_tag and norm_tag not in bm.tags:
                continue
            if cid and bm.chat_id != cid:
                continue
            if needle:
                haystack = " ".join([bm.excerpt, bm.chat_title, " ".join(bm.tags)]).lower()
                if needle not in haystack:
                    continue
            filtered.append(bm)

        filtered.sort(key=lambda b: b.created_at, reverse=True)
        return filtered

    def all_tags(self) -> List[str]:
        """Return sorted unique topic tags across all saved bookmarks."""
        tags = set()
        with self._lock:
            for bm in self._bookmarks.values():
                tags.update(bm.tags)
        return sorted(tags)

    def clear(self, chat_id: Optional[str] = None) -> int:
        """Delete all bookmarks, or only those belonging to *chat_id*."""
        with self._lock:
            if chat_id is None:
                removed = len(self._bookmarks)
                self._bookmarks.clear()
            else:
                cid = str(chat_id).strip()
                to_delete = [bid for bid, bm in self._bookmarks.items() if bm.chat_id == cid]
                for bid in to_delete:
                    del self._bookmarks[bid]
                removed = len(to_delete)
        if removed:
            self.save()
        return removed
