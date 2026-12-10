"""Smart Code & Answer Snippet Shelf with Pinning, Tagging & Export for JUGNU.

Provides:
- Automatic fenced code block extraction and language detection.
- Local JSON persistence (snippets.json) with tags, pin-to-top, and source chat tracking.
- Search by keyword, filter by language or tag, and export to Markdown (.md) or TXT (.txt).
"""
from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple


SNIPPETS_FILE = "snippets.json"
SCHEMA_VERSION = "1.0"

_FENCED_BLOCK_RE = re.compile(r"(?:^|\n)[ \t]{0,3}(`{3,}|~{3,})([^\n]*)\n(.*?)\n[ \t]{0,3}\1[ \t]*(?=\n|$)", re.DOTALL)

_LANG_ALIASES = {
    "py": "python",
    "python3": "python",
    "sh": "bash",
    "shell": "bash",
    "zsh": "bash",
    "js": "javascript",
    "ts": "typescript",
    "yml": "yaml",
    "md": "markdown",
    "ps1": "powershell",
}


def normalize_language_name(lang: str) -> str:
    cleaned = (lang or "").strip().lower()
    return _LANG_ALIASES.get(cleaned, cleaned)


def detect_language(content: str, hint: str = "") -> str:
    """Detect snippet language from fence hint or lightweight code heuristics."""
    norm = normalize_language_name(hint)
    if norm and norm != "code":
        return norm
    sample = (content or "").strip()
    if not sample:
        return "text"
    if re.search(r"(?m)^(?:def |class |import |from .+ import )", sample):
        return "python"
    if re.search(r"(?i)\b(?:SELECT\s+.+\s+FROM|CREATE\s+TABLE|INSERT\s+INTO)\b", sample):
        return "sql"
    if sample.startswith("#!/bin/") or re.search(r"(?m)^(?:pip |git |npm |pytest |python )", sample):
        return "bash"
    if re.search(r"\b(?:function\s+\w+|const\s+\w+\s*=|console\.log\()", sample):
        return "javascript"
    if sample.lstrip().startswith("{") and sample.rstrip().endswith("}"):
        return "json"
    if re.search(r"<html|<!DOCTYPE|<div", sample, re.IGNORECASE):
        return "html"
    return "text"


def extract_code_blocks(text: str) -> List[Dict[str, str]]:
    """Extract fenced code blocks and detected languages from Markdown text."""
    if not text or not isinstance(text, str):
        return []
    blocks: List[Dict[str, str]] = []
    for match in _FENCED_BLOCK_RE.finditer(text):
        hint = match.group(2).strip().split()[0] if match.group(2).strip() else ""
        code = match.group(3)
        if code.strip():
            blocks.append({
                "language": detect_language(code, hint=hint),
                "code": code,
            })
    return blocks


def _normalize_tags(tags: Optional[Any]) -> List[str]:
    if not tags:
        return []
    raw_items = tags.split(",") if isinstance(tags, str) else list(tags)
    seen = set()
    result = []
    for item in raw_items:
        tag = str(item).strip().lower().lstrip("#")
        if tag and tag not in seen:
            seen.add(tag)
            result.append(tag)
    return result


def _auto_title(content: str) -> str:
    for line in (content or "").splitlines():
        clean = line.strip().lstrip("#/*-` ").strip()
        if clean:
            return (clean[:57] + "...") if len(clean) > 60 else clean
    return "Untitled Snippet"


@dataclass
class Snippet:
    """A bookmarked code block or assistant response."""
    id: str
    title: str
    content: str
    language: str = "text"
    tags: List[str] = field(default_factory=list)
    pinned: bool = False
    source_chat_id: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "content": self.content,
            "language": self.language,
            "tags": list(self.tags),
            "pinned": bool(self.pinned),
            "source_chat_id": self.source_chat_id,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Snippet":
        if not isinstance(data, dict):
            raise ValueError("Snippet must be a JSON object.")
        content = str(data.get("content", ""))
        lang = detect_language(content, hint=str(data.get("language", "")))
        title = str(data.get("title", "")).strip() or _auto_title(content)
        return cls(
            id=str(data.get("id") or f"snip_{uuid.uuid4().hex[:8]}"),
            title=title,
            content=content,
            language=lang,
            tags=_normalize_tags(data.get("tags")),
            pinned=bool(data.get("pinned", False)),
            source_chat_id=data.get("source_chat_id"),
            created_at=str(data.get("created_at") or datetime.now().isoformat()),
        )

    def validate(self) -> Tuple[bool, Optional[str]]:
        if not self.title or not self.title.strip():
            return False, "Snippet title cannot be empty."
        if not self.content or not self.content.strip():
            return False, "Snippet content cannot be empty."
        return True, None


class SnippetShelfManager:
    """Manages persistent pinned and tagged snippets in snippets.json."""

    def __init__(self, filepath: str = SNIPPETS_FILE):
        self.filepath = filepath
        self._snippets: Dict[str, Snippet] = {}
        self.load()

    def load(self):
        self._snippets.clear()
        if not os.path.exists(self.filepath):
            return
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                raw = json.load(f)
            items = raw.get("snippets", raw) if isinstance(raw, dict) else raw
            if not isinstance(items, list):
                return
            for item in items:
                try:
                    snip = Snippet.from_dict(item)
                    ok, _ = snip.validate()
                    if ok:
                        self._snippets[snip.id] = snip
                except Exception:
                    continue
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass

    def save(self):
        abs_path = os.path.abspath(self.filepath)
        parent = os.path.dirname(abs_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp = f"{abs_path}.tmp"
        payload = {
            "schema_version": SCHEMA_VERSION,
            "snippets": [s.to_dict() for s in self._snippets.values()],
        }
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        os.replace(tmp, abs_path)

    def add_snippet(self, content: str, title: str = "", language: str = "",
                    tags: Optional[Any] = None, pinned: bool = False,
                    source_chat_id: Optional[str] = None) -> Snippet:
        """Create, validate, and persist a new snippet."""
        lang = detect_language(content, hint=language)
        snip = Snippet(
            id=f"snip_{uuid.uuid4().hex[:8]}",
            title=title.strip() or _auto_title(content),
            content=content,
            language=lang,
            tags=_normalize_tags(tags),
            pinned=bool(pinned),
            source_chat_id=source_chat_id,
        )
        ok, err = snip.validate()
        if not ok:
            raise ValueError(err)
        self._snippets[snip.id] = snip
        self.save()
        return snip

    def pin_from_message(self, text: str, source_chat_id: Optional[str] = None,
                         title: str = "", tags: Optional[Any] = None,
                         prefer_code: bool = True) -> Snippet:
        """Extract fenced code block (if present) or full message and save as pinned."""
        blocks = extract_code_blocks(text) if prefer_code else []
        if blocks:
            content = blocks[0]["code"]
            language = blocks[0]["language"]
        else:
            content = (text or "").strip()
            language = detect_language(content)
            if language == "text" and ("**" in content or "#" in content):
                language = "markdown"
        return self.add_snippet(
            content=content,
            title=title,
            language=language,
            tags=tags,
            pinned=True,
            source_chat_id=source_chat_id,
        )

    def get_snippet(self, snippet_id: str) -> Optional[Snippet]:
        return self._snippets.get(snippet_id)

    def update_snippet(self, snippet_id: str, title: Optional[str] = None,
                       content: Optional[str] = None, language: Optional[str] = None,
                       tags: Optional[Any] = None, pinned: Optional[bool] = None) -> Snippet:
        existing = self._snippets.get(snippet_id)
        if not existing:
            raise KeyError(f"Snippet '{snippet_id}' not found.")
        new_content = existing.content if content is None else content
        new_lang = existing.language if language is None else detect_language(new_content, hint=language)
        updated = Snippet(
            id=existing.id,
            title=existing.title if title is None else (title.strip() or _auto_title(new_content)),
            content=new_content,
            language=new_lang,
            tags=existing.tags if tags is None else _normalize_tags(tags),
            pinned=existing.pinned if pinned is None else bool(pinned),
            source_chat_id=existing.source_chat_id,
            created_at=existing.created_at,
        )
        ok, err = updated.validate()
        if not ok:
            raise ValueError(err)
        self._snippets[snippet_id] = updated
        self.save()
        return updated

    def toggle_pin(self, snippet_id: str) -> Snippet:
        existing = self._snippets.get(snippet_id)
        if not existing:
            raise KeyError(f"Snippet '{snippet_id}' not found.")
        return self.update_snippet(snippet_id, pinned=not existing.pinned)

    def delete_snippet(self, snippet_id: str) -> bool:
        if snippet_id not in self._snippets:
            return False
        del self._snippets[snippet_id]
        self.save()
        return True

    def list_snippets(self, query: str = "", language: str = "",
                      tag: str = "", pinned_only: bool = False) -> List[Snippet]:
        """List snippets sorted with pinned first, filtered by keyword, language, or tag."""
        q = (query or "").strip().lower()
        lang_filter = normalize_language_name(language)
        if lang_filter in ("all", "sabhi"):
            lang_filter = ""
        tag_filter = (tag or "").strip().lower().lstrip("#")
        if tag_filter in ("all", "sabhi"):
            tag_filter = ""

        items = []
        for s in self._snippets.values():
            if pinned_only and not s.pinned:
                continue
            if lang_filter and s.language.lower() != lang_filter:
                continue
            if tag_filter and tag_filter not in s.tags:
                continue
            if q:
                haystack = f"{s.title} {s.content} {s.language} {' '.join(s.tags)}".lower()
                if q not in haystack:
                    continue
            items.append(s)

        items.sort(key=lambda s: (not s.pinned, s.created_at), reverse=False)
        # Keep pinned first, and within pinned/unpinned groups newest first
        pinned_items = sorted((s for s in items if s.pinned), key=lambda s: s.created_at, reverse=True)
        other_items = sorted((s for s in items if not s.pinned), key=lambda s: s.created_at, reverse=True)
        return pinned_items + other_items

    def all_languages(self) -> List[str]:
        return sorted({s.language for s in self._snippets.values() if s.language})

    def all_tags(self) -> List[str]:
        return sorted({t for s in self._snippets.values() for t in s.tags})

    def export_snippets(self, path: str, fmt: str = "md",
                        snippet_ids: Optional[List[str]] = None) -> int:
        """Export selected or all snippets to Markdown (.md) or plain text (.txt)."""
        items = (
            [self._snippets[sid] for sid in snippet_ids if sid in self._snippets]
            if snippet_ids is not None
            else self.list_snippets()
        )
        fmt_norm = (fmt or "md").strip().lower().lstrip(".")
        if fmt_norm not in ("md", "txt"):
            raise ValueError(f"Unsupported export format '{fmt}'. Use 'md' or 'txt'.")

        sections: List[str] = []
        for s in items:
            tags_str = ", ".join(f"#{t}" for t in s.tags) if s.tags else "none"
            pin_mark = "📌 " if s.pinned else ""
            if fmt_norm == "md":
                lang_tag = "" if s.language in ("text", "markdown") else s.language
                sections.append(
                    f"## {pin_mark}{s.title}\n\n"
                    f"- **Language:** `{s.language}` | **Tags:** {tags_str} | **Saved:** {s.created_at[:19]}\n\n"
                    f"```{lang_tag}\n{s.content}\n```"
                )
            else:
                sections.append(
                    f"=== {pin_mark}{s.title} [{s.language}] ===\n"
                    f"Tags: {tags_str} | Saved: {s.created_at[:19]}\n\n"
                    f"{s.content}\n"
                )

        with open(path, "w", encoding="utf-8") as f:
            f.write("\n\n---\n\n".join(sections) if fmt_norm == "md" else "\n\n".join(sections))
        return len(items)
