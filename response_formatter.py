"""Smart response extractor for Markdown tables (CSV/JSON), checklists, and code blocks."""
from __future__ import annotations

import csv
import io
import json
import re
from typing import Dict, List, Optional

_CODE_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)
_CHECKLIST_RE = re.compile(r"^\s*[-*]\s+\[([ xX])\]\s+(.+?)\s*$", re.MULTILINE)
_SEP_ROW_RE = re.compile(r"^\s*\|?(?:\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?\s*$")


def _split_md_row(line: str) -> List[str]:
    stripped = line.strip().strip("|")
    return [cell.strip() for cell in stripped.split("|")]


def extract_tables(text: str) -> List[List[Dict[str, str]]]:
    """Parse Markdown tables into lists of row dicts keyed by header name."""
    lines = text.splitlines()
    tables: List[List[Dict[str, str]]] = []
    i = 0
    while i < len(lines) - 1:
        if "|" in lines[i] and _SEP_ROW_RE.match(lines[i + 1]):
            headers = _split_md_row(lines[i])
            i += 2
            rows: List[Dict[str, str]] = []
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                vals = _split_md_row(lines[i])
                rows.append({h: vals[idx] if idx < len(vals) else "" for idx, h in enumerate(headers)})
                i += 1
            tables.append(rows)
        else:
            i += 1
    return tables


def table_to_csv(rows: List[Dict[str, str]]) -> str:
    """Serialize a parsed table (list of row dicts) to CSV."""
    if not rows:
        return ""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def table_to_json(rows: List[Dict[str, str]]) -> str:
    """Serialize a parsed table to formatted JSON."""
    return json.dumps(rows, indent=2, ensure_ascii=False)


def extract_checklist(text: str) -> List[Dict[str, object]]:
    """Extract `- [ ]` / `- [x]` checklist items."""
    return [
        {"done": mark.lower() == "x", "text": item.strip()}
        for mark, item in _CHECKLIST_RE.findall(text)
    ]


def checklist_to_markdown(items: List[Dict[str, object]]) -> str:
    """Format checklist items back into clean Markdown."""
    return "\n".join(f"- [{'x' if it.get('done') else ' '}] {it.get('text', '')}" for it in items)


def extract_code_blocks(text: str, language: Optional[str] = None) -> List[Dict[str, str]]:
    """Extract fenced code blocks, optionally filtered by language."""
    want = language.strip().lower() if language else None
    blocks: List[Dict[str, str]] = []
    for lang, code in _CODE_BLOCK_RE.findall(text):
        norm = lang.strip().lower()
        if want and norm != want:
            continue
        blocks.append({"language": norm or "text", "code": code.rstrip("\r\n")})
    return blocks
