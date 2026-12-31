"""Batch file processor for running a prompt template across multiple local files."""
from __future__ import annotations

import glob
import json
import os
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional

DEFAULT_MAX_CHARS = 8000


def expand_files(patterns: Iterable[str]) -> List[str]:
    """Expand file paths/globs into a deduplicated list of existing files."""
    seen, out = set(), []
    for raw in patterns:
        matches = glob.glob(raw) or ([raw] if os.path.isfile(raw) else [])
        for path in sorted(matches):
            norm = os.path.abspath(path)
            if os.path.isfile(norm) and norm not in seen:
                seen.add(norm)
                out.append(norm)
    return out


def render_template(template: str, filename: str, content: str, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """Apply prompt template to file content truncated safely within max_chars."""
    safe = content if len(content) <= max_chars else content[:max_chars].rstrip() + "\n...[truncated]"
    if "{{content}}" in template or "{{filename}}" in template:
        return template.replace("{{filename}}", filename).replace("{{content}}", safe)
    return f"{template}\n\nFile: {filename}\n\n{safe}"


def run_batch(
    files: Iterable[str],
    template: str,
    ask_fn: Callable[[str], str],
    max_chars: int = DEFAULT_MAX_CHARS,
) -> List[Dict[str, Any]]:
    """Run a prompt template sequentially across local files with per-file error isolation."""
    results: List[Dict[str, Any]] = []
    for path in files:
        name = os.path.basename(path)
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            prompt = render_template(template, name, content, max_chars=max_chars)
            output = ask_fn(prompt)
            results.append({"file": path, "name": name, "status": "ok", "output": str(output), "error": None})
        except Exception as exc:
            results.append({"file": path, "name": name, "status": "error", "output": "", "error": str(exc)})
    return results


def format_markdown(results: List[Dict[str, Any]], template: str = "") -> str:
    lines = ["# Batch Processing Results", f"Generated: {datetime.now(timezone.utc).isoformat()}", ""]
    if template:
        lines.extend([f"Template: `{template}`", ""])
    for r in results:
        lines.append(f"## {r['name']} ({r['status']})")
        lines.append(r["output"] if r["status"] == "ok" else f"Error: {r['error']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def export_batch_results(
    results: List[Dict[str, Any]],
    out_path: str,
    template: str = "",
    fmt: Optional[str] = None,
) -> str:
    """Save batch results atomically as structured JSON or Markdown."""
    kind = (fmt or os.path.splitext(out_path)[1].lstrip(".") or "md").lower()
    if kind == "json":
        payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "template": template,
            "count": len(results),
            "results": results,
        }
        text = json.dumps(payload, indent=2, ensure_ascii=False)
    elif kind in ("md", "markdown"):
        text = format_markdown(results, template=template)
    else:
        raise ValueError(f"Unsupported output format '{kind}'. Use json or md.")

    abs_path = os.path.abspath(out_path)
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{abs_path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, abs_path)
    return abs_path
