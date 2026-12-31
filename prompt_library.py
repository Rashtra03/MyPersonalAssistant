"""Reusable Prompt Template Library & Variable Substitution Engine for JUGNU.

Provides:
- Built-in starter prompt templates (Code Review, Bug Triage, Email Drafting,
  Summarization, Study Notes, Unit Test Generator).
- {{variable}} and {{variable:default}} placeholder parser & single-pass renderer.
- Local JSON storage (prompts_library.json) with atomic writes & CRUD lifecycle.
- Schema validation and JSON bundle import/export.
"""
from __future__ import annotations

import difflib
import json
import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple


PROMPTS_FILE = "prompts_library.json"
SCHEMA_VERSION = "1.0"
VALID_CATEGORIES = ["General", "Coding", "Debugging", "Writing", "Analysis", "Study"]
PLACEHOLDER_RE = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_-]*)\s*(?::([^}]*))?\}\}")


def extract_variables(template_text: str) -> List[Dict[str, Optional[str]]]:
    """Extract ordered unique placeholders from template text.

    Supports ``{{var_name}}`` (required) and ``{{var_name:default}}`` (optional).
    """
    if not isinstance(template_text, str):
        return []
    seen: Dict[str, int] = {}
    variables: List[Dict[str, Optional[str]]] = []
    for match in PLACEHOLDER_RE.finditer(template_text):
        name = match.group(1).strip()
        raw_default = match.group(2)
        default = raw_default.strip() if raw_default is not None else None
        if name not in seen:
            seen[name] = len(variables)
            variables.append({
                "name": name,
                "default": default,
                "required": default is None,
            })
        elif default is not None and variables[seen[name]]["default"] is None:
            variables[seen[name]]["default"] = default
            variables[seen[name]]["required"] = False
    return variables


def render_template(template_text: str, values: Optional[Dict[str, Any]] = None) -> str:
    """Substitute ``{{variable}}`` placeholders safely in a single pass.

    Raises ValueError listing any missing required variables.
    """
    if not isinstance(template_text, str) or not template_text.strip():
        raise ValueError("Template text cannot be empty.")
    values = values or {}
    variables = extract_variables(template_text)
    resolved: Dict[str, str] = {}
    missing: List[str] = []

    for var in variables:
        name = str(var["name"])
        default = var["default"]
        raw_val = values.get(name)
        text_val = "" if raw_val is None else str(raw_val)
        if text_val != "":
            resolved[name] = text_val
        elif default is not None:
            resolved[name] = str(default)
        else:
            missing.append(name)

    if missing:
        raise ValueError(f"Missing required variable(s): {', '.join(missing)}")

    return PLACEHOLDER_RE.sub(lambda m: resolved[m.group(1).strip()], template_text)


@dataclass
class PromptTemplate:
    """A reusable user prompt template with dynamic variable placeholders."""
    id: str
    name: str
    category: str = "General"
    description: str = ""
    template_text: str = ""
    variables: List[Dict[str, Optional[str]]] = field(default_factory=list)
    is_builtin: bool = False
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())
    versions: List[Dict[str, str]] = field(default_factory=list)

    def __post_init__(self):
        self.variables = extract_variables(self.template_text)

    def to_dict(self) -> Dict[str, Any]:
        self.variables = extract_variables(self.template_text)
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "description": self.description,
            "template_text": self.template_text,
            "variables": self.variables,
            "is_builtin": bool(self.is_builtin),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "versions": list(self.versions),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PromptTemplate":
        if not isinstance(data, dict):
            raise ValueError("Template entry must be a JSON object.")
        now = datetime.now().isoformat()
        return cls(
            id=str(data.get("id") or uuid.uuid4()),
            name=str(data.get("name", "")).strip(),
            category=str(data.get("category") or "General").strip() or "General",
            description=str(data.get("description", "")).strip(),
            template_text=str(data.get("template_text", "")),
            is_builtin=bool(data.get("is_builtin", False)),
            created_at=str(data.get("created_at") or now),
            updated_at=str(data.get("updated_at") or now),
            versions=[dict(v) for v in data.get("versions", []) if isinstance(v, dict) and "template_text" in v],
        )

    def validate(self) -> Tuple[bool, Optional[str]]:
        if not self.id or not isinstance(self.id, str):
            return False, "Template 'id' must be a non-empty string."
        if not self.name or len(self.name.strip()) == 0:
            return False, "Template 'name' cannot be empty."
        if len(self.name) > 80:
            return False, "Template 'name' cannot exceed 80 characters."
        if not self.template_text or len(self.template_text.strip()) == 0:
            return False, "Template 'template_text' cannot be empty."
        return True, None

    def render(self, values: Optional[Dict[str, Any]] = None) -> str:
        return render_template(self.template_text, values)


def validate_variables(template_text: str, values: Optional[Dict[str, Any]] = None) -> List[str]:
    """Return list of required {{variable}} placeholders missing or empty in values."""
    vals = values or {}
    missing: List[str] = []
    for var in extract_variables(template_text):
        name = var.get("name") or ""
        default = var.get("default")
        if default is not None:
            continue
        raw = vals.get(name)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            missing.append(name)
    return missing


def diff_versions(old_text: str, new_text: str, from_label: str = "previous", to_label: str = "current") -> str:
    """Return a unified diff preview between two template versions."""
    return "".join(
        difflib.unified_diff(
            (old_text or "").splitlines(keepends=True),
            (new_text or "").splitlines(keepends=True),
            fromfile=from_label,
            tofile=to_label,
        )
    )


BUILTIN_TEMPLATES: List[PromptTemplate] = [
    PromptTemplate(
        id="code_review",
        name="Code Review",
        category="Coding",
        description="Structured code review for bugs, security, and readability.",
        template_text=(
            "Review the following {{language:Python}} code focusing on {{focus:bugs, security, and readability}}.\n"
            "Provide concrete fixes for any issues found:\n\n"
            "```{{language:Python}}\n{{code}}\n```"
        ),
        is_builtin=True,
    ),
    PromptTemplate(
        id="bug_triage",
        name="Bug Triage & Fix",
        category="Debugging",
        description="Diagnose root cause and fix an error trace or bug report.",
        template_text=(
            "I am debugging a {{language:Python}} issue.\n"
            "Error message / symptom: {{error_message}}\n"
            "Additional context: {{context:None provided}}\n\n"
            "Explain the likely root cause and provide a minimal, safe fix."
        ),
        is_builtin=True,
    ),
    PromptTemplate(
        id="email_draft",
        name="Email Draft",
        category="Writing",
        description="Compose a clear, well-structured email with desired tone.",
        template_text=(
            "Draft a {{tone:professional}} email to {{recipient}} about: {{topic}}.\n"
            "Key points to include: {{key_points:Keep it concise and polite}}."
        ),
        is_builtin=True,
    ),
    PromptTemplate(
        id="summarize",
        name="Text Summarizer",
        category="Analysis",
        description="Condense an article, document, or notes into key takeaways.",
        template_text=(
            "Summarize the following text in {{format:bullet points}} "
            "(length: {{length:concise}}):\n\n{{text}}"
        ),
        is_builtin=True,
    ),
    PromptTemplate(
        id="study_notes",
        name="Study Notes",
        category="Study",
        description="Create structured study notes and quick recall questions.",
        template_text=(
            "Create {{level:intermediate}}-level study notes on {{topic}}.\n"
            "Include core concepts, a simple analogy, common pitfalls, and 3 self-test questions."
        ),
        is_builtin=True,
    ),
    PromptTemplate(
        id="unit_tests",
        name="Unit Test Generator",
        category="Coding",
        description="Generate edge-case unit tests for a function or module.",
        template_text=(
            "Write {{framework:pytest}} unit tests in {{language:Python}} covering happy paths "
            "and edge cases for:\n\n```{{language:Python}}\n{{code}}\n```"
        ),
        is_builtin=True,
    ),
]


class PromptLibraryManager:
    """Manages built-in and user-created prompt templates stored locally."""

    def __init__(self, filepath: str = PROMPTS_FILE):
        self.filepath = filepath
        self._builtin: Dict[str, PromptTemplate] = {t.id: t for t in BUILTIN_TEMPLATES}
        self._custom: Dict[str, PromptTemplate] = {}
        self.load()

    def load(self):
        """Load custom templates from local JSON file."""
        self._custom.clear()
        if not os.path.exists(self.filepath):
            return
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                raw = json.load(f)
            items = raw.get("templates", raw) if isinstance(raw, dict) else raw
            if not isinstance(items, list):
                return
            for item in items:
                try:
                    tpl = PromptTemplate.from_dict(item)
                    tpl.is_builtin = False
                    ok, _ = tpl.validate()
                    if ok and tpl.id not in self._builtin:
                        self._custom[tpl.id] = tpl
                except Exception:
                    continue
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass

    def save(self):
        """Atomically persist custom templates to disk."""
        abs_path = os.path.abspath(self.filepath)
        parent = os.path.dirname(abs_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = f"{abs_path}.tmp"
        payload = {
            "schema_version": SCHEMA_VERSION,
            "templates": [t.to_dict() for t in self._custom.values()],
        }
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, abs_path)

    def list_templates(self, category: Optional[str] = None,
                       query: Optional[str] = None) -> List[PromptTemplate]:
        """List all templates optionally filtered by category and search query."""
        all_items = list(self._builtin.values()) + list(self._custom.values())
        cat_norm = (category or "").strip().lower()
        q_norm = (query or "").strip().lower()

        filtered = []
        for tpl in all_items:
            if cat_norm and cat_norm not in ("all", "sabhi") and tpl.category.lower() != cat_norm:
                continue
            if q_norm:
                haystack = f"{tpl.name} {tpl.category} {tpl.description} {tpl.template_text}".lower()
                if q_norm not in haystack:
                    continue
            filtered.append(tpl)
        return filtered

    def get_template(self, identifier: str) -> Optional[PromptTemplate]:
        """Find a template by exact ID, exact name (case-insensitive), or prefix/slug."""
        if not identifier or not isinstance(identifier, str):
            return None
        key = identifier.strip()
        if key in self._builtin:
            return self._builtin[key]
        if key in self._custom:
            return self._custom[key]

        key_lower = key.lower()
        key_slug = key_lower.replace(" ", "_")
        all_items = list(self._builtin.values()) + list(self._custom.values())
        for tpl in all_items:
            if tpl.name.lower() == key_lower or tpl.id.lower() == key_slug:
                return tpl
        matches = [t for t in all_items if t.name.lower().startswith(key_lower)]
        return matches[0] if len(matches) == 1 else None

    def create_template(self, name: str, template_text: str, category: str = "General",
                        description: str = "", template_id: Optional[str] = None) -> PromptTemplate:
        """Validate, add, and persist a new custom template."""
        tid = (template_id or "").strip() or f"custom_{uuid.uuid4().hex[:8]}"
        if tid in self._builtin or tid in self._custom:
            raise ValueError(f"Template id '{tid}' already exists.")
        tpl = PromptTemplate(
            id=tid,
            name=name.strip(),
            category=category.strip() or "General",
            description=description.strip(),
            template_text=template_text,
            is_builtin=False,
        )
        ok, err = tpl.validate()
        if not ok:
            raise ValueError(err)
        self._custom[tpl.id] = tpl
        self.save()
        return tpl

    def update_template(self, template_id: str, name: Optional[str] = None,
                        template_text: Optional[str] = None, category: Optional[str] = None,
                        description: Optional[str] = None) -> PromptTemplate:
        """Update an existing custom template and persist."""
        if template_id in self._builtin:
            raise PermissionError("Built-in starter templates cannot be modified directly.")
        tpl = self._custom.get(template_id)
        if not tpl:
            raise KeyError(f"Custom template '{template_id}' not found.")

        new_text = tpl.template_text if template_text is None else template_text
        history = list(tpl.versions)
        if new_text != tpl.template_text:
            history.append({"template_text": tpl.template_text, "updated_at": tpl.updated_at})

        updated = PromptTemplate(
            id=tpl.id,
            name=tpl.name if name is None else name.strip(),
            category=tpl.category if category is None else (category.strip() or "General"),
            description=tpl.description if description is None else description.strip(),
            template_text=new_text,
            is_builtin=False,
            created_at=tpl.created_at,
            updated_at=datetime.now().isoformat(),
            versions=history,
        )
        ok, err = updated.validate()
        if not ok:
            raise ValueError(err)
        self._custom[template_id] = updated
        self.save()
        return updated

    def delete_template(self, template_id: str) -> bool:
        """Delete a custom template and persist."""
        if template_id in self._builtin:
            raise PermissionError("Built-in starter templates cannot be deleted.")
        if template_id not in self._custom:
            return False
        del self._custom[template_id]
        self.save()
        return True

    def rollback_version(self, template_id: str, index: int = -1) -> PromptTemplate:
        """Restore a prior saved version of a custom template."""
        if template_id in self._builtin:
            raise PermissionError("Built-in starter templates cannot be rolled back.")
        tpl = self._custom.get(template_id)
        if not tpl:
            raise KeyError(f"Custom template '{template_id}' not found.")
        if not tpl.versions:
            raise ValueError(f"Template '{template_id}' has no saved prior versions.")
        target = tpl.versions[index]
        restored = PromptTemplate(
            id=tpl.id,
            name=tpl.name,
            category=tpl.category,
            description=tpl.description,
            template_text=target["template_text"],
            is_builtin=False,
            created_at=tpl.created_at,
            updated_at=datetime.now().isoformat(),
            versions=tpl.versions[:index] if index == -1 else [v for i, v in enumerate(tpl.versions) if i != index],
        )
        self._custom[template_id] = restored
        self.save()
        return restored

    def render(self, identifier: str, values: Optional[Dict[str, Any]] = None, strict: bool = False) -> str:
        """Locate template by ID or name and render with variable values."""
        tpl = self.get_template(identifier)
        if not tpl:
            raise KeyError(f"Prompt template '{identifier}' not found.")
        if strict:
            missing = validate_variables(tpl.template_text, values)
            if missing:
                raise ValueError(f"Missing required template variable(s): {', '.join(missing)}")
        return tpl.render(values)

    def export_to_file(self, path: str, include_builtin: bool = False) -> int:
        """Export templates to a JSON bundle file. Returns count exported."""
        items = self.list_templates() if include_builtin else list(self._custom.values())
        payload = {
            "schema_version": SCHEMA_VERSION,
            "exported_at": datetime.now().isoformat(),
            "templates": [t.to_dict() for t in items],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        return len(items)

    def import_from_file(self, path: str) -> Tuple[int, List[str]]:
        """Import and validate templates from a JSON bundle or list."""
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        if isinstance(raw, dict):
            if "templates" not in raw or not isinstance(raw["templates"], list):
                raise ValueError("Invalid template bundle: expected a 'templates' list.")
            items = raw["templates"]
        elif isinstance(raw, list):
            items = raw
        else:
            raise ValueError("Invalid JSON format: expected an object or list of templates.")

        imported = 0
        errors: List[str] = []
        for idx, item in enumerate(items):
            try:
                tpl = PromptTemplate.from_dict(item)
                tpl.is_builtin = False
                ok, err = tpl.validate()
                if not ok:
                    errors.append(f"Item {idx + 1}: {err}")
                    continue
                if tpl.id in self._builtin or tpl.id in self._custom:
                    tpl.id = f"custom_{uuid.uuid4().hex[:8]}"
                self._custom[tpl.id] = tpl
                imported += 1
            except Exception as exc:
                errors.append(f"Item {idx + 1}: {exc}")

        if imported > 0:
            self.save()
        return imported, errors
