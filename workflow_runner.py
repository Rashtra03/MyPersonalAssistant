"""Multi-Step Prompt Chaining & Local AI Pipeline Engine for JUGNU.

Provides:
- WorkflowStep & WorkflowDefinition models supporting {{input}}, {{prev_output}},
  and {{step_N_output}} variable chaining with optional model & persona overrides.
- Built-in starter pipelines and local JSON persistence (workflows.json).
- JSON bundle import/export with schema validation.
- Non-blocking sequential WorkflowRunner executing steps against core.py with live
  step-started, chunk, step-completed, error, and cancellation callbacks.
"""
from __future__ import annotations

import json
import os
import re
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from core import build_messages, chat as ollama_chat, stream_chat


WORKFLOWS_FILE = "workflows.json"
SCHEMA_VERSION = "1.0"
CHAIN_VAR_RE = re.compile(r"\{\{\s*(input|prev_output|step_(\d+)_output)\s*\}\}")


def render_step_prompt(template: str, initial_input: str, step_outputs: List[str],
                       step_index: int) -> str:
    """Safely render step prompt template in a single pass.

    Supports ``{{input}}``, ``{{prev_output}}``, and 1-based ``{{step_N_output}}``.
    """
    prev_out = step_outputs[step_index - 1] if step_index > 0 and step_index - 1 < len(step_outputs) else ""

    def _replace(match: re.Match) -> str:
        key = match.group(1)
        if key == "input":
            return initial_input
        if key == "prev_output":
            return prev_out
        ref_idx = int(match.group(2)) - 1
        if 0 <= ref_idx < step_index and ref_idx < len(step_outputs):
            return step_outputs[ref_idx]
        raise ValueError(f"Step {step_index + 1} references unavailable output '{{{{{key}}}}}'")

    return CHAIN_VAR_RE.sub(_replace, template)


@dataclass
class WorkflowStep:
    """A single step in a multi-step prompt pipeline."""
    name: str
    prompt_template: str
    model: Optional[str] = None
    persona_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "prompt_template": self.prompt_template,
            "model": self.model or None,
            "persona_id": self.persona_id or None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkflowStep":
        if not isinstance(data, dict):
            raise ValueError("Workflow step must be a JSON object.")
        return cls(
            name=str(data.get("name", "")).strip(),
            prompt_template=str(data.get("prompt_template", "")),
            model=str(data["model"]).strip() if data.get("model") else None,
            persona_id=str(data["persona_id"]).strip() if data.get("persona_id") else None,
        )

    def validate(self, step_index: int = 0) -> Tuple[bool, Optional[str]]:
        if not self.name or not self.name.strip():
            return False, f"Step {step_index + 1} 'name' cannot be empty."
        if not self.prompt_template or not self.prompt_template.strip():
            return False, f"Step {step_index + 1} 'prompt_template' cannot be empty."
        for match in CHAIN_VAR_RE.finditer(self.prompt_template):
            if match.group(2) is not None:
                ref_num = int(match.group(2))
                if ref_num < 1 or ref_num > step_index:
                    return False, (
                        f"Step {step_index + 1} cannot reference '{{{{{match.group(1)}}}}}' "
                        "(must reference an earlier step)."
                    )
        return True, None


@dataclass
class WorkflowDefinition:
    """Ordered multi-step workflow definition."""
    id: str
    name: str
    description: str = ""
    steps: List[WorkflowStep] = field(default_factory=list)
    is_builtin: bool = False
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "steps": [s.to_dict() for s in self.steps],
            "is_builtin": bool(self.is_builtin),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkflowDefinition":
        if not isinstance(data, dict):
            raise ValueError("Workflow definition must be a JSON object.")
        raw_steps = data.get("steps", [])
        if not isinstance(raw_steps, list):
            raise ValueError("Workflow 'steps' must be a list.")
        now = datetime.now().isoformat()
        return cls(
            id=str(data.get("id") or uuid.uuid4()),
            name=str(data.get("name", "")).strip(),
            description=str(data.get("description", "")).strip(),
            steps=[WorkflowStep.from_dict(s) for s in raw_steps],
            is_builtin=bool(data.get("is_builtin", False)),
            created_at=str(data.get("created_at") or now),
            updated_at=str(data.get("updated_at") or now),
        )

    def validate(self) -> Tuple[bool, Optional[str]]:
        if not self.id or not isinstance(self.id, str):
            return False, "Workflow 'id' must be a non-empty string."
        if not self.name or not self.name.strip():
            return False, "Workflow 'name' cannot be empty."
        if len(self.name) > 80:
            return False, "Workflow 'name' cannot exceed 80 characters."
        if not self.steps:
            return False, "Workflow must contain at least one step."
        for idx, step in enumerate(self.steps):
            ok, err = step.validate(step_index=idx)
            if not ok:
                return False, err
        return True, None


BUILTIN_WORKFLOWS: List[WorkflowDefinition] = [
    WorkflowDefinition(
        id="code_review_tests",
        name="Code Review & Test Generator",
        description="Analyze code for edge-case bugs, generate pytest unit tests, and draft a PR summary.",
        steps=[
            WorkflowStep(
                name="Analyze Code & Edge Cases",
                prompt_template="Analyze this code for logic errors, security risks, and edge cases:\n\n{{input}}",
            ),
            WorkflowStep(
                name="Generate Unit Tests",
                prompt_template=(
                    "Based on these review findings:\n{{step_1_output}}\n\n"
                    "Write focused pytest unit tests covering the edge cases for:\n{{input}}"
                ),
            ),
            WorkflowStep(
                name="Write PR Summary",
                prompt_template=(
                    "Draft a concise Pull Request summary combining these findings:\n{{step_1_output}}\n\n"
                    "And these generated tests:\n{{prev_output}}"
                ),
            ),
        ],
        is_builtin=True,
    ),
    WorkflowDefinition(
        id="research_action_plan",
        name="Research Summarizer & Action Plan",
        description="Distill complex notes or articles into key takeaways and a concrete action plan.",
        steps=[
            WorkflowStep(
                name="Extract Key Takeaways",
                prompt_template="Summarize the main ideas, key facts, and open questions from:\n\n{{input}}",
            ),
            WorkflowStep(
                name="Build Action Plan",
                prompt_template="Turn these key takeaways into a prioritized, step-by-step action plan:\n\n{{prev_output}}",
            ),
        ],
        is_builtin=True,
    ),
    WorkflowDefinition(
        id="bug_triage_pipeline",
        name="Bug Triage & Regression Guard",
        description="Diagnose root cause from a traceback/bug report and outline a fix + regression check.",
        steps=[
            WorkflowStep(
                name="Diagnose Root Cause",
                prompt_template="Identify the most likely root cause and affected components for:\n\n{{input}}",
            ),
            WorkflowStep(
                name="Propose Fix & Tests",
                prompt_template=(
                    "Original report:\n{{input}}\n\nRoot cause analysis:\n{{prev_output}}\n\n"
                    "Propose a clean minimal fix and list regression checks."
                ),
            ),
        ],
        is_builtin=True,
    ),
]


class WorkflowManager:
    """Manages built-in and custom workflows persisted locally in workflows.json."""

    def __init__(self, filepath: str = WORKFLOWS_FILE):
        self.filepath = filepath
        self._builtin: Dict[str, WorkflowDefinition] = {w.id: w for w in BUILTIN_WORKFLOWS}
        self._custom: Dict[str, WorkflowDefinition] = {}
        self.load()

    def load(self):
        self._custom.clear()
        if not os.path.exists(self.filepath):
            return
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                raw = json.load(f)
            items = raw.get("workflows", raw) if isinstance(raw, dict) else raw
            if not isinstance(items, list):
                return
            for item in items:
                try:
                    wf = WorkflowDefinition.from_dict(item)
                    wf.is_builtin = False
                    ok, _ = wf.validate()
                    if ok and wf.id not in self._builtin:
                        self._custom[wf.id] = wf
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
            "workflows": [w.to_dict() for w in self._custom.values()],
        }
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        os.replace(tmp, abs_path)

    def list_workflows(self) -> List[WorkflowDefinition]:
        return list(self._builtin.values()) + list(self._custom.values())

    def get_workflow(self, identifier: str) -> Optional[WorkflowDefinition]:
        if identifier in self._builtin:
            return self._builtin[identifier]
        if identifier in self._custom:
            return self._custom[identifier]
        low = (identifier or "").strip().lower()
        for wf in self.list_workflows():
            if wf.name.lower() == low:
                return wf
        return None

    def create_workflow(self, name: str, steps: List[WorkflowStep], description: str = "",
                        workflow_id: Optional[str] = None) -> WorkflowDefinition:
        wid = (workflow_id or "").strip() or f"wf_{uuid.uuid4().hex[:8]}"
        if wid in self._builtin or wid in self._custom:
            raise ValueError(f"Workflow id '{wid}' already exists.")
        wf = WorkflowDefinition(
            id=wid,
            name=name.strip(),
            description=description.strip(),
            steps=steps,
            is_builtin=False,
        )
        ok, err = wf.validate()
        if not ok:
            raise ValueError(err)
        self._custom[wf.id] = wf
        self.save()
        return wf

    def update_workflow(self, workflow_id: str, name: str, steps: List[WorkflowStep],
                        description: str = "") -> WorkflowDefinition:
        if workflow_id in self._builtin:
            raise PermissionError("Built-in workflows cannot be modified directly.")
        existing = self._custom.get(workflow_id)
        if not existing:
            raise KeyError(f"Custom workflow '{workflow_id}' not found.")
        updated = WorkflowDefinition(
            id=existing.id,
            name=name.strip(),
            description=description.strip(),
            steps=steps,
            is_builtin=False,
            created_at=existing.created_at,
            updated_at=datetime.now().isoformat(),
        )
        ok, err = updated.validate()
        if not ok:
            raise ValueError(err)
        self._custom[workflow_id] = updated
        self.save()
        return updated

    def delete_workflow(self, workflow_id: str) -> bool:
        if workflow_id in self._builtin:
            raise PermissionError("Built-in workflows cannot be deleted.")
        if workflow_id not in self._custom:
            return False
        del self._custom[workflow_id]
        self.save()
        return True

    def export_to_file(self, path: str, include_builtin: bool = False) -> int:
        items = self.list_workflows() if include_builtin else list(self._custom.values())
        payload = {
            "schema_version": SCHEMA_VERSION,
            "exported_at": datetime.now().isoformat(),
            "workflows": [w.to_dict() for w in items],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        return len(items)

    def import_from_file(self, path: str) -> Tuple[int, List[str]]:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            if "workflows" not in raw or not isinstance(raw["workflows"], list):
                raise ValueError("Invalid workflow bundle: expected a 'workflows' list.")
            items = raw["workflows"]
        elif isinstance(raw, list):
            items = raw
        else:
            raise ValueError("Invalid JSON format: expected an object or list of workflows.")

        imported = 0
        errors: List[str] = []
        for idx, item in enumerate(items):
            try:
                wf = WorkflowDefinition.from_dict(item)
                wf.is_builtin = False
                ok, err = wf.validate()
                if not ok:
                    errors.append(f"Workflow {idx + 1}: {err}")
                    continue
                if wf.id in self._builtin or wf.id in self._custom:
                    wf.id = f"wf_{uuid.uuid4().hex[:8]}"
                self._custom[wf.id] = wf
                imported += 1
            except Exception as exc:
                errors.append(f"Workflow {idx + 1}: {exc}")

        if imported > 0:
            self.save()
        return imported, errors


class WorkflowRunner:
    """Executes multi-step workflow sequentially on a background worker thread."""

    def __init__(self, workflow: WorkflowDefinition, initial_input: str,
                 base_system_prompt: str = "You are JUGNU, a helpful AI assistant.",
                 persona_manager=None, use_streaming: bool = True,
                 on_step_started: Optional[Callable[[int, WorkflowStep], None]] = None,
                 on_chunk: Optional[Callable[[int, str], None]] = None,
                 on_step_completed: Optional[Callable[[int, WorkflowStep, str], None]] = None,
                 on_pipeline_completed: Optional[Callable[[List[str]], None]] = None,
                 on_error: Optional[Callable[[int, str], None]] = None,
                 on_cancelled: Optional[Callable[[int], None]] = None):
        ok, err = workflow.validate()
        if not ok:
            raise ValueError(err)
        self.workflow = workflow
        self.initial_input = initial_input
        self.base_system_prompt = base_system_prompt
        self.persona_manager = persona_manager
        self.use_streaming = use_streaming

        self.on_step_started = on_step_started
        self.on_chunk = on_chunk
        self.on_step_completed = on_step_completed
        self.on_pipeline_completed = on_pipeline_completed
        self.on_error = on_error
        self.on_cancelled = on_cancelled

        self.step_statuses: List[str] = ["pending"] * len(workflow.steps)
        self.step_outputs: List[str] = [""] * len(workflow.steps)
        self._cancel_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        if self.is_running:
            return
        self._cancel_event.clear()
        self._thread = threading.Thread(target=self._run, name="jugnu-workflow", daemon=True)
        self._thread.start()

    def cancel(self):
        self._cancel_event.set()

    def join(self, timeout: Optional[float] = None):
        if self._thread:
            self._thread.join(timeout=timeout)

    def _run_step_inference(self, idx: int, step: WorkflowStep, prompt: str) -> Tuple[Optional[str], Optional[str]]:
        sys_prompt = self.base_system_prompt
        options = None
        if step.persona_id and self.persona_manager is not None:
            persona = self.persona_manager.get_persona(step.persona_id)
            if persona and getattr(persona, "system_prompt", None):
                sys_prompt = persona.system_prompt
                options = {"temperature": persona.temperature}

        messages = build_messages(sys_prompt, [{"role": "user", "content": prompt}])

        if not self.use_streaming:
            res = ollama_chat(messages, model=step.model, options=options)
            if not res.ok:
                return None, res.detail or res.error or "Model request failed"
            return res.answer, None

        chunks: List[str] = []
        for item in stream_chat(messages, model=step.model, options=options):
            if self._cancel_event.is_set():
                return None, "__CANCELLED__"
            if item.get("error"):
                return None, item.get("detail") or item.get("error") or "Streaming error"
            delta = item.get("delta", "")
            if delta:
                chunks.append(delta)
                if self.on_chunk:
                    self.on_chunk(idx, delta)
            if item.get("done"):
                break
        return "".join(chunks).strip(), None

    def _run(self):
        for idx, step in enumerate(self.workflow.steps):
            if self._cancel_event.is_set():
                self.step_statuses[idx] = "cancelled"
                if self.on_cancelled:
                    self.on_cancelled(idx)
                return

            self.step_statuses[idx] = "running"
            if self.on_step_started:
                self.on_step_started(idx, step)

            try:
                prompt = render_step_prompt(step.prompt_template, self.initial_input, self.step_outputs, idx)
                output, err = self._run_step_inference(idx, step, prompt)
            except Exception as exc:
                output, err = None, str(exc)

            if self._cancel_event.is_set() or err == "__CANCELLED__":
                self.step_statuses[idx] = "cancelled"
                if self.on_cancelled:
                    self.on_cancelled(idx)
                return

            if err is not None:
                self.step_statuses[idx] = "error"
                if self.on_error:
                    self.on_error(idx, err)
                return

            self.step_outputs[idx] = output or ""
            self.step_statuses[idx] = "done"
            if self.on_step_completed:
                self.on_step_completed(idx, step, self.step_outputs[idx])

        if self.on_pipeline_completed:
            self.on_pipeline_completed(list(self.step_outputs))
