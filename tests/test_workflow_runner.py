"""Unit and Desktop GUI tests for Multi-Step Prompt Chaining & Workflow Pipeline Builder."""
import json
import os
import threading
import time
import tkinter as tk
import types
from unittest.mock import patch
import pytest

from desktop_app import JugnuApp
from personas import PersonaManager
from strings import STRINGS
from workflow_runner import (
    BUILTIN_WORKFLOWS,
    WorkflowDefinition,
    WorkflowManager,
    WorkflowRunner,
    WorkflowStep,
    render_step_prompt,
)


# ---------------------------------------------------------------------------
# Variable Chaining & Validation Tests
# ---------------------------------------------------------------------------

def test_render_step_prompt_and_single_pass_safety():
    step1_prompt = render_step_prompt("Analyze: {{input}}", "def add(a,b): return a+b", [], 0)
    assert step1_prompt == "Analyze: def add(a,b): return a+b"

    # Output from step 1 contains literal {{input}} which must NOT be re-expanded
    outputs = ["Found edge case {{input}} in line 1"]
    step2_prompt = render_step_prompt(
        "Fix for:\n{{input}}\nNotes:\n{{step_1_output}}\nPrev:\n{{prev_output}}",
        "def add(a,b): return a+b",
        outputs,
        1,
    )
    assert "def add(a,b): return a+b" in step2_prompt
    assert "Found edge case {{input}} in line 1" in step2_prompt


def test_workflow_validation_errors():
    # Empty workflow
    ok, err = WorkflowDefinition(id="w1", name="Empty", steps=[]).validate()
    assert not ok and "at least one step" in err

    # Empty step name
    ok, err = WorkflowDefinition(id="w2", name="Bad", steps=[WorkflowStep("", "hi")]).validate()
    assert not ok and "name" in err

    # Forward step reference in step 1 referencing step 2
    bad_chain = WorkflowDefinition(
        id="w3",
        name="Forward Ref",
        steps=[
            WorkflowStep("S1", "Use {{step_2_output}}"),
            WorkflowStep("S2", "Use {{prev_output}}"),
        ],
    )
    ok, err = bad_chain.validate()
    assert not ok and "step_2_output" in err


def test_builtin_workflows_integrity():
    assert len(BUILTIN_WORKFLOWS) >= 3
    ids = {w.id for w in BUILTIN_WORKFLOWS}
    assert {"code_review_tests", "research_action_plan", "bug_triage_pipeline"}.issubset(ids)
    for wf in BUILTIN_WORKFLOWS:
        ok, err = wf.validate()
        assert ok, err


# ---------------------------------------------------------------------------
# Sequential Execution, Model Overrides, Error Handling & Cancellation Tests
# ---------------------------------------------------------------------------

def test_workflow_runner_sequential_chaining_and_overrides(tmp_path):
    pm = PersonaManager(storage_path=str(tmp_path / "personas.json"))
    wf = WorkflowDefinition(
        id="chain_test",
        name="Chain Test",
        steps=[
            WorkflowStep("Step One", "Analyze: {{input}}", model="mistral:latest", persona_id="senior_reviewer"),
            WorkflowStep("Step Two", "Test from: {{step_1_output}} | {{prev_output}}", model="qwen2.5:3b"),
        ],
    )

    calls = []

    def fake_stream(messages, model=None, options=None, **_kwargs):
        calls.append((model, messages[0]["content"], messages[-1]["content"]))
        if model == "mistral:latest":
            yield {"delta": "Bug: ", "done": False}
            yield {"delta": "null input", "done": True}
        else:
            yield {"delta": "def test_null(): pass", "done": True}

    events = []
    done_ev = threading.Event()
    final_outputs = []

    def on_comp(outputs):
        final_outputs.extend(outputs)
        done_ev.set()

    with patch("workflow_runner.stream_chat", side_effect=fake_stream):
        runner = WorkflowRunner(
            workflow=wf,
            initial_input="foo()",
            persona_manager=pm,
            on_step_started=lambda i, _s: events.append(("start", i)),
            on_chunk=lambda i, d: events.append(("chunk", i, d)),
            on_step_completed=lambda i, _s, out: events.append(("done", i, out)),
            on_pipeline_completed=on_comp,
        )
        runner.start()
        assert done_ev.wait(timeout=3.0)
        runner.join(timeout=1.0)

    assert not runner.is_running
    assert runner.step_statuses == ["done", "done"]
    assert final_outputs == ["Bug: null input", "def test_null(): pass"]
    assert calls[0][0] == "mistral:latest"
    assert "Principal Software Engineer" in calls[0][1]  # Persona injected
    assert calls[0][2] == "Analyze: foo()"
    assert calls[1][0] == "qwen2.5:3b"
    assert calls[1][2] == "Test from: Bug: null input | Bug: null input"
    assert ("start", 0) in events and ("done", 0, "Bug: null input") in events


def test_workflow_runner_cancellation_mid_pipeline():
    wf = WorkflowDefinition(
        id="cancel_wf",
        name="Cancelable",
        steps=[
            WorkflowStep("Step 1", "{{input}}"),
            WorkflowStep("Step 2", "{{prev_output}}"),
        ],
    )
    cancelled_at = []
    cancel_ev = threading.Event()
    step1_started = threading.Event()

    def slow_stream(_messages, **_kwargs):
        step1_started.set()
        for i in range(20):
            yield {"delta": f"tok{i} ", "done": False}
            time.sleep(0.02)
        yield {"delta": "", "done": True}

    with patch("workflow_runner.stream_chat", side_effect=slow_stream):
        runner = WorkflowRunner(
            workflow=wf,
            initial_input="hello",
            on_cancelled=lambda idx: (cancelled_at.append(idx), cancel_ev.set()),
        )
        runner.start()
        assert step1_started.wait(timeout=2.0)
        runner.cancel()
        assert cancel_ev.wait(timeout=2.0)
        runner.join(timeout=1.0)

    assert not runner.is_running
    assert cancelled_at == [0]
    assert runner.step_statuses == ["cancelled", "pending"]


def test_workflow_runner_error_stops_pipeline():
    wf = WorkflowDefinition(
        id="err_wf",
        name="Error WF",
        steps=[
            WorkflowStep("Step 1", "{{input}}"),
            WorkflowStep("Step 2", "{{prev_output}}"),
        ],
    )
    err_ev = threading.Event()
    errors = []

    def fail_stream(_messages, **_kwargs):
        yield {"error": "connection", "detail": "Ollama unreachable", "done": True}

    with patch("workflow_runner.stream_chat", side_effect=fail_stream):
        runner = WorkflowRunner(
            workflow=wf,
            initial_input="hi",
            on_error=lambda idx, msg: (errors.append((idx, msg)), err_ev.set()),
        )
        runner.start()
        assert err_ev.wait(timeout=2.0)
        runner.join(timeout=1.0)

    assert errors == [(0, "Ollama unreachable")]
    assert runner.step_statuses == ["error", "pending"]


# ---------------------------------------------------------------------------
# Persistence & JSON Import / Export Tests
# ---------------------------------------------------------------------------

def test_workflow_manager_crud_and_import_export(tmp_path):
    store = str(tmp_path / "workflows.json")
    mgr = WorkflowManager(filepath=store)
    created = mgr.create_workflow(
        name="Documenter",
        steps=[WorkflowStep("Outline", "Outline: {{input}}"), WorkflowStep("Expand", "Expand: {{prev_output}}")],
        description="Generate docs",
    )
    assert os.path.exists(store)

    # Reload from disk
    mgr2 = WorkflowManager(filepath=store)
    loaded = mgr2.get_workflow("Documenter")
    assert loaded is not None and loaded.id == created.id
    assert len(loaded.steps) == 2

    # Export / Import
    bundle = str(tmp_path / "export_wf.json")
    assert mgr2.export_to_file(bundle, include_builtin=False) == 1

    mgr3 = WorkflowManager(filepath=str(tmp_path / "wf3.json"))
    count, errs = mgr3.import_from_file(bundle)
    assert count == 1 and errs == []
    assert mgr3.get_workflow("Documenter") is not None

    # Built-in protection
    with pytest.raises(PermissionError):
        mgr3.delete_workflow("code_review_tests")

    assert mgr2.delete_workflow(created.id) is True
    assert mgr2.get_workflow(created.id) is None


# ---------------------------------------------------------------------------
# Desktop WorkflowPipelineDialog UI Tests
# ---------------------------------------------------------------------------

_shared_root = None
_shared_app = None


@pytest.fixture
def tk_app(tmp_path, monkeypatch):
    global _shared_root, _shared_app
    monkeypatch.setattr(JugnuApp, "warm_up", lambda self: None)
    monkeypatch.setattr("desktop_app.TTSManager", lambda *a, **k: types.SimpleNamespace(
        available=False, speaking=False, voices=[], stop=lambda: None,
        speak=lambda _t: None, apply_settings=lambda *_a: None, shutdown=lambda: None,
    ))
    if _shared_root is None:
        try:
            _shared_root = tk.Tk()
            _shared_root.withdraw()
        except tk.TclError:
            pytest.skip("No display available for Tk")
        _shared_app = JugnuApp(_shared_root)

    app = _shared_app
    app.workflow_manager = WorkflowManager(filepath=str(tmp_path / "ui_wf.json"))
    app.input_box.delete("1.0", "end")
    yield app, _shared_root

    if getattr(app, "workflow_win", None) and app.workflow_win.winfo_exists():
        app.workflow_win.destroy()


def test_workflow_dialog_run_and_insert_output(tk_app):
    assert not (set(STRINGS["en"]) ^ set(STRINGS["hinglish"]))
    app, root = tk_app
    assert hasattr(app, "workflow_btn") and app.workflow_btn.winfo_exists()

    dlg = app.open_workflow_dialog()
    assert dlg.winfo_exists()

    dlg.input_text.insert("1.0", "print(1/0)")

    def fake_stream(messages, **_kwargs):
        if "Analyze this code" in messages[-1]["content"]:
            yield {"delta": "ZeroDivisionError risk", "done": True}
        elif "Write focused pytest" in messages[-1]["content"]:
            yield {"delta": "def test_div(): pass", "done": True}
        else:
            yield {"delta": "PR Summary: Fixed zero division", "done": True}

    with patch("workflow_runner.stream_chat", side_effect=fake_stream):
        dlg.do_run()
        deadline = time.time() + 3.0
        while time.time() < deadline:
            dlg.poll_ui_queue()
            root.update()
            if dlg._step_statuses == ["done", "done", "done"] and str(dlg.btn_insert["state"]) == "normal":
                break
            time.sleep(0.02)

    assert dlg._step_statuses == ["done", "done", "done"]
    assert dlg._step_outputs[0] == "ZeroDivisionError risk"
    assert dlg._step_outputs[2] == "PR Summary: Fixed zero division"

    # Inspect intermediate step 1 output
    dlg._load_step(0)
    assert "ZeroDivisionError risk" in dlg.output_text.get("1.0", "end-1c")

    # Insert final output into main chat input_box
    dlg.do_insert()
    assert "PR Summary: Fixed zero division" in app.input_box.get("1.0", "end-1c")
