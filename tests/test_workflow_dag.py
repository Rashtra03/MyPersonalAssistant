"""Unit tests for workflow_dag.py: validation, branching, parallelism, retries, checkpoints, approvals."""
import json
import time
import pytest

from workflow_dag import DAGNode, WorkflowDAG, export_run_log, validate_dag


def test_cycle_and_invalid_references_fail_fast():
    with pytest.raises(ValueError, match="unknown step"):
        validate_dag([DAGNode("a", lambda _: "x", depends_on=["missing"])])

    with pytest.raises(ValueError, match="itself"):
        validate_dag([DAGNode("a", lambda _: "x", depends_on=["a"])])

    with pytest.raises(ValueError, match="Cycle detected"):
        validate_dag([
            DAGNode("a", lambda _: "x", depends_on=["b"]),
            DAGNode("b", lambda _: "x", depends_on=["a"]),
        ])

    with pytest.raises(ValueError, match="condition references unknown step"):
        validate_dag([DAGNode("a", lambda _: "x", condition={"step": "ghost", "equals": "ok"})])

    with pytest.raises(ValueError, match="Duplicate"):
        validate_dag([DAGNode("a", lambda _: "x"), DAGNode("a", lambda _: "y")])


def test_conditional_branching_and_parallelism():
    def slow_branch(_ctx):
        time.sleep(0.12)
        return "branch_ok"

    nodes = [
        DAGNode("root", lambda _: "status: PASS 200"),
        DAGNode("p1", slow_branch, depends_on=["root"]),
        DAGNode("p2", slow_branch, depends_on=["root"]),
        DAGNode("on_pass", lambda ctx: f"yay:{ctx['root']}", depends_on=["root"],
                condition={"step": "root", "regex": r"PASS \d+"}),
        DAGNode("on_fail", lambda _: "nope", depends_on=["root"],
                condition={"step": "root", "contains": "ERROR"}),
    ]
    dag = WorkflowDAG(nodes)
    t0 = time.monotonic()
    res = dag.run()
    elapsed = time.monotonic() - t0

    assert res.completed is True
    assert res.statuses["on_pass"] == "done"
    assert res.statuses["on_fail"] == "skipped"
    assert res.outputs["p1"] == "branch_ok"
    assert res.outputs["p2"] == "branch_ok"
    assert elapsed < 0.22  # p1 and p2 ran in parallel


def test_retries_and_timeout():
    calls = {"n": 0}

    def flaky(_ctx):
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("transient")
        return "recovered"

    res = WorkflowDAG([DAGNode("f", flaky, retries=2, backoff_s=0.01)]).run()
    assert res.completed is True
    assert res.attempts["f"] == 3
    assert res.outputs["f"] == "recovered"

    res_fail = WorkflowDAG([DAGNode("bad", lambda _: (_ for _ in ()).throw(RuntimeError("boom")), retries=1)]).run()
    assert res_fail.completed is False
    assert res_fail.statuses["bad"] == "failed"
    assert res_fail.attempts["bad"] == 2

    res_to = WorkflowDAG([DAGNode("slow", lambda _: time.sleep(0.3), timeout_s=0.05)]).run()
    assert res_to.completed is False
    assert res_to.statuses["slow"] == "failed"


def test_checkpoint_resume_and_approval_gate(tmp_path):
    ck = str(tmp_path / "run.checkpoint.json")
    log_path = str(tmp_path / "run.log.json")
    ran = []

    def make_step(name):
        def _fn(_ctx):
            ran.append(name)
            return f"out_{name}"
        return _fn

    nodes = [
        DAGNode("s1", make_step("s1")),
        DAGNode("s2", make_step("s2"), depends_on=["s1"], sensitive_tool="run_python_snippet"),
        DAGNode("s3", make_step("s3"), depends_on=["s2"]),
    ]
    dag = WorkflowDAG(nodes)

    paused = dag.run(checkpoint_path=ck, approval_cb=lambda *_a: False)
    assert paused.completed is False
    assert paused.paused_at == "s2"
    assert paused.statuses["s1"] == "done"
    assert paused.statuses["s2"] == "awaiting_approval"
    assert ran == ["s1"]

    resumed = dag.run(checkpoint_path=ck, resume=True, approval_cb=lambda *_a: True)
    assert resumed.completed is True
    assert resumed.outputs == {"s1": "out_s1", "s2": "out_s2", "s3": "out_s3"}
    assert ran == ["s1", "s2", "s3"]  # s1 was NOT re-executed on resume

    export_run_log(log_path, resumed)
    saved = json.loads(open(log_path, encoding="utf-8").read())
    assert saved["completed"] is True
    assert saved["statuses"]["s3"] == "done"
