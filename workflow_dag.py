"""DAG Workflow Engine with topological validation, branching, parallelism,
retries/backoff, timeouts, persistent JSON checkpoints, and approval gates.
"""
from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from tool_sandbox import READ_ONLY_TOOLS


@dataclass
class DAGNode:
    id: str
    action: Callable[[Dict[str, str]], str]
    name: str = ""
    depends_on: List[str] = field(default_factory=list)
    condition: Optional[Dict[str, Any]] = None
    retries: int = 0
    backoff_s: float = 0.0
    timeout_s: Optional[float] = None
    requires_approval: bool = False
    sensitive_tool: Optional[str] = None

    def needs_approval(self) -> bool:
        return bool(
            self.requires_approval
            or (self.sensitive_tool and self.sensitive_tool not in READ_ONLY_TOOLS)
        )


@dataclass
class DAGRunResult:
    statuses: Dict[str, str]
    outputs: Dict[str, str]
    attempts: Dict[str, int]
    log: List[Dict[str, Any]]
    completed: bool
    paused_at: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "statuses": self.statuses,
            "outputs": self.outputs,
            "attempts": self.attempts,
            "log": self.log,
            "completed": self.completed,
            "paused_at": self.paused_at,
        }


def validate_dag(nodes: List[DAGNode]) -> List[List[str]]:
    """Validate IDs, references, and cycles; return parallel topological layers."""
    if not nodes:
        raise ValueError("DAG must contain at least one node.")
    by_id: Dict[str, DAGNode] = {}
    for n in nodes:
        if not n.id or not n.id.strip():
            raise ValueError("Every DAG node must have a non-empty id.")
        if n.id in by_id:
            raise ValueError(f"Duplicate DAG node id: '{n.id}'.")
        by_id[n.id] = n

    in_deg: Dict[str, int] = {n.id: 0 for n in nodes}
    children: Dict[str, List[str]] = {n.id: [] for n in nodes}
    for n in nodes:
        for dep in n.depends_on:
            if dep not in by_id:
                raise ValueError(f"Node '{n.id}' depends on unknown step '{dep}'.")
            if dep == n.id:
                raise ValueError(f"Cycle detected: node '{n.id}' depends on itself.")
            children[dep].append(n.id)
            in_deg[n.id] += 1
        if n.condition and n.condition.get("step"):
            cstep = str(n.condition["step"])
            if cstep not in by_id:
                raise ValueError(f"Node '{n.id}' condition references unknown step '{cstep}'.")

    layers: List[List[str]] = []
    ready = [nid for nid, d in in_deg.items() if d == 0]
    seen = 0
    while ready:
        layers.append(list(ready))
        next_ready: List[str] = []
        for nid in ready:
            seen += 1
            for ch in children[nid]:
                in_deg[ch] -= 1
                if in_deg[ch] == 0:
                    next_ready.append(ch)
        ready = next_ready

    if seen != len(nodes):
        raise ValueError("Cycle detected in workflow DAG.")
    return layers


def evaluate_condition(cond: Optional[Dict[str, Any]], outputs: Dict[str, str]) -> bool:
    """Evaluate if/else branch condition against prior step outputs."""
    if not cond:
        return True
    val = str(outputs.get(str(cond.get("step", "")), ""))
    matched = True
    if "equals" in cond:
        matched = val.strip() == str(cond["equals"])
    elif "contains" in cond:
        matched = str(cond["contains"]) in val
    elif "regex" in cond:
        matched = re.search(str(cond["regex"]), val) is not None
    return (not matched) if cond.get("negate") else matched


def _save_json_atomic(path: str, payload: Dict[str, Any]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def export_run_log(path: str, result: DAGRunResult) -> str:
    """Export DAG execution timeline and outputs as JSON."""
    _save_json_atomic(path, result.to_dict())
    return path


class WorkflowDAG:
    """Executes validated DAG nodes layer-by-layer with checkpoints and gates."""

    def __init__(self, nodes: List[DAGNode]):
        self.nodes = list(nodes)
        self.layers = validate_dag(self.nodes)
        self._by_id = {n.id: n for n in self.nodes}

    def run(
        self,
        context: Optional[Dict[str, str]] = None,
        checkpoint_path: Optional[str] = None,
        resume: bool = False,
        approval_cb: Optional[Callable[[str, str, Dict[str, str]], bool]] = None,
        on_status: Optional[Callable[[str, str], None]] = None,
        max_workers: int = 4,
    ) -> DAGRunResult:
        statuses: Dict[str, str] = {n.id: "pending" for n in self.nodes}
        outputs: Dict[str, str] = dict(context or {})
        attempts: Dict[str, int] = {n.id: 0 for n in self.nodes}
        log: List[Dict[str, Any]] = []
        paused_at: Optional[str] = None

        if resume and checkpoint_path and os.path.exists(checkpoint_path):
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                ck = json.load(f)
            statuses.update(ck.get("statuses", {}))
            outputs.update(ck.get("outputs", {}))
            attempts.update(ck.get("attempts", {}))
            log = list(ck.get("log", []))

        def _record(nid: str, status: str, detail: str = "") -> None:
            statuses[nid] = status
            log.append({
                "ts": datetime.now(timezone.utc).isoformat(),
                "node": nid,
                "status": status,
                "attempt": attempts.get(nid, 0),
                "detail": detail,
            })
            if on_status:
                on_status(nid, status)
            if checkpoint_path:
                _save_json_atomic(checkpoint_path, {
                    "statuses": statuses,
                    "outputs": outputs,
                    "attempts": attempts,
                    "log": log,
                })

        def _exec_node(node: DAGNode) -> tuple[str, str, str]:
            last_err = ""
            max_tries = max(1, node.retries + 1)
            for attempt in range(1, max_tries + 1):
                attempts[node.id] = attempt
                try:
                    if node.timeout_s:
                        with ThreadPoolExecutor(max_workers=1) as tex:
                            fut = tex.submit(node.action, dict(outputs))
                            out = fut.result(timeout=node.timeout_s)
                    else:
                        out = node.action(dict(outputs))
                    return node.id, "done", str(out)
                except FutureTimeout:
                    last_err = f"Timed out after {node.timeout_s}s"
                except Exception as exc:
                    last_err = str(exc)
                if attempt < max_tries and node.backoff_s > 0:
                    time.sleep(node.backoff_s * (2 ** (attempt - 1)))
            return node.id, "failed", last_err

        for layer in self.layers:
            to_run: List[DAGNode] = []
            for nid in layer:
                if statuses[nid] in ("done", "skipped"):
                    continue
                node = self._by_id[nid]
                if any(statuses[d] in ("failed", "awaiting_approval", "denied") for d in node.depends_on):
                    _record(nid, "skipped", "upstream did not succeed")
                    continue
                if not evaluate_condition(node.condition, outputs):
                    _record(nid, "skipped", "branch condition false")
                    continue
                if node.needs_approval():
                    approved = bool(approval_cb(nid, node.name or nid, dict(outputs))) if approval_cb else False
                    if not approved:
                        paused_at = nid
                        _record(nid, "awaiting_approval", "waiting for human approval")
                        return DAGRunResult(statuses, outputs, attempts, log, completed=False, paused_at=paused_at)
                _record(nid, "running")
                to_run.append(node)

            if not to_run:
                continue
            if len(to_run) == 1:
                nid, st, payload = _exec_node(to_run[0])
                results = [(nid, st, payload)]
            else:
                with ThreadPoolExecutor(max_workers=min(max_workers, len(to_run))) as pool:
                    results = list(pool.map(_exec_node, to_run))

            for nid, st, payload in results:
                if st == "done":
                    outputs[nid] = payload
                    _record(nid, "done")
                else:
                    paused_at = nid
                    _record(nid, "failed", payload)

            if any(st == "failed" for _, st, _ in results):
                return DAGRunResult(statuses, outputs, attempts, log, completed=False, paused_at=paused_at)

        return DAGRunResult(statuses, outputs, attempts, log, completed=True, paused_at=None)
