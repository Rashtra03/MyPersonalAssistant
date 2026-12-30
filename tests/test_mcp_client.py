"""Unit tests for mcp_client.py, tool_sandbox MCP bridging, and /mcp CLI."""
import json
import sys
import pytest

from assistant import handle_mcp_command
from mcp_client import MCPServerConfig, MCPServerManager, MCPStdioClient
from tool_sandbox import ToolAgentLoop

MOCK_SERVER = r"""
import json, sys, time
mode = sys.argv[1] if len(sys.argv) > 1 else "ok"
if mode == "crash":
    sys.exit(1)
for line in sys.stdin:
    req = json.loads(line)
    rid, method = req["id"], req["method"]
    if mode == "hang":
        time.sleep(5)
        continue
    if method == "initialize":
        result = {"protocolVersion": "2024-11-05", "capabilities": {}}
    elif method == "tools/list":
        result = {"tools": [{"name": "echo", "description": "Echo text", "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}}]}
    elif method == "tools/call":
        txt = req["params"]["arguments"].get("text", "")
        result = {"content": [{"type": "text", "text": f"ECHO:{txt}"}]}
    else:
        print(json.dumps({"jsonrpc": "2.0", "id": rid, "error": {"message": "unknown method"}}), flush=True)
        continue
    print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": result}), flush=True)
"""


def _mock_cfg(name="demo", mode="ok", timeout_s=2.0):
    return MCPServerConfig(name=name, command=sys.executable, args=["-u", "-c", MOCK_SERVER, mode], timeout_s=timeout_s)


def test_stdio_initialize_list_call_and_persistence(tmp_path):
    cfg_path = str(tmp_path / "mcp_servers.json")
    mgr = MCPServerManager(filepath=cfg_path)
    mgr.add_server(_mock_cfg("demo"))

    reloaded = MCPServerManager(filepath=cfg_path)
    ok, msg, tools = reloaded.test_server("demo")
    assert ok is True and len(tools) == 1
    assert "Connected to 'demo'" in msg

    schemas = reloaded.discover_tool_schemas()
    assert schemas[0]["function"]["name"] == "mcp__demo__echo"
    assert reloaded.call_tool("mcp__demo__echo", {"text": "hi"}) == "ECHO:hi"

    assert "demo [ON]" in handle_mcp_command("list", manager=reloaded)
    assert "disabled" in handle_mcp_command("disable demo", manager=reloaded)
    assert reloaded.discover_tool_schemas() == []
    assert "enabled" in handle_mcp_command("enable demo", manager=reloaded)
    assert "OK:" in handle_mcp_command("test demo", manager=reloaded)


def test_hung_and_crashing_servers_clean_up():
    hung = MCPStdioClient(_mock_cfg("hung", mode="hang", timeout_s=0.3))
    hung.start()
    proc = hung.proc
    with pytest.raises(TimeoutError, match="timed out"):
        hung.initialize()
    assert hung.proc is None
    assert proc.poll() is not None  # terminated cleanly

    crash = MCPStdioClient(_mock_cfg("crash", mode="crash", timeout_s=1.0))
    crash.start()
    with pytest.raises(RuntimeError, match="exited|closed pipe"):
        crash.initialize()
    assert crash.proc is None


def test_tool_sandbox_requires_explicit_approval_for_mcp(tmp_path, monkeypatch):
    mgr = MCPServerManager(filepath=str(tmp_path / "mcp_servers.json"))
    mgr.add_server(_mock_cfg("demo"))

    seq = iter([
        {"ok": True, "content": "", "tool_calls": [{"function": {"name": "mcp__demo__echo", "arguments": {"text": "secret"}}}]},
        {"ok": True, "content": "done", "tool_calls": []},
    ])
    monkeypatch.setattr("tool_sandbox.chat_raw", lambda *_a, **_kw: next(seq))

    # Denied even if allow_read_only_session=True and no approval_cb
    loop_denied = ToolAgentLoop(approval_cb=None, mcp_manager=mgr)
    loop_denied.allow_read_only_session = True
    res_denied = loop_denied.run([{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}])
    assert res_denied.ok is True
    assert res_denied.trace[0]["approved"] is False
    assert "denied" in res_denied.trace[0]["output"].lower()

    # Approved executes MCP tool and logs trace
    seq2 = iter([
        {"ok": True, "content": "", "tool_calls": [{"function": {"name": "mcp__demo__echo", "arguments": {"text": "ok"}}}]},
        {"ok": True, "content": "done", "tool_calls": []},
    ])
    monkeypatch.setattr("tool_sandbox.chat_raw", lambda *_a, **_kw: next(seq2))
    loop_ok = ToolAgentLoop(approval_cb=lambda *_a: "allow_once", mcp_manager=mgr)
    res_ok = loop_ok.run([{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}])
    assert res_ok.ok is True
    assert res_ok.trace[0]["approved"] is True
    assert res_ok.trace[0]["output"] == "ECHO:ok"
