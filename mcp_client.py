"""Lightweight local stdio JSON-RPC MCP client & server registry for JUGNU.

Supports initialize, tools/list, and tools/call over newline-delimited JSON-RPC
with strict per-request timeouts and guaranteed subprocess cleanup.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

MCP_SERVERS_FILE = "mcp_servers.json"
MCP_PREFIX = "mcp__"
PROTOCOL_VERSION = "2024-11-05"


@dataclass
class MCPServerConfig:
    name: str
    command: str
    args: List[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)
    enabled: bool = True
    timeout_s: float = 5.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "command": self.command,
            "args": list(self.args),
            "env": dict(self.env),
            "enabled": bool(self.enabled),
            "timeout_s": float(self.timeout_s),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MCPServerConfig":
        name = str(data.get("name", "")).strip()
        command = str(data.get("command", "")).strip()
        if not name or not command:
            raise ValueError("MCP server config requires non-empty 'name' and 'command'.")
        return cls(
            name=name,
            command=command,
            args=[str(a) for a in data.get("args", [])],
            env={str(k): str(v) for k, v in (data.get("env") or {}).items()},
            enabled=bool(data.get("enabled", True)),
            timeout_s=max(0.1, float(data.get("timeout_s", 5.0))),
        )


def is_mcp_tool(tool_name: str) -> bool:
    return isinstance(tool_name, str) and tool_name.startswith(MCP_PREFIX)


def parse_mcp_tool_name(prefixed: str) -> Tuple[str, str]:
    rest = prefixed[len(MCP_PREFIX):]
    if "__" not in rest:
        raise ValueError(f"Invalid MCP tool name '{prefixed}'.")
    server, tool = rest.split("__", 1)
    if not server or not tool:
        raise ValueError(f"Invalid MCP tool name '{prefixed}'.")
    return server, tool


def _mcp_to_ollama_schema(server_name: str, tool: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": f"{MCP_PREFIX}{server_name}__{tool.get('name', '')}",
            "description": str(tool.get("description", "")),
            "parameters": tool.get("inputSchema") or {"type": "object", "properties": {}},
        },
    }


class MCPStdioClient:
    """Newline-delimited JSON-RPC 2.0 client over stdio with strict timeouts."""

    def __init__(self, config: MCPServerConfig):
        self.config = config
        self.proc: Optional[subprocess.Popen] = None
        self._responses: queue.Queue = queue.Queue()
        self._reader: Optional[threading.Thread] = None
        self._next_id = 1

    def __enter__(self) -> "MCPStdioClient":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def start(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        env = os.environ.copy()
        env.update(self.config.env)
        self.proc = subprocess.Popen(
            [self.config.command, *self.config.args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
        )
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        try:
            for line in self.proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                    self._responses.put(msg)
                except json.JSONDecodeError:
                    continue
        finally:
            self._responses.put({"__eof__": True})

    def request(self, method: str, params: Optional[Dict[str, Any]] = None,
                timeout: Optional[float] = None) -> Dict[str, Any]:
        if self.proc is None or self.proc.poll() is not None or self.proc.stdin is None:
            raise RuntimeError(f"MCP server '{self.config.name}' is not running.")
        rid = self._next_id
        self._next_id += 1
        payload: Dict[str, Any] = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            payload["params"] = params
        try:
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
        except OSError as exc:
            self.close()
            raise RuntimeError(f"MCP server '{self.config.name}' closed pipe: {exc}") from exc

        limit = timeout if timeout is not None else self.config.timeout_s
        while True:
            try:
                msg = self._responses.get(timeout=limit)
            except queue.Empty as exc:
                self.close()
                raise TimeoutError(f"MCP request '{method}' timed out after {limit}s.") from exc
            if msg.get("__eof__"):
                self.close()
                raise RuntimeError(f"MCP server '{self.config.name}' exited unexpectedly.")
            if msg.get("id") == rid:
                if "error" in msg:
                    err = msg["error"]
                    detail = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                    raise RuntimeError(f"MCP error from '{self.config.name}': {detail}")
                return msg.get("result") or {}

    def initialize(self) -> Dict[str, Any]:
        return self.request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "jugnu", "version": "1.0"},
            },
        )

    def list_tools(self) -> List[Dict[str, Any]]:
        res = self.request("tools/list")
        tools = res.get("tools", [])
        return tools if isinstance(tools, list) else []

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> str:
        res = self.request("tools/call", {"name": name, "arguments": arguments or {}})
        content = res.get("content")
        if isinstance(content, list):
            parts = [str(item.get("text", item)) if isinstance(item, dict) else str(item) for item in content]
            return "\n".join(parts)
        return json.dumps(res, ensure_ascii=False)

    def close(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None:
            return
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream:
                try:
                    stream.close()
                except OSError:
                    pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass


class MCPServerManager:
    """Manages persisted MCP server definitions in mcp_servers.json."""

    def __init__(self, filepath: str = MCP_SERVERS_FILE):
        self.filepath = filepath
        self.servers: Dict[str, MCPServerConfig] = {}
        self.load()

    def load(self) -> None:
        self.servers.clear()
        if not os.path.exists(self.filepath):
            return
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                raw = json.load(f)
            items = raw.get("servers", raw) if isinstance(raw, dict) else raw
            if isinstance(items, list):
                for item in items:
                    try:
                        cfg = MCPServerConfig.from_dict(item)
                        self.servers[cfg.name] = cfg
                    except Exception:
                        continue
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass

    def save(self) -> None:
        abs_path = os.path.abspath(self.filepath)
        parent = os.path.dirname(abs_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp = f"{abs_path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"servers": [s.to_dict() for s in self.servers.values()]}, f, indent=2)
        os.replace(tmp, abs_path)

    def list_servers(self) -> List[MCPServerConfig]:
        return list(self.servers.values())

    def add_server(self, config: MCPServerConfig) -> None:
        self.servers[config.name] = config
        self.save()

    def set_enabled(self, name: str, enabled: bool) -> bool:
        if name not in self.servers:
            return False
        self.servers[name].enabled = bool(enabled)
        self.save()
        return True

    def test_server(self, name: str) -> Tuple[bool, str, List[Dict[str, Any]]]:
        cfg = self.servers.get(name)
        if not cfg:
            return False, f"MCP server '{name}' not found.", []
        try:
            with MCPStdioClient(cfg) as client:
                client.initialize()
                tools = client.list_tools()
            return True, f"Connected to '{name}' ({len(tools)} tool(s)).", tools
        except Exception as exc:
            return False, f"MCP server '{name}' failed: {exc}", []

    def discover_tool_schemas(self) -> List[Dict[str, Any]]:
        schemas: List[Dict[str, Any]] = []
        for cfg in self.servers.values():
            if not cfg.enabled:
                continue
            try:
                with MCPStdioClient(cfg) as client:
                    client.initialize()
                    for tool in client.list_tools():
                        if isinstance(tool, dict) and tool.get("name"):
                            schemas.append(_mcp_to_ollama_schema(cfg.name, tool))
            except Exception:
                continue
        return schemas

    def call_tool(self, prefixed_name: str, arguments: Optional[Dict[str, Any]] = None) -> str:
        server_name, tool_name = parse_mcp_tool_name(prefixed_name)
        cfg = self.servers.get(server_name)
        if not cfg:
            raise ValueError(f"MCP server '{server_name}' not configured.")
        if not cfg.enabled:
            raise PermissionError(f"MCP server '{server_name}' is disabled.")
        with MCPStdioClient(cfg) as client:
            client.initialize()
            return client.call_tool(tool_name, arguments or {})
