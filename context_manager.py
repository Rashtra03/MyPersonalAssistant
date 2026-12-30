"""Smart context-window budgeter, token estimator & rolling chat compaction.

Budgets system prompt, memory, RAG chunks, attached files, and chat history
against a target model context window without ever mutating saved history.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from core import show_ollama_model

DEFAULT_CONTEXT_WINDOW = 4096
DEFAULT_RESERVE_TOKENS = 512
_MSG_OVERHEAD = 4
_NUM_CTX_RE = re.compile(r"num_ctx\s+(\d+)")


def estimate_tokens(text: str) -> int:
    """Fast character-based token estimate (~4 chars/token)."""
    if not text:
        return 0
    return (len(text) + 3) // 4


def message_tokens(msg: Dict[str, Any]) -> int:
    return estimate_tokens(str(msg.get("content", ""))) + _MSG_OVERHEAD


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    if not text or max_tokens <= 0:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    limit = max(0, max_tokens * 4 - 3)
    return text[:limit].rstrip() + "..." if limit > 0 else ""


def get_model_context_window(model_name: Optional[str], default: int = DEFAULT_CONTEXT_WINDOW) -> int:
    """Query Ollama /show metadata for context length; fall back to default."""
    if not model_name:
        return default
    try:
        info = show_ollama_model(model_name, timeout=2)
    except Exception:
        return default
    if not isinstance(info, dict):
        return default
    params = str(info.get("parameters", ""))
    match = _NUM_CTX_RE.search(params)
    if match:
        return max(256, int(match.group(1)))
    model_info = info.get("model_info") or {}
    if isinstance(model_info, dict):
        for k, v in model_info.items():
            if k.endswith(".context_length") and isinstance(v, (int, float)):
                return max(256, int(v))
    return default


def summarize_turns(messages: List[Dict[str, Any]], max_tokens: int = 200) -> str:
    """Build a compact deterministic rolling summary without mutating messages."""
    if not messages or max_tokens <= 0:
        return ""
    lines = []
    for m in messages:
        role = str(m.get("role", "user")).capitalize()
        snippet = " ".join(str(m.get("content", "")).split())
        if len(snippet) > 90:
            snippet = snippet[:87].rstrip() + "..."
        lines.append(f"- {role}: {snippet}")
    return truncate_to_tokens("\n".join(lines), max_tokens)


def pack_context(
    system_prompt: str,
    history: List[Dict[str, Any]],
    memory: str = "",
    rag: str = "",
    files: str = "",
    max_tokens: int = DEFAULT_CONTEXT_WINDOW,
    reserve_tokens: int = DEFAULT_RESERVE_TOKENS,
    existing_summary: str = "",
    compact: bool = True,
) -> Dict[str, Any]:
    """Pack prompt sections and recent history strictly within token budget."""
    available = max(0, int(max_tokens) - int(reserve_tokens))
    remaining = available

    def _take(text: str, cap: Optional[int] = None) -> tuple[str, int]:
        nonlocal remaining
        if not text or remaining <= 0:
            return "", 0
        limit = min(remaining, cap) if cap is not None else remaining
        # Account for message framing overhead
        content_limit = max(0, limit - _MSG_OVERHEAD)
        if content_limit <= 0:
            return "", 0
        packed = truncate_to_tokens(text, content_limit)
        cost = estimate_tokens(packed) + _MSG_OVERHEAD if packed else 0
        remaining -= cost
        return packed, cost

    sys_txt, sys_cost = _take(system_prompt)
    mem_txt, mem_cost = _take(memory, cap=max(64, available // 5))
    rag_txt, rag_cost = _take(rag, cap=max(64, available // 4))
    file_txt, file_cost = _take(files, cap=max(64, available // 4))

    messages: List[Dict[str, Any]] = []
    if sys_txt:
        messages.append({"role": "system", "content": sys_txt})
    if mem_txt:
        messages.append({"role": "system", "content": mem_txt})
    if rag_txt:
        messages.append({"role": "system", "content": rag_txt})
    if file_txt:
        messages.append({"role": "system", "content": file_txt})

    # Reserve newest turns verbatim (walking backwards)
    kept_rev: List[Dict[str, Any]] = []
    hist_cost = 0
    split_idx = len(history)
    for idx in range(len(history) - 1, -1, -1):
        orig = history[idx]
        cost = message_tokens(orig)
        if cost <= remaining:
            kept_rev.append({"role": orig.get("role", "user"), "content": str(orig.get("content", ""))})
            remaining -= cost
            hist_cost += cost
            split_idx = idx
        else:
            break

    dropped = history[:split_idx]
    rolling_summary = existing_summary
    sum_cost = 0
    if compact and (dropped or existing_summary) and remaining > _MSG_OVERHEAD + 8:
        prefix = "Summary of earlier turns:\n"
        combined = existing_summary
        if dropped:
            new_sum = summarize_turns(dropped, max_tokens=max(16, remaining - _MSG_OVERHEAD - estimate_tokens(prefix)))
            combined = f"{existing_summary}\n{new_sum}".strip() if existing_summary else new_sum
        summary_cap = max(0, remaining - _MSG_OVERHEAD - estimate_tokens(prefix))
        sum_txt = truncate_to_tokens(combined, summary_cap)
        if sum_txt:
            msg_content = f"{prefix}{sum_txt}"
            msg_cost = estimate_tokens(msg_content) + _MSG_OVERHEAD
            if msg_cost <= remaining:
                rolling_summary = sum_txt
                sum_cost = msg_cost
                remaining -= sum_cost
                messages.append({"role": "system", "content": msg_content})

    # If the very last message alone didn't fit (huge single prompt), truncate a copy safely
    if not kept_rev and history and remaining > _MSG_OVERHEAD:
        last = history[-1]
        clipped = truncate_to_tokens(str(last.get("content", "")), remaining - _MSG_OVERHEAD)
        if clipped:
            msg = {"role": last.get("role", "user"), "content": clipped}
            c = message_tokens(msg)
            kept_rev.append(msg)
            hist_cost += c
            remaining -= c

    messages.extend(reversed(kept_rev))
    total_used = sum(message_tokens(m) for m in messages)

    return {
        "messages": messages,
        "rolling_summary": rolling_summary,
        "dropped_count": len(dropped),
        "budget": {
            "max_tokens": int(max_tokens),
            "reserve_tokens": int(reserve_tokens),
            "available": available,
            "system": sys_cost,
            "memory": mem_cost,
            "rag": rag_cost,
            "files": file_cost,
            "summary": sum_cost,
            "history": hist_cost,
            "total_used": total_used,
            "remaining": max(0, available - total_used),
        },
    }


def format_context_budget(budget: Dict[str, Any]) -> str:
    """Format live context usage breakdown for CLI or desktop display."""
    return (
        f"Context Budget: {budget['total_used']}/{budget['available']} tokens "
        f"(window={budget['max_tokens']}, reserve={budget['reserve_tokens']})\n"
        f"  system={budget['system']}  memory={budget['memory']}  rag={budget['rag']}  "
        f"files={budget['files']}  summary={budget['summary']}  history={budget['history']}  "
        f"remaining={budget['remaining']}"
    )
