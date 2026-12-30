"""Example zero-permission sandboxed plugin for JUGNU."""

from __future__ import annotations

from typing import Any, Dict


class WordStatsPlugin:
    """Computes basic text statistics without requiring filesystem or network access."""

    def __init__(self, context: Any = None):
        self.context = context
        self.commands = {
            "/wordstats": {
                "handler": self.handle_wordstats,
                "description": "Analyze word count, characters, and reading time.",
                "usage": "/wordstats <text>",
            }
        }

    def handle_wordstats(self, args: str, context: Dict[str, Any]) -> str:
        text = (args or "").strip()
        if not text:
            return "Usage: `/wordstats <text>`"
        words = len(text.split())
        chars = len(text)
        read_sec = max(1, round((words / 200.0) * 60))
        return (
            f"Word Stats: {words} word(s), {chars} char(s), "
            f"~{read_sec}s reading time."
        )


def create_plugin(context: Any = None) -> WordStatsPlugin:
    return WordStatsPlugin(context=context)
