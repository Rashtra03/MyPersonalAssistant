"""Hands-free local voice wake-word & quick-command router for JUGNU.

Maps spoken phrases prefixed by a configurable wake word (e.g. "Hey Jugnu ...")
to safe, allowlisted local app actions while leaving regular voice dictation
completely untouched.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_WAKE_WORDS: Tuple[str, ...] = (
    "hey jugnu",
    "ok jugnu",
    "okay jugnu",
    "hi jugnu",
)


@dataclass(frozen=True)
class VoiceIntent:
    """Definition of a single safe voice-triggered local action."""

    action: str
    description: str
    phrases: Tuple[str, ...]
    takes_argument: bool = False
    exact_only_phrases: Tuple[str, ...] = ()
    phrase_arguments: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class VoiceCommandMatch:
    """Result of parsing a spoken transcription for wake-word commands."""

    matched: bool
    action: Optional[str] = None
    argument: str = ""
    wake_word: Optional[str] = None
    raw_text: str = ""
    cleaned_text: str = ""

    @property
    def is_command(self) -> bool:
        return self.matched


DEFAULT_INTENTS: Tuple[VoiceIntent, ...] = (
    VoiceIntent(
        action="new_chat",
        description="Start a new conversation",
        phrases=(
            "new chat",
            "start new chat",
            "start a new chat",
            "create new chat",
            "fresh chat",
        ),
    ),
    VoiceIntent(
        action="read_aloud",
        description="Read the latest assistant reply aloud",
        phrases=(
            "read aloud",
            "read last reply",
            "read last message",
            "read response",
            "speak reply",
            "speak last message",
        ),
    ),
    VoiceIntent(
        action="stop_speaking",
        description="Stop active text-to-speech playback",
        phrases=(
            "stop speaking",
            "stop reading",
            "stop audio",
            "be quiet",
            "mute voice",
        ),
    ),
    VoiceIntent(
        action="switch_theme",
        description="Toggle or set light/dark theme",
        phrases=(
            "switch theme",
            "toggle theme",
            "change theme",
            "dark mode",
            "light mode",
            "switch to dark mode",
            "switch to light mode",
        ),
        takes_argument=True,
        phrase_arguments={
            "dark mode": "dark",
            "switch to dark mode": "dark",
            "light mode": "light",
            "switch to light mode": "light",
        },
    ),
    VoiceIntent(
        action="summarize",
        description="Summarize the active conversation or given text",
        phrases=(
            "summarize",
            "give me a summary",
            "tldr",
            "tl dr",
        ),
        exact_only_phrases=(
            "summarize chat",
            "summarize this",
        ),
        takes_argument=True,
    ),
    VoiceIntent(
        action="clear_chat",
        description="Clear the current conversation",
        phrases=(
            "clear chat",
            "clear conversation",
            "reset chat",
        ),
    ),
    VoiceIntent(
        action="toggle_voice",
        description="Toggle voice output on or off",
        phrases=(
            "toggle voice",
            "voice on",
            "voice off",
            "enable voice",
            "disable voice",
        ),
        phrase_arguments={
            "voice on": "on",
            "enable voice": "on",
            "voice off": "off",
            "disable voice": "off",
        },
    ),
    VoiceIntent(
        action="open_tasks",
        description="Open the Automation & Scheduler studio",
        phrases=(
            "open tasks",
            "open automation",
            "show tasks",
            "show schedule",
        ),
    ),
    VoiceIntent(
        action="open_memory",
        description="Open the Memory Manager dialog",
        phrases=(
            "open memory",
            "show memory",
            "manage memory",
        ),
    ),
    VoiceIntent(
        action="open_help",
        description="Show shortcuts and help",
        phrases=(
            "show shortcuts",
            "show help",
            "help",
            "what can you do",
        ),
    ),
)

_PUNCT_EDGE_RE = re.compile(r"^[\s,.:;?!\"'()]+|[\s,.:;?!\"'()]+$")
_MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_spoken_text(text: str) -> str:
    """Lowercase and strip surrounding punctuation/extra whitespace."""
    if not isinstance(text, str):
        return ""
    cleaned = _MULTI_SPACE_RE.sub(" ", text.strip().lower())
    cleaned = _PUNCT_EDGE_RE.sub("", cleaned)
    return cleaned


class VoiceCommandRouter:
    """Configurable wake-word parser and allowlisted local action dispatcher."""

    def __init__(
        self,
        wake_words: Sequence[str] = DEFAULT_WAKE_WORDS,
        *,
        require_wake_word: bool = True,
        intents: Sequence[VoiceIntent] = DEFAULT_INTENTS,
        handlers: Optional[Dict[str, Callable[[VoiceCommandMatch], Any]]] = None,
    ):
        self.wake_words: Tuple[str, ...] = tuple(
            sorted(
                {normalize_spoken_text(w) for w in wake_words if normalize_spoken_text(w)},
                key=len,
                reverse=True,
            )
        )
        self.require_wake_word = bool(require_wake_word)
        self.intents: Tuple[VoiceIntent, ...] = tuple(intents)
        self._allowed_actions = {intent.action for intent in self.intents}
        self._handlers: Dict[str, Callable[[VoiceCommandMatch], Any]] = {}
        if handlers:
            for action, callback in handlers.items():
                self.register_handler(action, callback)

    def register_handler(self, action: str, callback: Callable[[VoiceCommandMatch], Any]) -> None:
        """Register a safe callback for an allowlisted voice intent action."""
        if action not in self._allowed_actions:
            raise ValueError(f"Unknown or disallowed voice action: '{action}'")
        if not callable(callback):
            raise TypeError(f"Handler for '{action}' must be callable.")
        self._handlers[action] = callback

    def set_wake_words(self, wake_words: Iterable[str]) -> None:
        """Update configured wake-word prefixes dynamically."""
        self.wake_words = tuple(
            sorted(
                {normalize_spoken_text(w) for w in wake_words if normalize_spoken_text(w)},
                key=len,
                reverse=True,
            )
        )

    def strip_wake_word(self, text: str) -> Tuple[Optional[str], str]:
        """Check if *text* begins with a configured wake word.

        Returns ``(matched_wake_word, remainder_text)`` or ``(None, original_text)``.
        """
        raw = (text or "").strip()
        if not raw or not self.wake_words:
            return None, raw

        lowered = raw.lower()
        for ww in self.wake_words:
            # Allow optional punctuation/whitespace right after the wake word.
            pattern = rf"^{re.escape(ww)}(?:[\s,.:;?!-]+|$)"
            m = re.match(pattern, lowered)
            if m:
                remainder = raw[m.end():].strip()
                return ww, remainder
        return None, raw

    def parse(self, text: str) -> VoiceCommandMatch:
        """Parse transcribed speech into a :class:`VoiceCommandMatch`.

        If ``require_wake_word`` is True and no wake word is present, returns a
        non-matching result so regular dictation flows through unchanged.
        If a wake word is present but the remainder does not match a known
        intent, returns ``matched=False`` with ``cleaned_text`` set to the
        wake-word-stripped remainder.
        """
        raw = (text or "").strip()
        if not raw:
            return VoiceCommandMatch(matched=False, raw_text=raw, cleaned_text="")

        wake_word, remainder = self.strip_wake_word(raw)
        if self.require_wake_word and wake_word is None:
            return VoiceCommandMatch(matched=False, raw_text=raw, cleaned_text=raw)

        candidate_raw = remainder if wake_word is not None else raw
        candidate = normalize_spoken_text(candidate_raw)
        if not candidate:
            return VoiceCommandMatch(
                matched=False,
                wake_word=wake_word,
                raw_text=raw,
                cleaned_text="",
            )

        # Build phrase lookup sorted longest-first so specific phrases win over short prefixes.
        exact_hits: List[Tuple[int, VoiceIntent, str]] = []
        prefix_hits: List[Tuple[int, VoiceIntent, str, str]] = []

        for intent in self.intents:
            all_exact = intent.phrases + intent.exact_only_phrases
            for phrase in all_exact:
                norm_phrase = normalize_spoken_text(phrase)
                if not norm_phrase:
                    continue
                if candidate == norm_phrase:
                    exact_hits.append((len(norm_phrase), intent, norm_phrase))
                elif (
                    intent.takes_argument
                    and phrase not in intent.exact_only_phrases
                    and candidate.startswith(norm_phrase + " ")
                ):
                    arg_raw = candidate_raw[len(norm_phrase):].strip()
                    arg = normalize_spoken_text(arg_raw)
                    # Avoid hijacking casual sentences for generic phrases without clear intent:
                    # matched phrase boundary is guaranteed by the trailing space.
                    prefix_hits.append((len(norm_phrase), intent, norm_phrase, arg))

        if exact_hits:
            exact_hits.sort(key=lambda item: item[0], reverse=True)
            _, intent, norm_phrase = exact_hits[0]
            arg = intent.phrase_arguments.get(norm_phrase, "")
            return VoiceCommandMatch(
                matched=True,
                action=intent.action,
                argument=arg,
                wake_word=wake_word,
                raw_text=raw,
                cleaned_text=candidate_raw,
            )

        if prefix_hits:
            prefix_hits.sort(key=lambda item: item[0], reverse=True)
            _, intent, norm_phrase, arg = prefix_hits[0]
            if not arg:
                arg = intent.phrase_arguments.get(norm_phrase, "")
            return VoiceCommandMatch(
                matched=True,
                action=intent.action,
                argument=arg,
                wake_word=wake_word,
                raw_text=raw,
                cleaned_text=candidate_raw,
            )

        return VoiceCommandMatch(
            matched=False,
            wake_word=wake_word,
            raw_text=raw,
            cleaned_text=candidate_raw,
        )

    def dispatch(self, text: str) -> Tuple[VoiceCommandMatch, bool, Any]:
        """Parse *text* and invoke the registered safe handler if matched.

        Returns ``(match, executed, handler_result)``.
        """
        match = self.parse(text)
        if not match.matched or not match.action:
            return match, False, None
        handler = self._handlers.get(match.action)
        if handler is None:
            return match, False, None
        return match, True, handler(match)

    def available_commands(self) -> List[Dict[str, Any]]:
        """Return a serializable summary of configured voice commands."""
        return [
            {
                "action": intent.action,
                "description": intent.description,
                "phrases": list(intent.phrases),
                "takes_argument": intent.takes_argument,
            }
            for intent in self.intents
        ]
