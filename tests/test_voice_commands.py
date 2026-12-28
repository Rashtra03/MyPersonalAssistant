"""Unit tests for voice_commands.py and STTManager wake-word command routing."""

from __future__ import annotations

import math
import queue
import struct
import time
from typing import List

import pytest

from stt import MockRecognizerBackend, STTManager
from voice_commands import (
    DEFAULT_INTENTS,
    DEFAULT_WAKE_WORDS,
    VoiceCommandMatch,
    VoiceCommandRouter,
    VoiceIntent,
    normalize_spoken_text,
)


def _tone_pcm(amplitude: float = 0.25, samples: int = 1024) -> bytes:
    vals = [
        max(-32768, min(32767, int(amplitude * 32767 * math.sin(2 * math.pi * 440 * i / 16000))))
        for i in range(samples)
    ]
    return struct.pack(f"<{len(vals)}h", *vals)


# ---------- Parsing & Wake-Word Tests ----------

def test_normalize_spoken_text():
    assert normalize_spoken_text("  Hey, Jugnu!  ") == "hey, jugnu"
    assert normalize_spoken_text("New chat.") == "new chat"
    assert normalize_spoken_text("") == ""


def test_regular_dictation_passes_through_untouched():
    router = VoiceCommandRouter()
    for text in (
        "New chat.",
        "Please summarize this Python script for me.",
        "Switch theme to dark mode.",
        "Hello world, how are you?",
    ):
        match = router.parse(text)
        assert match.matched is False
        assert match.is_command is False
        assert match.wake_word is None
        assert match.cleaned_text == text


@pytest.mark.parametrize(
    "spoken,expected_action,expected_arg",
    [
        ("Hey Jugnu new chat.", "new_chat", ""),
        ("hey jugnu, start a new chat!", "new_chat", ""),
        ("OK Jugnu read aloud.", "read_aloud", ""),
        ("Okay Jugnu stop speaking.", "stop_speaking", ""),
        ("Hi Jugnu switch theme.", "switch_theme", ""),
        ("Hey Jugnu, dark mode.", "switch_theme", "dark"),
        ("Hey Jugnu switch to light mode.", "switch_theme", "light"),
        ("Hey Jugnu switch theme dark.", "switch_theme", "dark"),
        ("Hey Jugnu summarize.", "summarize", ""),
        ("Hey Jugnu summarize this report.", "summarize", "this report"),
        ("Hey Jugnu clear chat.", "clear_chat", ""),
        ("Hey Jugnu voice off.", "toggle_voice", "off"),
        ("Hey Jugnu open tasks.", "open_tasks", ""),
        ("Hey Jugnu open memory.", "open_memory", ""),
        ("Hey Jugnu show shortcuts.", "open_help", ""),
    ],
)
def test_wake_word_intents_match(spoken: str, expected_action: str, expected_arg: str):
    router = VoiceCommandRouter()
    match = router.parse(spoken)
    assert match.matched is True
    assert match.action == expected_action
    assert match.argument == expected_arg
    assert match.wake_word in DEFAULT_WAKE_WORDS


def test_wake_word_with_non_command_strips_prefix_only():
    router = VoiceCommandRouter()
    match = router.parse("Hey Jugnu, write a haiku about rain.")
    assert match.matched is False
    assert match.wake_word == "hey jugnu"
    assert match.cleaned_text == "write a haiku about rain."


def test_custom_wake_word_and_no_wake_word_mode():
    router = VoiceCommandRouter(wake_words=["jarvis"], require_wake_word=True)
    assert router.parse("Hey Jugnu new chat.").matched is False
    assert router.parse("Jarvis, new chat.").matched is True

    direct = VoiceCommandRouter(require_wake_word=False)
    match = direct.parse("Dark mode.")
    assert match.matched is True
    assert match.action == "switch_theme"
    assert match.argument == "dark"


# ---------- Safe Dispatch & Allowlist Tests ----------

def test_dispatch_executes_only_registered_allowlisted_handlers():
    called: List[VoiceCommandMatch] = []
    router = VoiceCommandRouter(
        handlers={
            "new_chat": lambda m: (called.append(m), "created")[1],
            "switch_theme": lambda m: f"theme:{m.argument or 'toggle'}",
        }
    )

    match, executed, result = router.dispatch("Hey Jugnu new chat.")
    assert match.matched is True
    assert executed is True
    assert result == "created"
    assert len(called) == 1

    match2, executed2, result2 = router.dispatch("Hey Jugnu dark mode.")
    assert executed2 is True
    assert result2 == "theme:dark"

    # Known intent without registered handler returns executed=False safely
    match3, executed3, result3 = router.dispatch("Hey Jugnu clear chat.")
    assert match3.matched is True
    assert executed3 is False
    assert result3 is None

    # Disallowed action cannot be registered
    with pytest.raises(ValueError):
        router.register_handler("rm_rf_root", lambda m: None)

    with pytest.raises(TypeError):
        router.register_handler("clear_chat", "not-callable")  # type: ignore[arg-type]


def test_available_commands_summary():
    router = VoiceCommandRouter()
    summary = router.available_commands()
    assert len(summary) == len(DEFAULT_INTENTS)
    actions = {item["action"] for item in summary}
    assert {"new_chat", "read_aloud", "switch_theme", "summarize"}.issubset(actions)


# ---------- STTManager Integration Tests ----------

def _drain_events(q: queue.Queue):
    events = []
    while not q.empty():
        events.append(q.get_nowait())
    return events


def test_stt_manager_routes_voice_command_without_emitting_result():
    router = VoiceCommandRouter()
    commands_seen: List[VoiceCommandMatch] = []
    results_seen: List[str] = []

    stt = STTManager(
        capture=False,
        recognizer=MockRecognizerBackend("hey jugnu new chat"),
        command_router=router,
    )
    stt.on_command = commands_seen.append
    stt.on_result = results_seen.append
    stt.audio_buffer.push(_tone_pcm(), is_speech=True, event="onset")
    stt._transcribe_worker()

    events = _drain_events(stt.event_queue)
    event_types = [t for t, _ in events]
    assert "command" in event_types
    assert "result" not in event_types
    assert len(commands_seen) == 1
    assert commands_seen[0].action == "new_chat"
    assert results_seen == []


def test_stt_manager_preserves_regular_dictation_with_router():
    router = VoiceCommandRouter()
    commands_seen: List[VoiceCommandMatch] = []
    results_seen: List[str] = []

    stt = STTManager(
        capture=False,
        recognizer=MockRecognizerBackend("hello this is regular dictation"),
        command_router=router,
    )
    stt.on_command = commands_seen.append
    stt.on_result = results_seen.append
    stt.audio_buffer.push(_tone_pcm(), is_speech=True, event="onset")
    stt._transcribe_worker()

    events = _drain_events(stt.event_queue)
    result_events = [d for t, d in events if t == "result"]
    assert commands_seen == []
    assert results_seen == ["Hello this is regular dictation."]
    assert result_events == ["Hello this is regular dictation."]


def test_stt_manager_strips_wake_word_for_dictated_prompt():
    router = VoiceCommandRouter()
    stt = STTManager(
        capture=False,
        recognizer=MockRecognizerBackend("hey jugnu explain binary search"),
        command_router=router,
    )
    stt.audio_buffer.push(_tone_pcm(), is_speech=True, event="onset")
    stt._transcribe_worker()

    events = _drain_events(stt.event_queue)
    result_events = [d for t, d in events if t == "result"]
    assert result_events == ["explain binary search."]
