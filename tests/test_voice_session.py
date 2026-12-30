"""Unit tests for Full-Duplex Streaming Voice Conversation Mode (Issue #168)."""
from __future__ import annotations

import math
import struct
import threading
import time

import pytest

from stt import (
    DEFAULT_CHUNK_SIZE,
    FallbackRecognizerBackend,
    MockAudioCapture,
    MockRecognizerBackend,
    STTManager,
)
from voice_session import SentenceBuffer, VoiceSession, VoiceSessionState


def _pcm_tone(amplitude: float, freq: float = 220.0, n: int = DEFAULT_CHUNK_SIZE) -> bytes:
    samples = [
        int(amplitude * 32767.0 * math.sin(2 * math.pi * freq * i / 16000.0))
        for i in range(n)
    ]
    return struct.pack(f"<{n}h", *samples)


def _wait_until(predicate, timeout: float = 2.0, interval: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


class FakeTTS:
    """Thread-safe mock TTS tracking speak/stop calls without real audio hardware."""

    def __init__(self, available: bool = True, speak_delay: float = 0.0):
        self.available = available
        self.speak_delay = speak_delay
        self.spoken: list[str] = []
        self.stop_calls = 0
        self._speaking = False
        self._speak_until = 0.0
        self._lock = threading.Lock()
        self.first_speak_event = threading.Event()

    @property
    def speaking(self) -> bool:
        if not self.available:
            return False
        with self._lock:
            if self._speaking and time.monotonic() >= self._speak_until:
                self._speaking = False
            return self._speaking

    def speak(self, text: str):
        if not self.available or not text:
            return
        with self._lock:
            self.spoken.append(text)
            if self.speak_delay > 0:
                self._speaking = True
                self._speak_until = max(self._speak_until, time.monotonic() + self.speak_delay)
        self.first_speak_event.set()

    def stop(self):
        with self._lock:
            self.stop_calls += 1
            self._speaking = False
            self._speak_until = 0.0


def _make_stt(has_mic: bool = True, has_recognizer: bool = True, mock_text: str = "hello jugnu"):
    capture = MockAudioCapture(amplitude=0.0) if has_mic else False
    recognizer = (
        MockRecognizerBackend(mock_text)
        if has_recognizer
        else FallbackRecognizerBackend("No model")
    )
    return STTManager(capture=capture, recognizer=recognizer)


# ---------------------------------------------------------------------------
# SentenceBuffer tests
# ---------------------------------------------------------------------------

def test_sentence_buffer_streams_complete_sentences_early():
    buf = SentenceBuffer()
    assert buf.feed("Hello ") == []
    assert buf.feed("world") == []
    assert buf.feed(". Second ") == ["Hello world."]
    assert buf.feed("sentence! Third") == ["Second sentence!"]
    assert buf.flush() == ["Third"]
    assert buf.flush() == []


def test_sentence_buffer_handles_newlines_and_empty_deltas():
    buf = SentenceBuffer()
    assert buf.feed("") == []
    assert buf.feed("Line one\nLine two") == ["Line one"]
    assert buf.flush() == ["Line two"]


# ---------------------------------------------------------------------------
# Core VoiceSession state machine & acceptance criteria
# ---------------------------------------------------------------------------

def test_sentence_level_tts_starts_before_llm_stream_finishes():
    """Acceptance criterion: TTS begins on sentence 1 before sentence 2 finishes streaming."""
    stt = _make_stt()
    tts = FakeTTS(available=True, speak_delay=0.05)
    allow_second_sentence = threading.Event()
    stream_finished = threading.Event()

    def streaming_llm(_messages):
        yield {"delta": "First sentence is ready. ", "done": False}
        # Block here until the test verifies TTS already received sentence 1.
        allow_second_sentence.wait(timeout=2.0)
        stream_finished.set()
        yield {"delta": "Second sentence arrives later.", "done": True}

    session = VoiceSession(stt=stt, tts=tts, stream_fn=streaming_llm, tts_poll_interval=0.01)
    states: list[str] = []
    session.on_state_change = states.append

    assert session.start() is True
    assert session.state == VoiceSessionState.LISTENING

    assert session.submit_user_text("Tell me a two-sentence story.") is True
    assert tts.first_speak_event.wait(timeout=1.0), "TTS did not start before stream finished!"
    assert not stream_finished.is_set(), "LLM stream should still be blocked on sentence 2"
    assert tts.spoken == ["First sentence is ready."]
    assert session.state == VoiceSessionState.SPEAKING

    allow_second_sentence.set()
    assert _wait_until(lambda: stream_finished.is_set() and len(tts.spoken) == 2)
    assert tts.spoken == ["First sentence is ready.", "Second sentence arrives later."]
    assert _wait_until(lambda: session.state == VoiceSessionState.LISTENING)

    for expected in (
        VoiceSessionState.LISTENING,
        VoiceSessionState.THINKING,
        VoiceSessionState.SPEAKING,
    ):
        assert expected in states

    session.stop()
    assert session.state == VoiceSessionState.IDLE


def test_barge_in_stops_tts_immediately_without_deadlock():
    """Acceptance criterion: barge-in interrupts active TTS and resumes LISTENING cleanly."""
    stt = _make_stt()
    tts = FakeTTS(available=True, speak_delay=5.0)  # Simulates long ongoing playback
    stream_cancelled = threading.Event()

    def slow_stream(_messages):
        yield {"delta": "I am speaking a very long reply. ", "done": False}
        # Keep yielding slowly until cancelled by barge-in.
        for i in range(50):
            time.sleep(0.05)
            yield {"delta": f"Word {i}. ", "done": False}
        stream_cancelled.set()

    states: list[str] = []
    session = VoiceSession(stt=stt, tts=tts, stream_fn=slow_stream, tts_poll_interval=0.01)
    session.on_state_change = states.append

    assert session.start() is True
    session.submit_user_text("Start talking.")
    assert tts.first_speak_event.wait(timeout=1.0)
    assert session.state == VoiceSessionState.SPEAKING

    # Trigger barge-in via VAD speech onset chunks (simulates user speaking over TTS).
    loud = _pcm_tone(0.5)
    triggered = False
    for _ in range(4):
        if session.feed_barge_in_chunk(loud):
            triggered = True
            break

    assert triggered is True
    assert session.barge_in_count == 1
    assert tts.stop_calls >= 1
    assert not tts.speaking
    assert VoiceSessionState.INTERRUPTED in states
    assert session.state == VoiceSessionState.LISTENING

    # Give the cancelled worker a moment to confirm it exited and did not overwrite state.
    time.sleep(0.15)
    assert not stream_cancelled.is_set()
    assert session.state == VoiceSessionState.LISTENING

    session.stop()
    assert session.state == VoiceSessionState.IDLE


def test_graceful_degradation_without_microphone():
    """Acceptance criterion: no crash when microphone hardware is unavailable."""
    stt = _make_stt(has_mic=False)
    tts = FakeTTS(available=True)
    errors: list[str] = []
    session = VoiceSession(stt=stt, tts=tts)
    session.on_error = errors.append

    caps = session.capabilities()
    assert caps["has_mic"] is False
    assert caps["full_duplex"] is False

    assert session.start() is False
    assert session.state == VoiceSessionState.IDLE
    assert session.is_active is False
    assert errors and "microphone" in errors[0].lower()


def test_graceful_degradation_without_tts():
    """Acceptance criterion: transcript-only mode keeps working when TTS is unavailable."""
    stt = _make_stt(has_mic=True, has_recognizer=True)
    tts = FakeTTS(available=False)
    transcripts: list[tuple[str, str, bool]] = []
    errors: list[str] = []

    def simple_stream(_messages):
        yield {"delta": "Transcript only reply.", "done": True}

    session = VoiceSession(stt=stt, tts=tts, stream_fn=simple_stream)
    session.on_transcript = lambda role, text, final: transcripts.append((role, text, final))
    session.on_error = errors.append

    caps = session.capabilities()
    assert caps["has_mic"] is True
    assert caps["has_tts"] is False
    assert caps["full_duplex"] is False

    assert session.start() is True
    assert any("tts" in e.lower() for e in errors)

    session.submit_user_text("Hello without TTS.")
    assert _wait_until(
        lambda: any(r == "assistant" and final for r, _t, final in transcripts)
    )
    assert tts.spoken == []
    assert _wait_until(lambda: session.state == VoiceSessionState.LISTENING)

    session.stop()


def test_graceful_degradation_without_stt_recognizer():
    stt = _make_stt(has_mic=True, has_recognizer=False)
    tts = FakeTTS(available=True)
    session = VoiceSession(stt=stt, tts=tts)

    assert session.can_listen is False
    assert session.start() is False
    assert session.state == VoiceSessionState.IDLE


def test_mute_prevents_barge_in_and_restores_listening():
    stt = _make_stt()
    tts = FakeTTS(available=True, speak_delay=1.0)
    session = VoiceSession(
        stt=stt,
        tts=tts,
        stream_fn=lambda _m: iter([{"delta": "Speaking now.", "done": True}]),
        tts_poll_interval=0.01,
    )

    assert session.start() is True
    assert session.toggle_mute() is True
    assert session.is_muted is True

    loud = _pcm_tone(0.6)
    session.submit_user_text("Test mute.")
    assert tts.first_speak_event.wait(timeout=1.0)
    assert session.feed_barge_in_chunk(loud) is False
    assert session.feed_barge_in_chunk(loud) is False
    assert session.barge_in_count == 0

    assert session.toggle_mute() is False
    assert session.is_muted is False
    session.stop()


def test_live_voice_dialog_ui_controls_and_transcript():
    """Verify LiveVoiceDialog class contract when desktop_app is importable."""
    try:
        from PySide6.QtWidgets import QApplication
        from desktop_app import LiveVoiceDialog
    except Exception as exc:
        pytest.skip(f"LiveVoiceDialog import unavailable in this environment: {exc}")

    app = QApplication.instance() or QApplication([])

    class DummyApp:
        language = "en"
        live_voice_dialog = None

        def t(self, key, **kwargs):
            from strings import get_string
            return get_string(self.language, key, **kwargs)

    dummy = DummyApp()
    stt = _make_stt(has_mic=True, has_recognizer=True)
    tts = FakeTTS(available=False)
    session = VoiceSession(
        stt=stt,
        tts=tts,
        stream_fn=lambda _m: iter([{"delta": "Hi from live voice.", "done": True}]),
    )
    dialog = LiveVoiceDialog(dummy, session=session)
    assert dialog.start_stop_btn.isEnabled()
    dialog.toggle_session()
    assert session.is_active is True

    session.submit_user_text("Hello JUGNU")
    assert _wait_until(lambda: session.history and len(session.history) >= 2)
    dialog.poll_events()

    transcript = dialog.transcript_view.toPlainText()
    assert "Hello JUGNU" in transcript
    assert "Hi from live voice." in transcript

    dialog.toggle_mute()
    assert session.is_muted is True
    dialog.close()
    assert session.is_active is False
    _ = app
