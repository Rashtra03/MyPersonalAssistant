"""Full-Duplex Streaming Voice Conversation Mode for JUGNU.

Coordinates VAD + STT (`stt.py`), streaming LLM replies (`core.py`), and
sentence-level TTS playback (`tts.py`) in a deadlock-free state machine:

    IDLE -> LISTENING -> THINKING -> SPEAKING -> (LISTENING | IDLE)
                         \\          /
                          -> INTERRUPTED -> LISTENING

Key guarantees:
- Sentence-level TTS starts as soon as the first sentence boundary arrives
  from the streaming LLM, before the full reply finishes.
- Barge-in interruption cancels the active LLM/TTS turn immediately and
  switches back to LISTENING without holding locks across blocking I/O.
- Gracefully degrades when microphone, STT, or TTS hardware is unavailable.
"""
from __future__ import annotations

import queue
import re
import threading
import time
from typing import Callable, Iterator, Optional

import core
from stt import (
    DEFAULT_SILENCE_THRESHOLD,
    DEFAULT_VAD_ONSET_FRAMES,
    STTManager,
    VoiceActivityDetector,
    compute_rms,
    compute_waveform_bars,
)


class VoiceSessionState:
    """Lifecycle states for a full-duplex voice conversation session."""

    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


class SentenceBuffer:
    """Incrementally extracts complete sentences from streaming text deltas.

    Sentences are emitted as soon as a terminal punctuation mark followed by
    whitespace (or a newline) is observed, so TTS can begin speaking while the
    LLM is still generating subsequent sentences.
    """

    def __init__(self, min_chars: int = 1):
        self.min_chars = max(1, min_chars)
        self._buf = ""

    def feed(self, delta: str) -> list[str]:
        """Append a streaming token chunk and return any completed sentences."""
        if not delta:
            return []
        self._buf += delta
        parts = _SENTENCE_SPLIT_RE.split(self._buf)
        if len(parts) <= 1:
            return []

        complete: list[str] = []
        # Everything except the last segment is complete.
        for candidate in parts[:-1]:
            cleaned = candidate.strip()
            if len(cleaned) >= self.min_chars:
                complete.append(cleaned)
        self._buf = parts[-1]
        return complete

    def flush(self) -> list[str]:
        """Drain any remaining partial sentence at the end of a stream."""
        cleaned = self._buf.strip()
        self._buf = ""
        if len(cleaned) >= self.min_chars:
            return [cleaned]
        return []

    def clear(self):
        self._buf = ""


def _default_build_messages(system_prompt: str, history: list[dict]) -> list[dict]:
    return core.build_messages(system_prompt, history)


class VoiceSession:
    """Thread-safe full-duplex voice conversation controller.

    All blocking operations (`stt.start_listening`, `stt.stop_listening`,
    `tts.speak`, `tts.stop`, `stream_fn`) are executed *outside* internal
    state locks so barge-in and shutdown cannot deadlock worker threads.
    """

    def __init__(
        self,
        stt: Optional[STTManager] = None,
        tts=None,
        stream_fn: Optional[Callable[[list[dict]], Iterator[dict]]] = None,
        build_messages_fn: Optional[Callable[[str, list[dict]], list[dict]]] = None,
        system_prompt: str = "You are JUGNU, a helpful voice assistant. Keep replies concise and conversational.",
        barge_in_threshold: float = DEFAULT_SILENCE_THRESHOLD * 1.4,
        barge_in_onset_frames: int = DEFAULT_VAD_ONSET_FRAMES,
        tts_poll_interval: float = 0.02,
    ):
        self.stt = stt
        self.tts = tts
        self.stream_fn = stream_fn or core.stream_chat
        self.build_messages_fn = build_messages_fn or _default_build_messages
        self.system_prompt = system_prompt
        self.tts_poll_interval = max(0.005, float(tts_poll_interval))

        self.barge_in_vad = VoiceActivityDetector(
            energy_threshold=barge_in_threshold,
            onset_frames=barge_in_onset_frames,
        )

        # Lightweight lock: guards ONLY in-memory scalars/lists, never I/O or callbacks.
        self._lock = threading.Lock()
        self._state = VoiceSessionState.IDLE
        self._active = False
        self._muted = False
        self._turn_id = 0
        self._active_cancel: Optional[threading.Event] = None
        self._barge_in_count = 0
        self._history: list[dict] = []
        self._worker_thread: Optional[threading.Thread] = None
        self._barge_in_monitoring = False

        # Save previous STT callbacks so we restore them cleanly on stop().
        self._saved_stt_callbacks: Optional[tuple] = None

        # Thread-safe event queue for GUI thread polling.
        self.event_queue: queue.Queue = queue.Queue()

        # Optional direct callbacks (invoked outside self._lock).
        self.on_state_change: Optional[Callable[[str], None]] = None
        self.on_transcript: Optional[Callable[[str, str, bool], None]] = None
        self.on_level: Optional[Callable[[float, list[float]], None]] = None
        self.on_error: Optional[Callable[[str], None]] = None

    # ------------------------------------------------------------------
    # Public properties & capability checks
    # ------------------------------------------------------------------

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._active

    @property
    def is_muted(self) -> bool:
        with self._lock:
            return self._muted

    @property
    def barge_in_count(self) -> int:
        with self._lock:
            return self._barge_in_count

    @property
    def history(self) -> list[dict]:
        with self._lock:
            return [dict(m) for m in self._history]

    @property
    def can_listen(self) -> bool:
        if self.stt is None:
            return False
        has_mic = bool(getattr(self.stt, "has_mic", False))
        has_rec = bool(getattr(self.stt, "has_recognizer", False))
        return has_mic and has_rec

    @property
    def can_speak(self) -> bool:
        return bool(self.tts is not None and getattr(self.tts, "available", False))

    def capabilities(self) -> dict:
        """Describe available voice hardware for graceful UI degradation."""
        has_mic = bool(self.stt is not None and getattr(self.stt, "has_mic", False))
        has_stt = bool(self.stt is not None and getattr(self.stt, "has_recognizer", False))
        has_tts = self.can_speak

        if not has_mic:
            msg = "Microphone unavailable. Connect a microphone to use Live Voice Mode."
        elif not has_stt:
            msg = "Offline STT model unavailable. Live Voice listening is disabled."
        elif not has_tts:
            msg = "TTS unavailable. Running in transcript-only mode."
        else:
            msg = "Full-duplex voice ready."

        return {
            "has_mic": has_mic,
            "has_stt": has_stt,
            "has_tts": has_tts,
            "full_duplex": has_mic and has_stt and has_tts,
            "message": msg,
        }

    # ------------------------------------------------------------------
    # Internal event helpers (always called WITHOUT self._lock held)
    # ------------------------------------------------------------------

    def _emit_event(self, event_type: str, payload=None):
        self.event_queue.put((event_type, payload))

    def _set_state(self, new_state: str):
        with self._lock:
            if self._state == new_state:
                return
            self._state = new_state
        self._emit_event("state", new_state)
        cb = self.on_state_change
        if cb:
            try:
                cb(new_state)
            except Exception:
                pass

    def _emit_transcript(self, role: str, text: str, final: bool = False):
        self._emit_event("transcript", {"role": role, "text": text, "final": final})
        cb = self.on_transcript
        if cb:
            try:
                cb(role, text, final)
            except Exception:
                pass

    def _emit_error(self, message: str):
        self._emit_event("error", message)
        cb = self.on_error
        if cb:
            try:
                cb(message)
            except Exception:
                pass

    def _emit_level(self, rms: float, bars: list[float]):
        self._emit_event("level", (rms, bars))
        cb = self.on_level
        if cb:
            try:
                cb(rms, bars)
            except Exception:
                pass

    def _is_turn_cancelled(self, turn_id: int, cancel_event: threading.Event) -> bool:
        if cancel_event.is_set():
            return True
        with self._lock:
            return (not self._active) or (self._turn_id != turn_id)

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def start(self) -> bool:
        """Start continuous full-duplex voice conversation."""
        caps = self.capabilities()
        if not caps["has_mic"] or not caps["has_stt"]:
            self._emit_error(caps["message"])
            return False

        with self._lock:
            if self._active:
                return True
            self._active = True
            self._muted = False
            self._turn_id += 1
            self._active_cancel = None

        self._attach_stt_callbacks()

        if not caps["has_tts"]:
            # Non-fatal degradation: keep listening and streaming transcripts.
            self._emit_error(caps["message"])

        return self._begin_listening()

    def stop(self):
        """Stop session, cancel any active turn, and release audio safely."""
        with self._lock:
            self._active = False
            self._turn_id += 1
            cancel_event = self._active_cancel
            self._active_cancel = None
            worker = self._worker_thread
            self._worker_thread = None

        if cancel_event is not None:
            cancel_event.set()

        self._stop_barge_in_monitor()
        self._stop_tts()
        self._cancel_stt()
        self._restore_stt_callbacks()
        self._set_state(VoiceSessionState.IDLE)

        if worker is not None and worker is not threading.current_thread() and worker.is_alive():
            worker.join(timeout=1.0)

    def shutdown(self):
        """Alias for stop()."""
        self.stop()

    def set_muted(self, muted: bool):
        muted = bool(muted)
        with self._lock:
            self._muted = muted
            active = self._active
            state = self._state
        self._emit_event("muted", muted)
        if not active:
            return
        if muted:
            if state == VoiceSessionState.LISTENING:
                self._cancel_stt()
        else:
            if state == VoiceSessionState.LISTENING:
                self._begin_listening()

    def toggle_mute(self) -> bool:
        new_muted = not self.is_muted
        self.set_muted(new_muted)
        return new_muted

    def clear_history(self):
        with self._lock:
            self._history.clear()

    # ------------------------------------------------------------------
    # STT / Barge-in wiring
    # ------------------------------------------------------------------

    def _attach_stt_callbacks(self):
        if self.stt is None or self._saved_stt_callbacks is not None:
            return
        self._saved_stt_callbacks = (
            getattr(self.stt, "on_result", None),
            getattr(self.stt, "on_level", None),
            getattr(self.stt, "on_error", None),
        )
        self.stt.on_result = self._on_stt_result
        self.stt.on_level = self._on_stt_level
        self.stt.on_error = self._on_stt_error

    def _restore_stt_callbacks(self):
        if self.stt is None or self._saved_stt_callbacks is None:
            return
        on_result, on_level, on_error = self._saved_stt_callbacks
        self.stt.on_result = on_result
        self.stt.on_level = on_level
        self.stt.on_error = on_error
        self._saved_stt_callbacks = None

    def _on_stt_level(self, rms: float, bars: list[float]):
        if not self.is_active or self.is_muted:
            return
        self._emit_level(rms, bars)

    def _on_stt_error(self, msg: str):
        if not self.is_active:
            return
        self._emit_error(msg)

    def _on_stt_result(self, text: str):
        if not self.is_active or self.is_muted:
            return
        cleaned = (text or "").strip()
        if not cleaned:
            # Silence / empty transcription: resume listening cleanly.
            self._begin_listening()
            return
        self.submit_user_text(cleaned)

    def _cancel_stt(self):
        if self.stt is None:
            return
        try:
            self.stt.cancel_listening()
        except Exception:
            pass

    def _stop_tts(self):
        if self.tts is None:
            return
        try:
            self.tts.stop()
        except Exception:
            pass

    def _begin_listening(self) -> bool:
        """Stop barge-in monitor (if running) and start STT listening."""
        with self._lock:
            if not self._active:
                return False
            muted = self._muted

        self._stop_barge_in_monitor()
        self._set_state(VoiceSessionState.LISTENING)
        if muted or self.stt is None:
            return True

        try:
            started = self.stt.start_listening()
        except Exception as exc:
            self._emit_error(f"Could not start listening: {exc}")
            return False

        if not started and not getattr(self.stt, "is_listening", False):
            # If STT rejected start (e.g., mic lost), report gracefully.
            self._emit_error("Microphone is unavailable.")
            self._set_state(VoiceSessionState.IDLE)
            with self._lock:
                self._active = False
            return False
        return True

    def _start_barge_in_monitor(self):
        """Monitor raw microphone chunks for speech onset during THINKING/SPEAKING."""
        capture = getattr(self.stt, "capture", None) if self.stt is not None else None
        if capture is None:
            return
        with self._lock:
            if not self._active or self._barge_in_monitoring:
                return
            self._barge_in_monitoring = True
        self.barge_in_vad.reset()
        try:
            if not capture.is_active():
                capture.start(on_chunk=self.feed_barge_in_chunk)
        except Exception:
            with self._lock:
                self._barge_in_monitoring = False

    def _stop_barge_in_monitor(self):
        with self._lock:
            monitoring = self._barge_in_monitoring
            self._barge_in_monitoring = False
        if not monitoring:
            return
        capture = getattr(self.stt, "capture", None) if self.stt is not None else None
        if capture is None:
            return
        try:
            if capture.is_active():
                capture.stop()
        except Exception:
            pass

    def feed_barge_in_chunk(self, pcm_bytes: bytes) -> bool:
        """Feed a PCM chunk while THINKING/SPEAKING to detect barge-in speech.

        Returns True if barge-in was triggered.
        """
        with self._lock:
            if not self._active or self._muted:
                return False
            if self._state not in (VoiceSessionState.THINKING, VoiceSessionState.SPEAKING):
                return False

        rms = compute_rms(pcm_bytes)
        bars = compute_waveform_bars(pcm_bytes, num_bars=24)
        self._emit_level(rms, bars)

        _, event = self.barge_in_vad.process(pcm_bytes, level=rms)
        if event == "onset":
            return self.barge_in()
        return False

    def barge_in(self) -> bool:
        """Immediately interrupt active LLM/TTS turn and resume listening."""
        with self._lock:
            if not self._active:
                return False
            if self._state not in (VoiceSessionState.THINKING, VoiceSessionState.SPEAKING):
                return False
            self._turn_id += 1
            cancel_event = self._active_cancel
            self._active_cancel = None
            self._barge_in_count += 1
            self._state = VoiceSessionState.INTERRUPTED

        if cancel_event is not None:
            cancel_event.set()

        # Always stop TTS and release the barge-in mic outside locks.
        self._stop_tts()
        self._stop_barge_in_monitor()
        self._emit_event("state", VoiceSessionState.INTERRUPTED)
        cb = self.on_state_change
        if cb:
            try:
                cb(VoiceSessionState.INTERRUPTED)
            except Exception:
                pass
        self._emit_event("barge_in", None)

        return self._begin_listening()

    # ------------------------------------------------------------------
    # Turn execution: streaming LLM + sentence-level TTS
    # ------------------------------------------------------------------

    def submit_user_text(self, text: str) -> bool:
        """Submit a finalized user utterance and run the streaming reply turn."""
        cleaned = (text or "").strip()
        if not cleaned:
            return False

        with self._lock:
            if not self._active:
                return False
            # Cancel any previous turn first.
            prev_cancel = self._active_cancel
            self._turn_id += 1
            turn_id = self._turn_id
            cancel_event = threading.Event()
            self._active_cancel = cancel_event
            self._history.append({"role": "user", "content": cleaned})
            history_snapshot = [dict(m) for m in self._history]

        if prev_cancel is not None:
            prev_cancel.set()

        self._stop_tts()
        self._emit_transcript("user", cleaned, final=True)
        self._set_state(VoiceSessionState.THINKING)

        worker = threading.Thread(
            target=self._run_turn,
            args=(turn_id, cancel_event, history_snapshot),
            name=f"jugnu-voice-turn-{turn_id}",
            daemon=True,
        )
        with self._lock:
            self._worker_thread = worker
        worker.start()
        return True

    def _speak_sentence(self, sentence: str, turn_id: int, cancel_event: threading.Event) -> bool:
        """Send one completed sentence to TTS if available and turn is still live."""
        if not sentence or self._is_turn_cancelled(turn_id, cancel_event):
            return False
        if not self.can_speak:
            return False
        try:
            self.tts.speak(sentence)
            return True
        except Exception as exc:
            self._emit_error(f"TTS error: {exc}")
            return False

    def _run_turn(self, turn_id: int, cancel_event: threading.Event, history_snapshot: list[dict]):
        self._start_barge_in_monitor()

        try:
            messages = self.build_messages_fn(self.system_prompt, history_snapshot)
        except Exception as exc:
            self._emit_error(f"Failed to build prompt: {exc}")
            self._finish_turn(turn_id, cancel_event)
            return

        sentence_buffer = SentenceBuffer()
        full_reply_parts: list[str] = []
        started_speaking = False

        try:
            for chunk in self.stream_fn(messages):
                if self._is_turn_cancelled(turn_id, cancel_event):
                    return

                if not isinstance(chunk, dict):
                    continue

                if chunk.get("error"):
                    detail = chunk.get("detail") or chunk.get("error")
                    self._emit_error(str(detail))
                    break

                delta = chunk.get("delta") or ""
                if delta:
                    full_reply_parts.append(delta)
                    partial_text = "".join(full_reply_parts)
                    self._emit_transcript("assistant", partial_text, final=False)

                    for sentence in sentence_buffer.feed(delta):
                        if self._is_turn_cancelled(turn_id, cancel_event):
                            return
                        if not started_speaking:
                            started_speaking = True
                            self._set_state(VoiceSessionState.SPEAKING)
                        self._speak_sentence(sentence, turn_id, cancel_event)

                if chunk.get("done"):
                    break
        except Exception as exc:
            if not self._is_turn_cancelled(turn_id, cancel_event):
                self._emit_error(f"Streaming error: {exc}")

        if self._is_turn_cancelled(turn_id, cancel_event):
            return

        # Flush any trailing sentence that lacked terminal whitespace/newline.
        for tail in sentence_buffer.flush():
            if self._is_turn_cancelled(turn_id, cancel_event):
                return
            if not started_speaking:
                started_speaking = True
                self._set_state(VoiceSessionState.SPEAKING)
            self._speak_sentence(tail, turn_id, cancel_event)

        full_reply = "".join(full_reply_parts).strip()
        if full_reply:
            with self._lock:
                if self._turn_id == turn_id and self._active:
                    self._history.append({"role": "assistant", "content": full_reply})
            self._emit_transcript("assistant", full_reply, final=True)

        # Wait until TTS finishes reading queued sentences (or barge-in/stop fires).
        if started_speaking and self.can_speak:
            while not self._is_turn_cancelled(turn_id, cancel_event):
                try:
                    still_speaking = bool(self.tts.speaking)
                except Exception:
                    still_speaking = False
                if not still_speaking:
                    break
                time.sleep(self.tts_poll_interval)

        self._finish_turn(turn_id, cancel_event)

    def _finish_turn(self, turn_id: int, cancel_event: threading.Event):
        if self._is_turn_cancelled(turn_id, cancel_event):
            return
        self._stop_barge_in_monitor()
        self._begin_listening()
