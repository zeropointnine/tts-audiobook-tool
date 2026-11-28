from __future__ import annotations

import re
import time

from tts_audiobook_tool.l import L


class ChatTtsLog:
    """
    Per-turn voice chat TTS log: one line per chunk start, completion, or
    failure, a line when the worker holds text back, and a turn summary.

    The lines answer, per chunk: why the worker woke, how long it waited for
    text, which chunking policy applied and with what result, and whether the
    audio buffer ran dry before the chunk's audio was queued.

    Used from the TTS worker thread only, except summary(), which runs after
    the worker has finished.
    """

    def __init__(self) -> None:
        self._free_since = time.monotonic()
        self._index = 0
        self._started_at = 0.0
        self._synthesized_at: float | None = None
        self._queued_at: float | None = None
        self._audio = 0.0
        self._runway: float | None = None
        self._gap: float | None = None
        self._last_hold: str | None = None
        # Streaming TTS: whether any audio of this turn has been queued, and
        # how many pieces of the current chunk have
        self._turn_audio_started = False
        self._chunk_pieces = 0

        self._chunks = 0
        self._failures = 0
        self._cuts = 0
        self._no_cuts = 0
        self._holds = 0
        self._audio_total = 0.0
        self._synth_total = 0.0
        self._gaps: list[float] = []
        # From chunk 1's start until its audio is heard; set from the audio thread
        self.first_audio_seconds: float | None = None

    def hold(self, waiting_for: str, trigger: str | None, buffer: float | None, words: int,
             recheck_after: float | None) -> None:
        """Log that buffered text is held back. Repeats are logged once per idle period."""
        if waiting_for == self._last_hold:
            return
        self._last_hold = waiting_for
        self._holds += 1
        parts = [f"waiting for {waiting_for}", f"policy={policy_label(trigger)}"]
        if buffer is not None:
            parts.append(f"buffer={buffer:.2f}s")
        parts.append(f"buffered={words} words")
        if recheck_after is not None:
            parts.append(f"recheck in {recheck_after:.2f}s")
        L.i("[chat] tts hold | " + " | ".join(parts))

    def chunk_start(self, *, text: str, source: str, trigger: str | None, cut: bool,
                    wake: str, buffer: float) -> None:
        """Log a chunk about to be synthesized; trigger is None for the normal policy."""
        now = time.monotonic()
        self._index += 1
        self._started_at = now
        self._synthesized_at = self._queued_at = None
        self._audio = 0.0
        self._runway = self._gap = None
        self._last_hold = None
        self._chunk_pieces = 0
        if trigger is not None:
            if cut:
                self._cuts += 1
            else:
                self._no_cuts += 1
        L.i(
            f"[chat] tts chunk {self._index} start | wake={wake} | waited={now - self._free_since:.2f}s | "
            f"buffer={buffer:.2f}s | policy={policy_label(trigger, cut)} | source={source} | "
            f"words={len(text.split())} | text='{_preview(text)}'"
        )

    def synthesized(self) -> None:
        self._synthesized_at = time.monotonic()

    def audio_queued(self, audio_seconds: float, *, runway: float | None = None,
                     silence: float | None = None) -> None:
        """
        Record the chunk's audio entering the playback buffer. runway is the
        buffered audio just before; silence is how long playback had already
        been silent, which counts as a gap only after earlier audio this turn.
        """
        self._queued_at = time.monotonic()
        self._audio = audio_seconds
        if self._chunks == 0:
            return  # nothing of this turn was playing yet
        if runway is not None:
            self._runway = runway
        if runway is not None and runway <= 0.0 and silence is not None:
            self._gap = silence
            self._gaps.append(silence)

    def streamed_audio(self, *, runway: float, silence: float) -> None:
        """
        Record a streamed piece of audio about to be queued (streaming TTS),
        with the same readings as audio_queued(). Audio is queued as it's
        generated, so playback can run dry within a chunk as well as between
        chunks: each time it already had, the silence counts as a gap, summed
        per chunk. The chunk's runway is the reading before its first piece.
        """
        self._chunk_pieces += 1
        if not self._turn_audio_started:
            self._turn_audio_started = True
            return  # nothing of this turn was playing yet
        if self._chunk_pieces == 1:
            self._runway = runway
        if runway <= 0.0 and silence > 0.0:
            self._gap = (self._gap or 0.0) + silence
            self._gaps.append(silence)

    def chunk_done(self) -> None:
        now = time.monotonic()
        synthesized_at = self._synthesized_at or self._queued_at or now
        synth = synthesized_at - self._started_at
        self._chunks += 1
        self._audio_total += self._audio
        self._synth_total += synth
        parts = [f"audio={self._audio:.2f}s", f"synth={synth:.2f}s"]
        if self._audio > 0:
            parts.append(f"rtf={synth / self._audio:.2f}")
        if self._synthesized_at is not None and self._queued_at is not None:
            parts.append(f"post={self._queued_at - self._synthesized_at:.2f}s")
        if self._queued_at is not None and now - self._queued_at >= 0.01:
            parts.append(f"align={now - self._queued_at:.2f}s")
        if self._gap is not None:
            parts.append(f"gap>={self._gap:.2f}s")
        elif self._runway is not None:
            parts.append(f"runway={self._runway:.2f}s")
        L.i(f"[chat] tts chunk {self._index} done | " + " | ".join(parts))
        self._free_since = now

    def chunk_failed(self, error: str) -> None:
        now = time.monotonic()
        self._failures += 1
        L.w(f"[chat] tts chunk {self._index} failed after {now - self._started_at:.2f}s | error={error}")
        self._free_since = now

    def summary(self, *, interrupted: bool) -> None:
        if not self._index:
            return
        parts = [
            f"chunks={self._chunks}"
            + (f" (+{self._failures} failed)" if self._failures else "")
            + f" | aggressive: {self._cuts} cut, {self._no_cuts} no safe cut",
            f"audio={self._audio_total:.1f}s",
            f"synth={self._synth_total:.1f}s",
        ]
        if self._audio_total > 0:
            parts.append(f"rtf={self._synth_total / self._audio_total:.2f}")
        if self._gaps:
            parts.append(
                f"gaps={len(self._gaps)} (>={sum(self._gaps):.2f}s total, longest >={max(self._gaps):.2f}s)"
            )
        else:
            parts.append("gaps=0")
        parts.append(f"holds={self._holds}")
        if self.first_audio_seconds is not None:
            parts.append(f"first audio={self.first_audio_seconds:.2f}s")
        if interrupted:
            parts.append("interrupted")
        L.i("[chat] tts turn summary | " + " | ".join(parts))


def policy_label(trigger: str | None, cut: bool | None = None) -> str:
    """
    "normal", or "aggressive (<trigger>)" plus the outcome when known: "cut"
    for a shortened chunk, "no safe cut" when the normal chunk was sent.
    """
    if trigger is None:
        return "normal"
    label = f"aggressive ({trigger})"
    if cut is None:
        return label
    return label + (": cut" if cut else ": no safe cut")


def _preview(text: str) -> str:
    preview = re.sub(r"\s+", " ", text).strip()
    return preview[:80] + "..." if len(preview) > 80 else preview
