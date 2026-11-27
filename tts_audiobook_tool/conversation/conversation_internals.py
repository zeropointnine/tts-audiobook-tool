from __future__ import annotations

import os
import queue
import threading
import time
from dataclasses import dataclass, replace
from typing import Callable, Iterator, Literal, Protocol

import numpy as np

from tts_audiobook_tool.app_types import Sound, SttConfig, SttVariant
from tts_audiobook_tool.constants import *
from tts_audiobook_tool.conversation.chat_tts_log import ChatTtsLog
from tts_audiobook_tool.conversation.conversation_types import ChunkingConfig, ResponseSnapshot
from tts_audiobook_tool.app_types.force_align_util import ForceAlignUtil
from tts_audiobook_tool.conversation.llm_session import LlmSession
from tts_audiobook_tool.l import L
from tts_audiobook_tool.model_worker import ModelWorker, discard_console_output
from tts_audiobook_tool.text_ops.phrase_segmenter import PhraseSegmenter
from tts_audiobook_tool.text_ops.phrase_grouper import PhraseGrouper
from tts_audiobook_tool.app_types.phrase import Reason
from tts_audiobook_tool.app_support import app_text
from tts_audiobook_tool.sound.loudness_leveling import LoudnessLeveling
from tts_audiobook_tool.sound.room_reverb import RoomReverbProcessor
from tts_audiobook_tool.sound.sound_pipeline import SoundPipeline
from tts_audiobook_tool.sound.sound_file_util import SoundFileUtil
from tts_audiobook_tool.sound.sound_util import SoundUtil
from tts_audiobook_tool.project_support.sound_segment_util import SoundSegmentUtil
from tts_audiobook_tool.state import State
from tts_audiobook_tool.sound.sound_device_stream import SoundDeviceStream
from tts_audiobook_tool.tts import Tts
from tts_audiobook_tool.app_types.timed_phrase import TimedPhrase
from tts_audiobook_tool.transcriber import Transcriber
from tts_audiobook_tool.util import make_error_string


CHAT_LOW_AUDIO_BUFFER_SECONDS = 2.0
# While the worker holds text back with enough audio buffered, it rechecks
# this long after the buffer is expected to cross the threshold
_LOW_BUFFER_RECHECK_MARGIN_SECONDS = 0.05
_ChunkSource = Literal["llm stream", "final flush"]
# Non-streaming wake-ups for the TTS worker, which chunks the text buffer itself:
# "text" means new LLM text, "final flush" means the LLM reply is complete
_BufferSignal = Literal["text", "final flush"]
# Minimum size of a first chunk, and of any aggressive prefix
_MIN_EARLY_CHUNK_WORDS = 5
# Why the aggressive chunking policy applies; no trigger means the normal policy
_AggressiveTrigger = Literal["first generation", "low buffer"]
# Why the TTS worker chose a chunk now: a ready-made streaming chunk ("queued"),
# new LLM text, a low-buffer recheck timer, the end of the reply, or the
# previous chunk finishing with text already waiting ("ready")
_WorkerWake = Literal["queued", "text", "recheck", "reply done", "ready"]


@dataclass(frozen=True)
class _TtsChunk:
    text: str
    reason: Reason
    source: _ChunkSource = "llm stream"
    trigger: _AggressiveTrigger | None = None
    # With a trigger: whether a safe phrase prefix was found. If not, the
    # chunk is the normal one.
    cut: bool = False


def _word_count(chunks: list[_TtsChunk]) -> int:
    return sum(len(chunk.text.split()) for chunk in chunks)


class ResponseUi(Protocol):
    """Minimal UI-neutral sink used by the response engine."""

    def println(self, text: str = "") -> None: ...


class ConversationStreamingTts:
    @staticmethod
    def generate_to_sound_stream(
        state: State,
        text: str,
        reason: Reason,
        sound_stream: SoundDeviceStream,
        interrupt_requested: threading.Event,
        on_segment_range: Callable[[int, int], None] | None = None,
        room_reverb: RoomReverbProcessor | None = None,
    ) -> tuple[tuple[int, int] | None, Sound | None, str | None]:
        """
        Stream one TTS chunk directly into the conversation output stream.

        `room_reverb`, if given, is applied to each audio chunk as it arrives,
        then to the trailing pause, which only carries the tail. Its output
        (stereo if the processor is) is what's played and saved.

        Returns:
            ((start_sample, end_sample), saved_sound, None) on success, where the range covers
            the full streamed audio plus any appended trailing silence.
            (None, None, error_string) on failure.
        """
        project = state.project
        sample_rate = Tts.get_model_support(project).get_output_sample_rate(project)
        if sound_stream.sample_rate != sample_rate:
            return (
                None,
                None,
                (
                    f"Streaming sample rate mismatch: output stream={sound_stream.sample_rate}, "
                    f"tts={sample_rate}"
                ),
            )

        stream_start: int | None = None
        stream_end: int | None = None
        speech_end: int | None = None
        saved_chunks: list[np.ndarray] = []

        def post_process(data: np.ndarray, send_end: int | None = None) -> np.ndarray:
            if room_reverb is not None:
                data = room_reverb.apply(
                    Sound(data, sound_stream.sample_rate), send_end=send_end
                ).data
            if sound_stream.channels == 2:
                # Safety net (reverb skips audio it can't process): keep
                # every chunk in the same shape, so they concatenate for saving
                data = SoundUtil.as_stereo(data)
            return data

        def append_chunk(data: np.ndarray) -> None:
            nonlocal stream_start, stream_end, speech_end
            if interrupt_requested.is_set():
                return
            data = post_process(data)
            saved_chunks.append(np.copy(data))
            start, end = sound_stream.add_data(data)
            if stream_start is None:
                stream_start = start
            stream_end = end
            speech_end = end
            if (
                on_segment_range is not None
                and stream_start is not None
                and speech_end is not None
            ):
                on_segment_range(stream_start, speech_end)

        def on_stream_end() -> None:
            nonlocal stream_start, stream_end
            if interrupt_requested.is_set():
                return

            # Streaming path intentionally appends only silence here. We do not
            # support the normal full-sound post-processing/effect path, and we
            # intentionally do not play section sound effects on this branch.
            pause_duration = project.reason_pauses.get_pause_for(reason)
            if pause_duration <= 0:
                return

            silence_sound = SoundUtil.make_silence_sound(
                seconds=pause_duration,
                sr=sound_stream.sample_rate,
                dtype=np.dtype(np.float32),
            )
            # The pause doesn't feed the reverb; the tail decays into it
            silence = post_process(silence_sound.data, send_end=0)
            saved_chunks.append(np.copy(silence))
            start, end = sound_stream.add_data(silence)
            if stream_start is None:
                stream_start = start
            stream_end = end

        _, error = ModelWorker.synthesize_chat_blocking(
            state,
            text,
            reason,
            streaming=True,
            on_chunk=append_chunk,
            interrupt_event=interrupt_requested,
            console_handler=discard_console_output,
        )
        if not error:
            on_stream_end()
        if error:
            return None, None, error
        if stream_start is None or speech_end is None or speech_end <= stream_start:
            return None, None, "No streamed audio output"

        saved_sound = None
        if saved_chunks:
            saved_sound = Sound(np.concatenate(saved_chunks), sound_stream.sample_rate)

        return (stream_start, speech_end), saved_sound, None


class _ResponseEngine:
    """
    Handles one LLM→TTS response turn. Construct fresh per Enter-press.
    Owns all per-turn threading state. The sound_stream is injected by
    the caller (Conversation) and persists across response turns.
    """

    RESPONSE_PLACEHOLDER = "..."
    REASONING_PLACEHOLDER = "(thinking...)"

    def __init__(
        self,
        ui: ResponseUi,
        llm: LlmSession | None,
        state: State,
        chunking_config: ChunkingConfig,
        stt_variant: SttVariant,
        stt_config: SttConfig,
        sound_stream: SoundDeviceStream,
        phrase_stt_enabled: bool = True,
        echo_override: bool = False,
    ) -> None:
        self.ui = ui
        self.llm = llm
        self.state = state
        self.prefs = state.prefs
        self.project = state.project
        self.chunking_config = chunking_config
        self.stt_variant = stt_variant
        self.stt_config = stt_config
        self.phrase_stt_enabled = phrase_stt_enabled
        self.echo_override = echo_override
        self.sound_stream: SoundDeviceStream = sound_stream
        self.user_input_sound: Sound | None = None

        # Per-turn threading state is created at construction, not in run(),
        # so an interrupt requested before run() (or during construction
        # races) persists into the turn instead of being wiped by run().
        self.state_lock = threading.Lock()
        self.tts_q: queue.Queue[_TtsChunk | _BufferSignal | None] = queue.Queue()
        # At most one "text" signal waits in tts_q; the worker clears this on taking it
        self._text_signal_queued = False
        # Set when the LLM reply is complete: all buffered text is then confirmed
        self._llm_text_done = False
        # Why the worker took its current chunk (see _WorkerWake), for the log
        self.worker_wake: _WorkerWake = "queued"
        self.tts_log = ChatTtsLog()
        self.interrupt_requested = threading.Event()
        self.spoken_segments: list[tuple[str, int, int]] = []
        self.saved_turn_sounds: list[Sound] = []
        self.pending_sentences: list[str] = []
        self.tts_buffer = ""
        self.render_buffer = _ResponseEngine.RESPONSE_PLACEHOLDER
        self.playback_done = False
        self.worker: threading.Thread | None = None
        self.llm_content_received = False
        self.first_audio_latency_logged = False
        self.output_turn_tts_started_at: float | None = None
        # Room reverb (voice 0's setting; see Project.get_voice_chat_room_reverb),
        # created lazily on the TTS worker thread. One per turn: an
        # interrupted turn clears the buffered audio, so a tail carried over
        # from it would be stale.
        self._room_reverb: RoomReverbProcessor | None = None
        self._room_reverb_made = False

    def get_room_reverb(self) -> RoomReverbProcessor | None:
        """
        The turn's reverb processor, or None while room reverb is off. Stereo
        if the output stream is (the stream is stereo only for the stereo
        effect; see ConversationRuntime.initialize).
        """
        if not self._room_reverb_made:
            self._room_reverb_made = True
            room_reverb = self.project.get_voice_chat_room_reverb()
            if room_reverb.design is not None and room_reverb.drr_db is not None:
                stereo = self.project.room_reverb_stereo
                self._room_reverb = RoomReverbProcessor(
                    self.sound_stream.sample_rate,
                    room_reverb.design,
                    room_reverb.drr_db,
                    width=stereo.width if self.sound_stream.channels == 2 else 0.0,
                    spread_early=stereo.spread_early,
                )
        return self._room_reverb

    def snapshot(self) -> ResponseSnapshot:
        """Read immutable turn state before, during, or after run().

        The engine owns synchronization of its text state. The playback cursor
        and lifecycle flags are sampled separately, not under the text lock.
        That is safe for display: segments are registered right after their
        audio is queued (tts_worker), and queued audio becomes audible only
        after the output latency, so a cursor can't point at audible audio
        whose segment a snapshot misses.
        """
        with self.state_lock:
            segments = tuple(self.spoken_segments)
            pending = tuple(self.pending_sentences)
            render_buffer = self.render_buffer
            received = self.llm_content_received
        cursor = self.sound_stream.cursor()
        return ResponseSnapshot(
            spoken_segments=segments,
            pending_sentences=pending,
            render_buffer=render_buffer,
            play_position_samples=cursor.position,
            playback_audible=cursor.audible,
            playback_done=self.playback_done,
            llm_content_received=received,
            interrupted=self.interrupt_requested.is_set(),
        )

    def request_interrupt(self) -> None:
        """Request cooperative cancellation from any thread, even before run().

        Repeated requests are safe. A pre-run request survives turn startup.
        The engine stops generation now and clears buffered playback only when
        the turn settles; in-flight TTS inference cannot be interrupted.
        """
        self._signal_interrupt()

    def _signal_interrupt(self) -> None:
        """Single interrupt primitive: stop the LLM and the TTS worker.

        Idempotent and safe from any thread at any point of the turn
        lifecycle, including before run(). Covers, in one place, what used
        to be five separate mechanisms: the interrupt event, the tts_q
        poison pill, and the HTTP stream cancellation.

        The playback buffer is deliberately NOT cleared here: a turn with a
        TTS inference already in flight cannot converge until that inference
        finishes (the model call is uninterruptible), so the session would
        sit in its waiting state in silence if the audio stopped now. Queued
        audio keeps playing; the buffer is cleared by _settle_interrupted_turn()
        once the turn has actually converged, which is also when the session
        returns to input (in microphone mode, capture cannot resume over
        assistant audio, so the clear must precede the resume).
        """
        self.interrupt_requested.set()
        # Poison-pill the TTS worker: drain queued sentences so a blocked
        # get() unblocks and a mid-synthesis worker finds an empty queue.
        while True:
            try:
                self.tts_q.get_nowait()
            except queue.Empty:
                break
        self.tts_q.put(None)
        if self.llm is not None:
            self.llm.cancel_active_request()

    def _settle_interrupted_turn(self) -> None:
        """Converge an interrupted/failed turn once generation has returned.

        Re-signs the interrupt and waits for in-flight synthesis to finish
        before clearing playback. Terminal reset must not race an active model
        operation, and no TTS worker may enqueue audio after the clear.
        """
        self._signal_interrupt()
        if self.worker is not None and self.worker.ident is not None:
            self.worker.join()
        self.sound_stream.clear_buffer()

    def _reset_chat_session(self, phase: str) -> None:
        """Reset continuation state.

        Start/end resets isolate turns; recovery resets allow subsequent chunks
        to proceed after a TTS failure. Failed resets remain visible in logs.
        """
        error = ModelWorker.reset_chat_session_blocking(console_handler=discard_console_output)
        if error:
            L.w(f"[chat] engine: {phase} reset failed: {error}")

    def run(self, assembled: str, user_input_sound: Sound | None = None) -> None:
        """Own terminal cleanup for every outcome, including startup failures."""
        try:
            self._run_turn(assembled, user_input_sound)
        except BaseException:
            self._settle_interrupted_turn()
            raise
        finally:
            self.playback_done = True
            self._reset_chat_session("turn-end")

    def _run_turn(self, assembled: str, user_input_sound: Sound | None) -> None:
        # Each Enter-press/LLM response turn is its own rolling-continuation
        # context. Continuation may still bridge generated chunks within this
        # turn, but must not leak across independent turns.
        t0 = time.monotonic()
        L.i("[chat] engine: turn start, resetting chat session")
        self._reset_chat_session("turn-start")

        # Reset per-turn content state. The interrupt event, lock, and queue
        # live from construction and are intentionally left untouched so a
        # pre-run interrupt (including its poison pill) survives into the
        # turn.
        self.user_input_sound = user_input_sound
        with self.state_lock:
            self.tts_buffer = ""
            self.render_buffer = _ResponseEngine.RESPONSE_PLACEHOLDER
            self.spoken_segments = []
            self.pending_sentences = []
            self.llm_content_received = False
            self._llm_text_done = False
        self.saved_turn_sounds = []
        self.playback_done = False
        self.first_audio_latency_logged = False
        self.output_turn_tts_started_at = None
        self.tts_log = ChatTtsLog()

        self.worker = threading.Thread(target=self.tts_worker, daemon=True)
        self.worker.start()

        llm_failed = False
        try:
            if self.echo_override:
                L.i(f"[chat] engine: echoing input ({len(assembled)} chars)")
                self.on_chunk(assembled)
            else:
                if self.llm is None:
                    raise RuntimeError("LLM session is unavailable")
                L.i(f"[chat] engine: sending LLM request ({len(assembled)} chars)")
                self.llm.send(
                    assembled,
                    on_chunk=self.on_chunk,
                    interrupt_event=self.interrupt_requested,
                    on_reasoning=self.on_reasoning_chunk,
                )
            self._finish_llm_text(time.monotonic() - t0)
            self.worker.join()
            L.i(f"[chat] engine: TTS worker done in {time.monotonic() - t0:.1f}s, waiting for playback")
            wait_logged = time.monotonic()
            while (
                not self.sound_stream.is_playback_complete
                and not self.interrupt_requested.is_set()
            ):
                time.sleep(0.02)
                now = time.monotonic()
                if now - wait_logged > 10.0:
                    L.w(f"[chat] engine: playback still incomplete after {now - t0:.1f}s")
                    wait_logged = now
        except Exception as e:
            llm_failed = True
            L.e(f"[chat] engine: LLM turn failed: {make_error_string(e)}")
            with self.state_lock:
                self.pending_sentences.clear()
                self.tts_buffer = ""
                self.render_buffer = ""
            self.ui.println(f"[LLM error: {make_error_string(e)}]")

        was_interrupted = self.interrupt_requested.is_set()
        if llm_failed or was_interrupted:
            L.i(f"[chat] engine: aborting response (failed={llm_failed}, interrupted={was_interrupted})")
            self._settle_interrupted_turn()

        self.tts_log.summary(interrupted=llm_failed or was_interrupted)
        self.playback_done = True
        if not llm_failed and not was_interrupted:
            self.save_chat_output_if_needed()
        L.i(f"[chat] engine: turn complete in {time.monotonic() - t0:.1f}s")

    def _finish_llm_text(self, elapsed: float) -> None:
        if not self.chunking_config.streaming_tts:
            # The text stays in the buffer; the worker chunks the confirmed
            # tail one chunk at a time.
            with self.state_lock:
                self._llm_text_done = True
                has_tail = bool(self.tts_buffer.strip())
                self.render_buffer = self.tts_buffer if has_tail else ""
            L.i(
                f"[chat] engine: response text ready in {elapsed:.1f}s, "
                + ("deferring final chunk selection to TTS" if has_tail else "no final text to flush")
            )
            self.tts_q.put("final flush" if has_tail else None)
            return

        with self.state_lock:
            final_chunks = self.segment_text_to_chunks(
                self.tts_buffer, self.chunking_config, source="final flush"
            )
            self.pending_sentences.extend(chunk.text for chunk in final_chunks)
            self.tts_buffer = ""
            self.render_buffer = ""
        L.i(
            f"[chat] engine: response text ready in {elapsed:.1f}s,"
            f" flushing {len(final_chunks)} final chunk(s) to TTS"
        )
        for chunk in final_chunks:
            self.tts_q.put(chunk)
        self.tts_q.put(None)

    def _take_buffered_chunk(self) -> tuple[_TtsChunk | None, float | None]:
        """Choose the next non-streaming chunk from the text buffer.

        Called by the worker when it's about to synthesize, so the choice uses
        the current audio buffer reading. Returns the chunk (or None if the
        text should wait) and, when the text waits only because enough audio
        is buffered, how many seconds until a low-buffer recheck.
        """
        with self.state_lock:
            if self.interrupt_requested.is_set() or not self.tts_buffer.strip():
                return None, None
            final = self._llm_text_done
            first_generation = not self.spoken_segments and not self.pending_sentences
            buffer_duration = None if first_generation else self.sound_stream.buffer_duration
            chunk, self.tts_buffer = self.select_buffered_chunk(
                self.tts_buffer, self.chunking_config,
                final=final, buffer_duration=buffer_duration,
            )
            if chunk is not None:
                self.pending_sentences.append(chunk.text)
                self.render_buffer = (
                    self.tts_buffer if final
                    else self.make_buffer_preview(self.tts_buffer, self.chunking_config)
                )
                return chunk, None
            buffered_words = len(self.tts_buffer.split())

        # Held: only mid-stream, as the final policy always takes a chunk
        trigger = self.aggressive_trigger(buffer_duration)
        recheck_after = None
        if trigger is None:
            waiting_for = "a sentence end"
            assert buffer_duration is not None
            recheck_after = (
                buffer_duration - CHAT_LOW_AUDIO_BUFFER_SECONDS + _LOW_BUFFER_RECHECK_MARGIN_SECONDS
            )
        elif trigger == "first generation":
            waiting_for = f"{_MIN_EARLY_CHUNK_WORDS} confirmed words or a safe cut"
        else:
            waiting_for = "a sentence end or a safe cut"
        self.tts_log.hold(waiting_for, trigger, buffer_duration, buffered_words, recheck_after)
        return None, recheck_after

    def _iter_tts_chunks(self) -> Iterator[_TtsChunk]:
        """Yield the TTS worker's chunks in order.

        Streaming TTS chunks arrive ready-made in tts_q. Non-streaming text
        stays in tts_buffer until the worker is ready for it, and tts_q only
        carries signals that it changed.
        """
        recheck_after: float | None = None
        while True:
            try:
                item = self.tts_q.get(timeout=recheck_after)
                wake: _WorkerWake = "reply done" if item == "final flush" else "text"
            except queue.Empty:
                item = "text"  # the audio buffer may have run low meanwhile
                wake = "recheck"
            if item is None:
                return
            if isinstance(item, _TtsChunk):
                self.worker_wake = "queued"
                yield item
                continue
            if item == "text":
                with self.state_lock:
                    self._text_signal_queued = False
            try:
                while True:
                    chunk, recheck_after = self._take_buffered_chunk()
                    if chunk is None:
                        break
                    self.worker_wake = wake
                    yield chunk
                    wake = "ready"
            except Exception as exc:
                error = make_error_string(exc)
                L.e(f"[chat] engine: text chunking failed: {error}")
                self.ui.println(f"[TTS chunking error: {error}]")
                return
            if item == "final flush":
                return

    def tts_worker(self) -> None:
        for item in self._iter_tts_chunks():
            text, reason = item.text, item.reason
            if self.interrupt_requested.is_set():
                # Cancellation cleanup belongs to run(), after this worker exits.
                continue
            if not text.strip():
                with self.state_lock:
                    if self.pending_sentences and self.pending_sentences[0] == text:
                        self.pending_sentences.pop(0)
                continue
            try:
                if self.output_turn_tts_started_at is None:
                    self.output_turn_tts_started_at = time.monotonic()

                streaming = self.chunking_config.streaming_tts
                self.tts_log.chunk_start(
                    text=text, source=item.source, trigger=item.trigger, cut=item.cut,
                    wake=self.worker_wake, buffer=self.sound_stream.buffer_duration,
                )
                if streaming:
                    streamed_segment_idx: int | None = None
                    first_audio_callback_registered = False

                    def on_segment_range(start: int, end: int) -> None:
                        nonlocal streamed_segment_idx, first_audio_callback_registered
                        if (
                            not first_audio_callback_registered
                            and not self.first_audio_latency_logged
                        ):
                            first_audio_callback_registered = True
                            self.sound_stream.set_first_audio_output_callback(
                                start,
                                self.log_tts_first_audio_latency,
                            )
                        with self.state_lock:
                            if (
                                self.pending_sentences
                                and self.pending_sentences[0] == text
                            ):
                                self.pending_sentences.pop(0)
                            if streamed_segment_idx is None:
                                self.spoken_segments.append((text, start, end))
                                streamed_segment_idx = len(self.spoken_segments) - 1
                            else:
                                self.spoken_segments[streamed_segment_idx] = (
                                    text,
                                    start,
                                    end,
                                )

                    stream_range, saved_sound, err = (
                        ConversationStreamingTts.generate_to_sound_stream(
                            state=self.state,
                            text=text,
                            reason=reason,
                            sound_stream=self.sound_stream,
                            interrupt_requested=self.interrupt_requested,
                            on_segment_range=on_segment_range,
                            room_reverb=self.get_room_reverb(),
                        )
                    )

                    if self.interrupt_requested.is_set():
                        # Keep the active sentence in the response snapshot.
                        # It was received from the LLM even though its TTS work
                        # was interrupted before completing.
                        continue

                    if err is not None:
                        self.tts_log.chunk_failed(err)
                        self._reset_chat_session("TTS recovery")
                        if not self.interrupt_requested.is_set():
                            self.ui.println(
                                f"[TTS error: {err}]"
                            )
                        with self.state_lock:
                            if (
                                self.pending_sentences
                                and self.pending_sentences[0] == text
                            ):
                                self.pending_sentences.pop(0)
                        continue

                    assert stream_range is not None
                    if saved_sound is not None:
                        self.saved_turn_sounds.append(saved_sound)
                    start, end = stream_range
                    self.tts_log.audio_queued((end - start) / self.sound_stream.sample_rate)
                    with self.state_lock:
                        if self.pending_sentences and self.pending_sentences[0] == text:
                            self.pending_sentences.pop(0)
                        if streamed_segment_idx is None:
                            self.spoken_segments.append((text, start, end))
                        else:
                            self.spoken_segments[streamed_segment_idx] = (
                                text,
                                start,
                                end,
                            )
                    self.tts_log.chunk_done()
                    continue

                result, tts_error = ModelWorker.synthesize_chat_blocking(
                    self.state,
                    text,
                    reason,
                    streaming=False,
                    interrupt_event=self.interrupt_requested,
                    console_handler=discard_console_output,
                )
                self.tts_log.synthesized()
                if self.interrupt_requested.is_set():
                    # Preserve the accepted LLM text for the final transcript;
                    # only its audio generation was interrupted.
                    continue
                if tts_error or result is None:
                    self.tts_log.chunk_failed(tts_error or "no result")
                    if not self.interrupt_requested.is_set():
                        self.ui.println(
                            f"[TTS error: {tts_error}]"
                        )
                    with self.state_lock:
                        if self.pending_sentences and self.pending_sentences[0] == text:
                            self.pending_sentences.pop(0)
                    continue
                sound = result[0]
                if self.interrupt_requested.is_set():
                    # Preserve the accepted LLM text for the final transcript;
                    # only its audio generation was interrupted.
                    continue

                if sound.data.size == 0:
                    self.tts_log.chunk_failed("empty/silent output")
                    self._reset_chat_session("TTS recovery")
                    if not self.interrupt_requested.is_set():
                        self.ui.println(
                            "[TTS error: empty/silent output]"
                        )
                    with self.state_lock:
                        if self.pending_sentences and self.pending_sentences[0] == text:
                            self.pending_sentences.pop(0)
                    continue

                sound = SoundPipeline.prepare_generated_sound_for_playback(
                    sound,
                    high_shelf=self.project.get_high_shelf(),
                    limit_silence_gaps=self.project.limit_silence_gaps,
                    limit_silence_gaps_duration=self.project.limit_silence_gaps_duration,
                    loudness=self.project.normalization_type.value,
                    output_channels=self.sound_stream.channels,
                )
                speech_len = len(sound.data)
                sound = SoundPipeline.append_pause_or_section_effect(
                    sound,
                    reason=reason,
                    reason_pauses=self.project.reason_pauses,
                    break_effect=None,
                )
                # Phrase alignment (STT) gets the dry mono sound: same length,
                # cleaner to transcribe
                dry_sound = sound
                # Room reverb on the speech only; the tail decays into the pause
                room_reverb = self.get_room_reverb()
                if room_reverb is not None:
                    sound = room_reverb.apply(sound, send_end=speech_len)
                if self.sound_stream.channels == 2:
                    # Safety net (reverb skips audio it can't process): keep
                    # the turn's sounds in the same shape, so they concatenate
                    sound = Sound(SoundUtil.as_stereo(sound.data), sound.sr)
                # Reverb can raise peaks above the dry segment's ceiling. Limit
                # the full mixed segment, including its pause, before saving or playback.
                sound = LoudnessLeveling.limit_mix(sound, self.project.normalization_type.value)[0]
                self.saved_turn_sounds.append(sound)

                if not self.interrupt_requested.is_set():
                    runway = self.sound_stream.buffer_duration
                    silence = self.sound_stream.silence_duration()
                    start, end = self.sound_stream.add_data(sound.data)
                    self.tts_log.audio_queued(sound.duration, runway=runway, silence=silence)
                    if not self.first_audio_latency_logged:
                        self.sound_stream.set_first_audio_output_callback(
                            start,
                            self.log_tts_first_audio_latency,
                        )
                    # Register the whole chunk as one segment right away, so
                    # its text is never shown as pending while its audio plays.
                    # Phrase alignment (STT) runs afterwards, outside the lock,
                    # and splices in finer segments covering the same range.
                    # Only this worker appends segments, so the index holds.
                    with self.state_lock:
                        is_first_tts_chunk = not self.spoken_segments
                        if self.pending_sentences and self.pending_sentences[0] == text:
                            self.pending_sentences.pop(0)
                        segment_idx = len(self.spoken_segments)
                        self.spoken_segments.append((text, start, end))
                    spoken_segments = self.make_spoken_segments(
                        text, dry_sound, start, end, is_first_tts_chunk
                    )
                    if spoken_segments != [(text, start, end)]:
                        with self.state_lock:
                            self.spoken_segments[segment_idx:segment_idx + 1] = (
                                spoken_segments
                            )
                    self.tts_log.chunk_done()
                # On interruption, preserve accepted text; run() owns cleanup.

            except Exception as e:
                interrupted = self.interrupt_requested.is_set()
                if not interrupted:
                    self.tts_log.chunk_failed(make_error_string(e))
                    self._reset_chat_session("TTS recovery")
                    self.ui.println(f"[TTS exception: {e}]")
                    with self.state_lock:
                        if self.pending_sentences and self.pending_sentences[0] == text:
                            self.pending_sentences.pop(0)

    def log_tts_first_audio_latency(self) -> None:
        if self.first_audio_latency_logged or self.output_turn_tts_started_at is None:
            return
        self.first_audio_latency_logged = True
        # Called from the audio callback thread
        elapsed = time.monotonic() - self.output_turn_tts_started_at
        self.tts_log.first_audio_seconds = elapsed
        L.i(f"[chat] tts first audio heard {elapsed:.2f}s after chunk 1 started")

    def on_reasoning_chunk(self, delta: str) -> None:
        """Show a thinking indicator while a reasoning model works before content."""
        del delta
        if self.interrupt_requested.is_set():
            return
        with self.state_lock:
            if self.llm_content_received:
                return
            if self.render_buffer != _ResponseEngine.REASONING_PLACEHOLDER:
                L.i("[chat] engine: reasoning phase started, showing thinking indicator")
            self.render_buffer = _ResponseEngine.REASONING_PLACEHOLDER

    def on_chunk(self, delta: str) -> None:
        if self.interrupt_requested.is_set():
            return

        with self.state_lock:
            if not self.llm_content_received:
                L.i(f"[chat] engine: first LLM content received ({len(delta)} chars)")
            if (
                not self.llm_content_received
                and self.render_buffer == _ResponseEngine.RESPONSE_PLACEHOLDER
            ):
                self.render_buffer = ""
            self.llm_content_received = True
            if not self.chunking_config.streaming_tts:
                # The worker chunks the buffer when it's ready to synthesize,
                # so each chunk's policy sees the current audio buffer.
                self.tts_buffer += delta
                self.render_buffer = self.make_buffer_preview(self.tts_buffer, self.chunking_config)
                signal_worker = not self._text_signal_queued
                self._text_signal_queued = True
                complete_chunks = []
            else:
                signal_worker = False
                complete_chunks, self.tts_buffer, self.render_buffer = (
                    _ResponseEngine.consume_tts_delta(
                        tts_buffer=self.tts_buffer,
                        delta=delta,
                        config=self.chunking_config,
                        has_pending_sentences=bool(self.pending_sentences),
                        has_spoken_segments=bool(self.spoken_segments),
                    )
                )
                self.pending_sentences.extend(chunk.text for chunk in complete_chunks)
                if complete_chunks:
                    self.render_buffer = ""
        if signal_worker:
            self.tts_q.put("text")
        for chunk in complete_chunks:
            self.tts_q.put(chunk)

    def save_chat_output_if_needed(self) -> None:
        if (
            not self.prefs.chat_save
            or not self.project.dir_path
            or not self.saved_turn_sounds
        ):
            return

        dir_path = os.path.join(self.project.dir_path, PROJECT_CHAT_OUTPUT_SUBDIR)
        os.makedirs(dir_path, exist_ok=True)

        sound = self.saved_turn_sounds[0]
        if len(self.saved_turn_sounds) > 1:
            sound_data = np.concatenate([item.data for item in self.saved_turn_sounds])
            sound = Sound(sound_data, sound.sr)

        file_path = os.path.join(dir_path, self.make_chat_file_name())
        err = SoundFileUtil.save_flac(sound, file_path)
        if err:
            self.ui.println(f"[Save error: {err}]")
            return

    def make_chat_file_name(self) -> str:
        timestamp = SoundSegmentUtil.make_timestamp_string()
        model = Tts.get_info(self.project).file_tag
        # Chat synthesizes with voice slot 0; tag it as generation would
        voice = Tts.get_voice_tag_for_selection_index(self.project, 0)
        text = " " + app_text.sanitize_for_filename(self.render_response_text()[:50])
        return f"[{timestamp}] [chat] [{model}] [{voice}]{text}.flac"

    def save_chat_mic_input_if_needed(self, assembled: str) -> None:
        if (
            not self.prefs.chat_save_mic
            or not self.project.dir_path
            or self.user_input_sound is None
        ):
            return

        dir_path = os.path.join(self.project.dir_path, PROJECT_CHAT_OUTPUT_SUBDIR)
        os.makedirs(dir_path, exist_ok=True)

        file_path = os.path.join(dir_path, self.make_chat_mic_file_name(assembled))
        err = SoundFileUtil.save_flac(self.user_input_sound, file_path)
        if err:
            self.ui.println(f"[Save error: {err}]")
            return

    def make_chat_mic_file_name(self, assembled: str) -> str:
        timestamp = SoundSegmentUtil.make_timestamp_string()
        text = " " + app_text.sanitize_for_filename(assembled[:50])
        return f"[{timestamp}] [chat] [mic]{text}.flac"

    def render_response_text(self) -> str:
        parts: list[str] = []
        with self.state_lock:
            parts.extend(text for text, _, _ in self.spoken_segments)
            parts.extend(self.pending_sentences)
            if self.tts_buffer.strip():
                parts.append(self.tts_buffer)
            elif (
                self.render_buffer.strip()
                and self.render_buffer
                not in (
                    _ResponseEngine.RESPONSE_PLACEHOLDER,
                    _ResponseEngine.REASONING_PLACEHOLDER,
                )
            ):
                parts.append(self.render_buffer)
        return " ".join(part.strip() for part in parts if part.strip())

    def make_spoken_segments(
        self,
        text: str,
        sound: Sound,
        stream_start: int,
        stream_end: int,
        is_first_tts_chunk: bool = False,
    ) -> list[tuple[str, int, int]]:
        if self.phrase_stt_enabled and not is_first_tts_chunk:
            phrase_segments = self.make_phrase_spoken_segments(
                text, sound, stream_start, stream_end
            )
            if phrase_segments:
                return phrase_segments
        return [(text, stream_start, stream_end)]

    def make_phrase_spoken_segments(
        self,
        text: str,
        sound: Sound,
        stream_start: int,
        stream_end: int,
    ) -> list[tuple[str, int, int]]:
        try:
            if not text.strip():
                return []

            phrases = PhraseSegmenter.text_to_phrases(
                text,
                max_words=self.chunking_config.max_words,
                pysbd_lang=self.chunking_config.language_code,
            )
            if len(phrases) <= 1:
                return []

            words = Transcriber.transcribe_to_words(
                sound,
                self.project.language_code,
                self.stt_variant,
                self.stt_config,
                self.state,
                console_handler=discard_console_output,
            )
            if isinstance(words, str) or not words:
                return []

            timed_phrases = ForceAlignUtil.make_timed_phrases(
                phrases, words, sound.duration
            )
            return self.timed_phrases_to_spoken_segments(
                timed_phrases, sound.sr, stream_start, stream_end
            )
        except Exception:
            return []

    def timed_phrases_to_spoken_segments(
        self,
        timed_phrases: list[TimedPhrase],
        sample_rate: int,
        stream_start: int,
        stream_end: int,
    ) -> list[tuple[str, int, int]]:
        if not timed_phrases:
            return []

        segments: list[tuple[str, int, int]] = []
        last_end = stream_start

        for i, timed_phrase in enumerate(timed_phrases):
            text = timed_phrase.text
            if not text.strip():
                continue

            start = stream_start + int(round(timed_phrase.time_start * sample_rate))
            end = stream_start + int(round(timed_phrase.time_end * sample_rate))
            start = max(stream_start, min(start, stream_end))
            end = max(stream_start, min(end, stream_end))
            start = max(start, last_end)

            if i == len(timed_phrases) - 1:
                end = stream_end
            elif end < start:
                end = start

            if end <= start:
                continue

            segments.append((text, start, end))
            last_end = end

        if not segments:
            return []

        final_text, final_start, _ = segments[-1]
        segments[-1] = (final_text, final_start, stream_end)
        return segments

    @staticmethod
    def make_display_text(text: str) -> str:
        # Preserve intended line breaks and normalize CRLF/CR to LF for consistent UI line counting.
        return text.replace("\r\n", "\n").replace("\r", "\n")

    @staticmethod
    def segment_text_to_chunks(
        text: str, config: ChunkingConfig, *, source: _ChunkSource = "llm stream"
    ) -> list[_TtsChunk]:
        groups = PhraseGrouper.text_to_groups(
            text=text,
            max_words=config.max_words,
            strategy=config.strategy,
            pysbd_lang=config.language_code,
        )
        return [
            _TtsChunk(group.text, group.last_reason, source=source)
            for group in groups if group.text.strip()
        ]

    @staticmethod
    def extract_complete_chunks(
        text: str, config: ChunkingConfig
    ) -> tuple[list[_TtsChunk], str]:
        sentences = PhraseSegmenter.string_to_sentence_strings(
            text, config.language_code
        )
        if len(sentences) < 2:
            return [], text
        complete_text = "".join(sentences[:-1])
        remainder = sentences[-1]
        return _ResponseEngine.segment_text_to_chunks(complete_text, config), remainder

    @staticmethod
    def make_stable_chunk_preview(text: str, config: ChunkingConfig) -> str:
        chunks = _ResponseEngine.segment_text_to_chunks(text, config)
        if len(chunks) >= 2:
            return "".join(chunk.text for chunk in chunks[:-1])
        return ""

    @staticmethod
    def make_buffer_preview(text: str, config: ChunkingConfig) -> str:
        """Display text for a non-streaming buffer: confirmed sentences, then
        the stable part of the trailing sentence."""
        sentences = PhraseSegmenter.string_to_sentence_strings(text, config.language_code)
        if not sentences:
            return ""
        confirmed = "".join(sentences[:-1])
        return confirmed + _ResponseEngine.make_stable_chunk_preview(sentences[-1], config)

    @staticmethod
    def consume_tts_delta(
        tts_buffer: str,
        delta: str,
        config: ChunkingConfig,
        has_pending_sentences: bool,
        has_spoken_segments: bool,
    ) -> tuple[list[_TtsChunk], str, str]:
        """
        Fold a newly streamed LLM delta into the TTS buffer (streaming TTS).

        Returns:
        - chunks ready for TTS, with pause reasons and chunking origins
        - updated tts_buffer remainder
        - render_buffer preview text

        Important invariant: do not eagerly emit the very first chunk when the
        current buffer is still a single chunk. Otherwise a stream pause after a
        word fragment like "to" can cause the next delta starting with " ask"
        to be spoken/displayed as "toask".
        """
        next_buffer = tts_buffer + delta
        to_send, remainder = _ResponseEngine.extract_complete_chunks(next_buffer, config)
        is_first_chunk = not has_pending_sentences and not has_spoken_segments
        if to_send and not (is_first_chunk and _word_count(to_send) < _MIN_EARLY_CHUNK_WORDS):
            return to_send, remainder, ""
        # Nothing confirmed, or the first chunk is too short: hold the boundary
        render_buffer = _ResponseEngine.make_stable_chunk_preview(next_buffer, config)
        return [], next_buffer, render_buffer

    @staticmethod
    def select_buffered_chunk(
        text: str,
        config: ChunkingConfig,
        *,
        final: bool,
        buffer_duration: float | None,
    ) -> tuple[_TtsChunk | None, str]:
        """
        Choose the next non-streaming TTS chunk from buffered LLM text.

        `buffer_duration` is the buffered audio in seconds, or None before the
        first generation. `final` means the LLM reply is complete.

        Normal chunking takes the first group of confirmed text: complete
        sentences mid-stream (at least five words for the first generation),
        or any text once the reply is complete. Aggressive chunking applies
        before the first generation or below the low-buffer threshold. It
        shortens the normal chunk to its shortest safe phrase prefix, or, when
        nothing is confirmed, takes such a prefix from the unconfirmed text.

        Returns the chunk, or None if the text should wait, and the new buffer.
        """
        source: _ChunkSource = "final flush" if final else "llm stream"
        first_generation = buffer_duration is None
        if final:
            chunks = _ResponseEngine.segment_text_to_chunks(text, config, source=source)
            if not chunks:
                return None, ""
            remainder = ""
        else:
            chunks, remainder = _ResponseEngine.extract_complete_chunks(text, config)
            if first_generation and _word_count(chunks) < _MIN_EARLY_CHUNK_WORDS:
                chunks, remainder = [], text

        trigger = _ResponseEngine.aggressive_trigger(buffer_duration)
        if trigger is not None:
            # Shorten the next normal chunk, never cut into a later one. Without
            # one, cut the unconfirmed text, but not within its last phrase.
            prefix = _ResponseEngine._split_aggressive_prefix(
                chunks[0].text if chunks else text, config, trigger,
                source=source, growing_tail=not chunks,
            )
            if prefix is not None:
                chunk, prefix_rest = prefix
                if chunks:
                    prefix_rest += "".join(item.text for item in chunks[1:]) + remainder
                return chunk, prefix_rest

        if not chunks:
            return None, text
        return (
            replace(chunks[0], trigger=trigger),
            "".join(item.text for item in chunks[1:]) + remainder,
        )

    @staticmethod
    def aggressive_trigger(buffer_duration: float | None) -> _AggressiveTrigger | None:
        """The chunking policy for a buffer reading (None before the first generation)."""
        if buffer_duration is None:
            return "first generation"
        if buffer_duration < CHAT_LOW_AUDIO_BUFFER_SECONDS:
            return "low buffer"
        return None

    @staticmethod
    def _split_aggressive_prefix(
        text: str, config: ChunkingConfig, trigger: _AggressiveTrigger, *,
        source: _ChunkSource = "llm stream", growing_tail: bool = False,
    ) -> tuple[_TtsChunk, str] | None:
        """
        Cut at the smallest phrase prefix that has at least five words, fits
        the word limit, and leaves a nonempty remainder.

        Phrases over the word limit come as word-count slices: every slice but
        the last has reason WORD. With growing_tail, the text's last phrase may
        still be growing, so none of its slices is a cut point: their
        boundaries move as text arrives.
        """
        phrases = PhraseSegmenter.text_to_phrases(
            text, max_words=config.max_words, pysbd_lang=config.language_code
        )
        candidates = len(phrases) - 1
        if growing_tail:
            while candidates > 0 and phrases[candidates - 1].reason == Reason.WORD:
                candidates -= 1
        cumulative_text = ""
        cumulative_words = 0
        for i, phrase in enumerate(phrases[:candidates]):
            cumulative_text += phrase.text
            cumulative_words += phrase.num_words
            if cumulative_words > config.max_words:
                break
            if cumulative_words >= _MIN_EARLY_CHUNK_WORDS:
                remainder = "".join(p.text for p in phrases[i + 1 :])
                if remainder.strip():
                    chunk = _TtsChunk(cumulative_text, phrase.reason, source, trigger, cut=True)
                    return chunk, remainder
                break
        return None
