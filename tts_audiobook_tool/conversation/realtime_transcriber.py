from __future__ import annotations

import collections
import math
import queue
import signal
from contextlib import contextmanager
import threading
import time
from typing import TYPE_CHECKING, Callable, Iterator

import numpy as np

from tts_audiobook_tool.app_types import Segment, Sound
from tts_audiobook_tool.constants import WHISPER_SAMPLERATE
from tts_audiobook_tool.l import L
from tts_audiobook_tool.prefs import Prefs
from tts_audiobook_tool.model_worker import ModelWorker, discard_console_output
from tts_audiobook_tool.sound.sound_output import load_sounddevice
from tts_audiobook_tool.transcriber import Transcriber

if TYPE_CHECKING:
    import sounddevice


class RealtimeTranscriber:
    """
    Captures the default microphone and fires a callback with transcribed Segment
    objects as each utterance completes.

    Adaptive energy-based chunking: a chunk is dispatched when energy falls back
    near the recent ambient floor for at least `silence_duration_s` seconds after
    speech, or when an utterance exceeds `max_chunk_duration_s`.
    """

    BLOCKSIZE = 1024  # frames per PortAudio callback (~64ms at 16kHz)

    # pause() waits for an in-flight STT call to finish; poll at this
    # interval while waiting, and give up (raising, so the turn fails
    # loudly) after this total timeout instead of hanging the whole
    # session on a wedged worker RPC.
    PAUSE_POLL_INTERVAL_S = 5.0
    PAUSE_TIMEOUT_S = 60.0

    def __init__(
        self,
        prefs: Prefs,
        on_transcription: Callable[[list[Segment], np.ndarray | None], None],
        language: str | None = None,
        word_timestamps: bool = True,
        silence_threshold: float = 0.01,
        silence_duration_s: float = 0.5,
        max_chunk_duration_s: float = 8.0,
        min_chunk_duration_s: float = 1.5,
        noise_window_s: float = 6.0,
        speech_start_noise_ratio: float = 1.25,
        silence_noise_ratio: float = 1.4,
        peak_silence_ratio: float = 0.6,
        pre_speech_pad_s: float = 0.5,
        on_chunk_dispatched: Callable[[float], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        debug_vad: bool = False,
        debug_vad_interval_s: float = 0.5,
    ):
        self.prefs = prefs
        self.on_transcription = on_transcription
        self.language = language
        self.word_timestamps = word_timestamps
        self.silence_threshold = silence_threshold
        self.silence_duration_s = silence_duration_s
        self.max_chunk_duration_s = max_chunk_duration_s
        self.min_chunk_duration_s = min_chunk_duration_s
        self.noise_window_s = noise_window_s
        self.speech_start_noise_ratio = speech_start_noise_ratio
        self.silence_noise_ratio = silence_noise_ratio
        self.peak_silence_ratio = peak_silence_ratio
        self.pre_speech_pad_s = pre_speech_pad_s
        self.debug_vad = debug_vad
        self.debug_vad_interval_s = debug_vad_interval_s
        self.on_chunk_dispatched = on_chunk_dispatched
        self.on_error = on_error

        self._audio_queue: queue.Queue[np.ndarray | None] = queue.Queue()
        self._stop_event = threading.Event()
        self._flush_event = threading.Event()
        self._paused_event = threading.Event()
        self._transcription_idle = threading.Event()
        self._transcription_idle.set()
        self._stream: sounddevice.InputStream | None = None
        self._callback_stop: type[Exception] | None = None
        self._worker_thread: threading.Thread | None = None
        # A lock-free latest-value mailbox for the UI. The PortAudio callback
        # must never wait for the Textual thread, and replacing a float object
        # is atomic under the CPython GIL.
        self._latest_input_rms: float | None = None

    @property
    def latest_input_level_db(self) -> float | None:
        """Return the latest microphone block's RMS level in clamped dBFS."""
        rms = self._latest_input_rms
        if rms is None:
            return None
        if not math.isfinite(rms) or rms <= 0.0:
            return -99.0
        return max(-99.0, min(0.0, 20.0 * math.log10(rms)))

    def start(self) -> None:
        if self._worker_thread and self._worker_thread.is_alive():
            return

        sd = load_sounddevice()
        self._callback_stop = sd.CallbackStop
        self._stop_event.clear()

        self._worker_thread = threading.Thread(
            target=self._processing_loop,
            daemon=True,
        )
        self._worker_thread.start()

        try:
            with block_sigint_during_stream_start():
                stream: sounddevice.InputStream = sd.InputStream(
                    samplerate=WHISPER_SAMPLERATE,
                    channels=1,
                    dtype=np.float32,
                    blocksize=self.BLOCKSIZE,
                    callback=self._audio_callback,
                )
                self._stream = stream
                stream.start()
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        self._stop_event.set()
        self._latest_input_rms = None
        stream = self._stream
        self._stream = None
        if stream is not None:
            # A device can fail during start or disconnect before teardown.
            # Still close the stream and unblock the worker if stopping fails.
            try:
                try:
                    stream.stop()
                finally:
                    stream.close()
            except Exception as e:
                L.w(f"[chat] transcriber: microphone stream teardown failed: {e}")
        self._audio_queue.put(None)  # unblock worker
        if self._worker_thread:
            self._worker_thread.join(timeout=10)
            if not self._worker_thread.is_alive():
                self._worker_thread = None

    @property
    def is_running(self) -> bool:
        return self._worker_thread is not None and self._worker_thread.is_alive()

    def flush(self) -> None:
        """Discard all buffered mic audio and reset processing state."""
        self._latest_input_rms = None
        while not self._audio_queue.empty():
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break
        self._flush_event.set()

    def pause(self) -> None:
        """
        Stop accepting/processing mic audio until resumed.

        Blocks until any in-flight realtime transcribe finishes. Without this
        wait, a transcribe already running on the worker thread can overlap
        with a transcribe started elsewhere (e.g. the response-turn phrase
        timing path) on the same shared faster-whisper model — concurrent
        access to one CTranslate2 model segfaults natively.

        Raises RuntimeError when an in-flight transcribe fails to finish
        within PAUSE_TIMEOUT_S (e.g. the model worker was hard-reset under
        the call): a wedged RPC would otherwise hang the turn before it
        even starts, leaving the app in RESPONDING with no key-based
        escape.
        """
        self._paused_event.set()
        self.flush()
        deadline = time.monotonic() + self.PAUSE_TIMEOUT_S
        waited = 0.0
        while not self._transcription_idle.wait(timeout=self.PAUSE_POLL_INTERVAL_S):
            waited += self.PAUSE_POLL_INTERVAL_S
            if time.monotonic() >= deadline:
                L.e(
                    "[chat] transcriber: pause gave up after "
                    f"{waited:.0f}s waiting for in-flight STT"
                )
                raise RuntimeError(
                    "Transcriber stuck: in-flight STT did not finish within "
                    f"{self.PAUSE_TIMEOUT_S:.0f}s"
                )
            L.w(
                f"[chat] transcriber: pause still waiting for in-flight STT ({waited:.0f}s)"
            )
        L.i("[chat] transcriber: paused")

    def resume(self) -> None:
        """Resume mic audio capture/processing with fresh state."""
        self.flush()
        self._paused_event.clear()
        L.i("[chat] transcriber: resumed")

    @property
    def is_paused(self) -> bool:
        return self._paused_event.is_set()

    def _audio_callback(
        self, indata: np.ndarray, frames: int, time, status: sounddevice.CallbackFlags
    ) -> None:
        if self._stop_event.is_set():
            if self._callback_stop is not None:
                raise self._callback_stop
            return
        if self._paused_event.is_set():
            return
        chunk = indata[:, 0].copy()
        # Publish from the PortAudio cadence (~15.6 Hz) rather than from the
        # processing loop, which is intentionally blocked during Whisper STT.
        self._latest_input_rms = float(np.sqrt(np.mean(chunk**2)))
        self._audio_queue.put_nowait(chunk)

    def _processing_loop(self) -> None:
        buffer = np.array([], dtype=np.float32)
        silence_samples = 0
        speech_detected = False
        speech_peak_rms = 0.0

        silence_samples_needed = int(self.silence_duration_s * WHISPER_SAMPLERATE)
        min_samples = int(self.min_chunk_duration_s * WHISPER_SAMPLERATE)
        max_samples = int(self.max_chunk_duration_s * WHISPER_SAMPLERATE)
        pre_speech_pad_samples = int(self.pre_speech_pad_s * WHISPER_SAMPLERATE)
        noise_window_blocks = max(
            1, int(self.noise_window_s * WHISPER_SAMPLERATE / self.BLOCKSIZE)
        )
        min_noise_blocks = max(3, int(0.3 * WHISPER_SAMPLERATE / self.BLOCKSIZE))
        recent_rms: collections.deque[float] = collections.deque(
            maxlen=noise_window_blocks
        )
        last_debug_at = 0.0

        def recent_noise_floor() -> float:
            """
            Return a robust estimate of current ambient input level.

            The old endpointing used a fixed RMS threshold, so a mic/noise-floor
            change could make ordinary room tone look like continuous speech.  A
            low percentile tracks background hum/fan noise while mostly ignoring
            brief speech peaks.
            """
            if not recent_rms:
                return max(1e-6, self.silence_threshold / self.speech_start_noise_ratio)
            return max(1e-6, float(np.percentile(np.array(recent_rms), 20)))

        while not self._stop_event.is_set():
            try:
                chunk = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if chunk is None:  # stop sentinel
                break

            if self._flush_event.is_set() or self._paused_event.is_set():
                buffer = np.array([], dtype=np.float32)
                silence_samples = 0
                speech_detected = False
                speech_peak_rms = 0.0
                recent_rms.clear()
                self._flush_event.clear()
                if self._paused_event.is_set():
                    continue

            buffer = np.concatenate((buffer, chunk))

            rms = float(np.sqrt(np.mean(chunk**2)))
            noise_floor = recent_noise_floor()

            # Confirm that the buffer actually contains speech rather than a
            # steady elevated noise floor. Keep this start gate somewhat more
            # permissive than the stop gate because short conversational
            # utterances often have a soft onset, and a conservative adaptive
            # ratio can miss them entirely.
            has_noise_history = len(recent_rms) >= min_noise_blocks
            speech_start_threshold = max(
                self.silence_threshold
                if has_noise_history
                else self.silence_threshold * 1.25,
                noise_floor * self.speech_start_noise_ratio,
            )
            if not speech_detected and rms >= speech_start_threshold:
                speech_detected = True
                speech_peak_rms = rms
                if len(buffer) > pre_speech_pad_samples:
                    buffer = buffer[-pre_speech_pad_samples:]
            elif speech_detected:
                speech_peak_rms = max(speech_peak_rms, rms)

            # Once speech has been seen, treat return-to-background as silence.
            # The gate follows the ambient floor but is capped relative to the
            # utterance peak so speech-polluted noise history cannot make quiet
            # parts of the utterance look like silence.
            silence_gate = max(
                self.silence_threshold,
                min(
                    noise_floor * self.silence_noise_ratio,
                    speech_peak_rms * self.peak_silence_ratio,
                ),
            )

            if speech_detected and rms <= silence_gate:
                silence_samples += len(chunk)
            elif speech_detected:
                silence_samples = 0

            should_dispatch = (
                speech_detected
                and silence_samples >= silence_samples_needed
                and len(buffer) >= min_samples
            ) or (speech_detected and len(buffer) >= max_samples)

            if self.debug_vad:
                now = time.perf_counter()
                if now - last_debug_at >= self.debug_vad_interval_s or should_dispatch:
                    last_debug_at = now
                    L.i(
                        "[VAD] "
                        f"rms={rms:.5f} "
                        f"floor={noise_floor:.5f} "
                        f"start>={speech_start_threshold:.5f} "
                        f"silence<={silence_gate:.5f} "
                        f"peak={speech_peak_rms:.5f} "
                        f"silence={silence_samples / WHISPER_SAMPLERATE:.2f}s "
                        f"buffer={len(buffer) / WHISPER_SAMPLERATE:.2f}s "
                        f"history={len(recent_rms)}/{noise_window_blocks} "
                        f"speech={speech_detected} "
                        f"dispatch={should_dispatch}"
                    )

            if should_dispatch and len(buffer) > 0:
                if self.on_chunk_dispatched:
                    self.on_chunk_dispatched(len(buffer) / WHISPER_SAMPLERATE)
                self._transcribe_and_callback(buffer)
                buffer = np.array([], dtype=np.float32)
                silence_samples = 0
                speech_detected = False
                speech_peak_rms = 0.0
            elif not speech_detected and len(buffer) >= max_samples:
                # Drop old non-speech audio so waiting quietly before speaking
                # does not force the next utterance to wait for the full window
                # or send a giant leading-silence buffer to Whisper.
                if pre_speech_pad_samples > 0:
                    buffer = buffer[-pre_speech_pad_samples:]
                else:
                    buffer = np.array([], dtype=np.float32)

            recent_rms.append(rms)

        if len(buffer) > 0 and speech_detected:
            if self.on_chunk_dispatched:
                self.on_chunk_dispatched(len(buffer) / WHISPER_SAMPLERATE)
            self._transcribe_and_callback(buffer)

    def _transcribe_and_callback(self, audio: np.ndarray) -> None:
        self._transcription_idle.clear()
        try:
            prepared_sound = Transcriber.prepare_sound_for_whisper(
                Sound(audio, WHISPER_SAMPLERATE)
            )
            transcription, error = ModelWorker.transcribe_audio_blocking(
                self.prefs,
                prepared_sound.data,
                word_timestamps=self.word_timestamps,
                language=self.language,
                console_handler=discard_console_output,
            )
            if error or transcription is None:
                raise RuntimeError(error or "Worker transcription failed")
            segments_list = list(transcription.segments)
            if segments_list:
                self.on_transcription(segments_list, np.copy(prepared_sound.data))  # type: ignore[arg-type]
        except Exception as e:
            message = f"RealtimeTranscriber transcription error: {e}"
            if self.on_error is not None:
                self.on_error(message)
            else:
                print(message)
        finally:
            self._transcription_idle.set()


# ---


@contextmanager
def block_sigint_during_stream_start() -> Iterator[None]:
    """
    On POSIX, block SIGINT while creating the PortAudio stream so the spawned
    audio thread inherits the mask and Ctrl-C stays on the main thread.

    Windows does not expose signal.pthread_sigmask, so stream creation there is
    already the best available behavior and should proceed without masking.
    """
    pthread_sigmask = getattr(signal, "pthread_sigmask", None)
    if pthread_sigmask is None:
        yield
        return

    old_mask = pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
    try:
        yield
    finally:
        pthread_sigmask(signal.SIG_SETMASK, old_mask)
