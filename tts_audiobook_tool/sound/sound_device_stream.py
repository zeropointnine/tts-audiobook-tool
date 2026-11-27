from __future__ import annotations

import signal
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, replace
import numpy as np
import threading
from numpy import ndarray
from typing import TYPE_CHECKING, Callable, Iterable, Iterator, Optional
from tts_audiobook_tool.sound.sound_output import load_sounddevice
from tts_audiobook_tool.util import *

if TYPE_CHECKING:
    import sounddevice as sd


@dataclass(frozen=True)
class PlaybackCursor:
    """
    What is audible at one instant, in cumulative-stream frame indices.

    position: the frame being heard while audible; otherwise where playback
        stopped (the end of the last audible chunk), or 0 before any audio.
    audible: False before the first audio, during underruns, and while paused.
        A position frozen at the end of one chunk equals the first frame of the
        next one, so callers must check this flag rather than infer it.
    """
    position: int = 0
    audible: bool = False


@dataclass(frozen=True)
class _PlaybackAnchor:
    """One callback's audio chunk, pinned to the stream clock."""
    dac_time: float  # stream time when the chunk's first frame is heard
    start: int  # cumulative frame index of the chunk's first frame
    end: int  # one past its last frame
    then_silent: bool  # the device outputs silence after this chunk


class SoundDeviceStream:
    """
    A class to stream audio data to the default output device in a separate thread.
    This class manages a buffer of audio data and uses the sounddevice library
    to play it back in realtime.

    # TODO using this causes app exit to take a long time?
    """

    # Far more than the callbacks that can be scheduled ahead of the DAC
    _MAX_ANCHORS = 32

    @staticmethod
    @contextmanager
    def block_sigint_during_stream_start() -> Iterator[None]:
        """
        On POSIX, block SIGINT while creating the PortAudio stream so the spawned
        audio thread inherits the mask and Ctrl-C stays on the main thread.

        Windows does not provide signal.pthread_sigmask, so skip masking there.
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

    def __init__(
        self,
        sample_rate: int = APP_SAMPLE_RATE,
        *,
        blocksize: int = 8192,
        latency: str = "high",
        pause_requested: Callable[[], bool] | None = None,
        channels: int = 1,
    ):
        """
        Initializes the AudioStreamer.

        Args:
            sample_rate (int): The sample rate for the output audio stream (e.g., 44100).
            blocksize (int): The number of frames per output callback.
            latency (str): The requested output device latency.
            pause_requested: Optional predicate checked each callback; while true,
                output silence without consuming buffered audio.
            channels: 1 (mono) or 2 (stereo). Sample counts and positions
                are always in frames (one sample per channel).
        """
        if channels not in (1, 2):
            raise ValueError(f"Unsupported channel count: {channels}")

        # Output device settings and optional externally controlled pause state.
        self.sample_rate = sample_rate
        self.blocksize = blocksize
        self.latency = latency
        self.pause_requested = pause_requested
        self.channels = channels

        # This is the data buffer from which the audio stream callback function draws from to
        # stream the audio in realtime.
        # A numpy array of float32 is highly appropriate for audio processing.
        # Mono: shape (frames,); stereo: (frames, 2).
        self.buffer = self._empty_buffer()

        # Cumulative count of samples ever appended via add_data().
        # Together with len(buffer), gives frames already consumed by the callback.
        self.total_samples_added = 0

        # Clock-anchored playback tracking: one anchor per callback that consumes
        # audio, newest last. Several are kept because callbacks run ahead of the
        # DAC by the output latency, so the chunk being heard is usually not the
        # newest one (see cursor_at()).
        self._anchors: deque[_PlaybackAnchor] = deque(maxlen=SoundDeviceStream._MAX_ANCHORS)
        # last_audio_dac_end: DAC time when the last consumed audio frame will be heard.
        self.last_audio_dac_end: float = 0.0

        # DAC end time of audio scheduled before the most recent
        # clear_buffer(): frames PortAudio already consumed still play out
        # after the buffer drop, so silence detection must consider this
        # tail even though the internal buffer is empty.
        self.cleared_audio_dac_end: float = 0.0

        # A lock is crucial to ensure thread-safe access to the buffer from both the
        # main thread (adding data) and the audio callback thread (consuming data).
        self.lock = threading.Lock()
        self._stop_requested = threading.Event()

        # The sounddevice stream object. It's None until start() is called.
        self.stream: Optional[sd.OutputStream] = None
        self._portaudio_error: type[Exception] = OSError
        self._callback_stop: type[Exception] | None = None

        # State flags
        self.is_paused = False
        self.first_audio_output_callback: Callable[[], None] | None = None
        self.first_audio_output_sample_index: int | None = None

    def _empty_buffer(self) -> ndarray:
        shape = (0,) if self.channels == 1 else (0, self.channels)
        return np.zeros(shape, dtype=np.float32)

    def _callback(self, outdata: ndarray, frames: int, time, status: sd.CallbackFlags) -> None:
        """
        The heart of the audio streamer, called by sounddevice in a separate thread.
        It pulls data from the buffer and sends it to the audio output.
        """
        if self._stop_requested.is_set():
            outdata.fill(0)
            if self._callback_stop is not None:
                raise self._callback_stop
            return

        if status.output_underflow:
            # This can happen if the buffer runs out of data.
            # It's good practice to log or print a warning.
            print("Warning: Output underflow")

        first_audio_output_callback: Callable[[], None] | None = None
        with self.lock:
            if self.is_paused or (self.pause_requested is not None and self.pause_requested()):
                # If paused, stream silence.
                outdata.fill(0)
                self._mark_then_silent()
                return

            # Determine how much data to pull from the buffer
            chunk_size = min(len(self.buffer), frames)

            # Copy data from our buffer to the output buffer
            # The output expects a 2D array (frames, channels), so mono needs a reshape
            chunk = self.buffer[:chunk_size]
            outdata[:chunk_size] = chunk.reshape(-1, 1) if chunk.ndim == 1 else chunk

            # Remove the copied data from our buffer
            self.buffer = self.buffer[chunk_size:]

            # If our buffer ran out before filling the whole output, fill the rest with silence
            if chunk_size < frames:
                outdata[chunk_size:].fill(0)

            # Anchor playback position to the stream clock so the cursor
            # advances continuously and is accurate regardless of audio backend.
            if chunk_size == 0:
                self._mark_then_silent()
            else:
                chunk_start = self.total_samples_added - len(self.buffer) - chunk_size
                chunk_end = chunk_start + chunk_size
                self._anchors.append(_PlaybackAnchor(
                    dac_time=time.outputBufferDacTime,
                    start=chunk_start,
                    end=chunk_end,
                    then_silent=chunk_size < frames,
                ))
                self.last_audio_dac_end = time.outputBufferDacTime + chunk_size / self.sample_rate
                callback_sample_index = self.first_audio_output_sample_index
                if (
                    self.first_audio_output_callback is not None
                    and callback_sample_index is not None
                    and chunk_start <= callback_sample_index < chunk_end
                ):
                    first_audio_output_callback = self.first_audio_output_callback
                    self.first_audio_output_callback = None
                    self.first_audio_output_sample_index = None

        if first_audio_output_callback is not None:
            try:
                first_audio_output_callback()
            except Exception:
                pass

    def _mark_then_silent(self) -> None:
        """Record that the newest chunk is followed by silence. Caller holds the lock."""
        if self._anchors and not self._anchors[-1].then_silent:
            self._anchors[-1] = replace(self._anchors[-1], then_silent=True)

    def add_data(self, data: ndarray) -> tuple[int, int]:
        """
        Adds audio data to the buffer for streaming.

        This method handles converting the data to the required float32 format
        and to the stream's channel count: a mono stream averages multichannel
        data down to mono; a stereo stream plays mono data in both channels.

        Args:
            data (ndarray): A numpy array of audio data. Can be int16, float64, etc.
                            and can be mono (n,) or (n, channels).

        Returns:
            (start_sample, end_sample): the half-open range, in cumulative-stream
            sample indices (frames), that this chunk occupies. Useful for callers that
            want to correlate later playback positions with what was added.
        """
        # --- Handle data shape (match the stream's channel count) ---
        if data.ndim > 1:
            if data.shape[1] != self.channels:
                # Average the channels to create a mono signal
                data = data.mean(axis=1)
            elif self.channels == 1:
                data = data[:, 0]
        if data.ndim == 1 and self.channels == 2:
            data = np.stack([data, data], axis=1)

        # --- Handle data type conversion ---
        # If data is integer (like int16), normalize it to float32 in the range [-1.0, 1.0]
        if np.issubdtype(data.dtype, np.integer):
            # The standard for PCM audio is to divide by the max possible value for the bit depth.
            # For int16, this is 32768.
            max_val = np.iinfo(data.dtype).max
            data = data.astype(np.float32) / max_val
        # If data is already float but not float32, convert it
        elif data.dtype != np.float32:
            data = data.astype(np.float32)

        # Now, append the processed data to the buffer in a thread-safe manner
        with self.lock:
            start = self.total_samples_added
            self.buffer = np.concatenate((self.buffer, data))
            self.total_samples_added += len(data)
            end = self.total_samples_added
        return start, end

    def start(self) -> bool:
        """
        Starts the audio stream.

        If there is no data in the buffer, the stream will start and play silence
        until data is added.

        Returns True if the stream is running afterwards (including if it was
        already running), False if it failed to start.
        """
        # Create and start the output stream, mono unless configured otherwise.
        # Default settings favor a large block size and high latency.
        try:
            if self.stream is not None:
                if self.stream.active:
                    return True
                self.shut_down()

            backend = load_sounddevice()
            self._portaudio_error = backend.PortAudioError
            self._callback_stop = backend.CallbackStop
            # On POSIX, block SIGINT before creating the stream so PortAudio's
            # audio thread inherits the mask — prevents SIGINT from being
            # delivered to that thread and crashing inside a C++ recursive_mutex.
            with SoundDeviceStream.block_sigint_during_stream_start():
                stream: sd.OutputStream = backend.OutputStream(
                    samplerate=self.sample_rate,
                    channels=self.channels,
                    callback=self._callback,
                    dtype=np.float32,  # We work with float32 internally
                    blocksize=self.blocksize,
                    latency=self.latency
                )
                self.stream = stream
                stream.start()
        except Exception:
            self.shut_down()
            return False
        return True

    def clear_buffer(self) -> None:
        """
        Drops all queued audio without closing the stream. Use to abort
        playback mid-response (e.g. Ctrl-C) while keeping the stream
        alive for the next response.

        Resets position-tracking state so the cursor returns to 0
        (not audible) until the next callback fires, and resets
        total_samples_added so sample indices from add_data() restart
        from 0 for the next response.

        Audio the device already consumed keeps playing until its DAC end
        time; that deadline is remembered in cleared_audio_dac_end so
        is_playback_complete stays False until the tail is actually heard.
        """
        with self.lock:
            self.cleared_audio_dac_end = max(
                self.cleared_audio_dac_end, self.last_audio_dac_end
            )
            self.buffer = self._empty_buffer()
            self.total_samples_added = 0
            self._anchors.clear()
            self.last_audio_dac_end = 0.0
            self.first_audio_output_callback = None
            self.first_audio_output_sample_index = None

    def set_first_audio_output_callback(self, sample_index: int, callback: Callable[[], None] | None) -> None:
        with self.lock:
            self.first_audio_output_sample_index = sample_index
            self.first_audio_output_callback = callback

    def shut_down(self) -> None:
        """
        Stops and closes the audio stream, releasing all resources.
        The buffer is also cleared.
        """
        stream = self.stream
        self.stream = None
        if stream is not None:
            # PortAudio may leave a partially-created stream object behind when
            # start() fails. Always attempt close even if stop raises, and do
            # not let best-effort device teardown mask the caller's real error.
            try:
                try:
                    stream.stop()
                finally:
                    stream.close()
            except Exception:
                pass
        self.clear_buffer()

    @property
    def output_latency(self) -> float:
        """Returns the actual output latency of the PortAudio stream in seconds, or 0 if not started."""
        stream = self.stream
        if stream is not None:
            try:
                return stream.latency  # type: ignore
            except (self._portaudio_error, OSError):
                pass
        return 0.0

    @property
    def buffer_duration(self) -> float:
        """
        Returns the current duration of the audio in the 'external' buffer, in seconds.

        Returns:
            float: The duration of the buffered audio in seconds.
        """
        with self.lock:
            # Duration = number of samples / sample rate
            return len(self.buffer) / self.sample_rate

    def silence_duration(self) -> float:
        """
        Seconds since the last consumed audio finished playing, by the stream
        clock: 0 while audio is buffered or still playing, and before any
        audio (or since clear_buffer()). Paused time counts as silence.

        Read just before add_data(), it's a lower bound on the audible gap
        before the new audio, which still needs to reach the device.
        """
        stream = self.stream
        if stream is None:
            return 0.0
        with self.lock:
            if len(self.buffer) or not self._anchors:
                return 0.0
            dac_end = self.last_audio_dac_end
        try:
            now = stream.time
        except (self._portaudio_error, OSError):
            return 0.0
        return max(0.0, now - dac_end)

    @property
    def played_samples(self) -> int:
        """
        Samples already consumed by the audio callback, in cumulative-stream
        indices: everything appended minus whatever is still buffered.

        Unlike play_position_samples this is a pure sample count with no
        stream-clock or PortAudio latency involved, so it is immune to
        backend latency quirks.  It advances at 1x device time while the
        buffer is non-empty and freezes at total_samples_added when the
        buffer drains, so callers can extrapolate it between anchor reads.
        """
        with self.lock:
            return max(0, self.total_samples_added - len(self.buffer))

    def cursor(self) -> PlaybackCursor:
        """
        What is audible right now. Uses the PortAudio stream clock (stream.time)
        against the outputBufferDacTime recorded in each callback, so it is
        accurate regardless of audio backend (ALSA, PulseAudio, PipeWire, etc.)
        and does not rely on the reported latency. See cursor_at().
        """
        stream = self.stream
        if stream is None:
            return PlaybackCursor()
        with self.lock:
            anchors = tuple(self._anchors)
        try:
            now = stream.time
        except (self._portaudio_error, OSError):
            # Stream may be stopping/closed concurrently while another thread
            # is sampling playback position during Ctrl-C teardown.
            return PlaybackCursor()
        return SoundDeviceStream.cursor_at(anchors, self.sample_rate, now)

    @staticmethod
    def cursor_at(
        anchors: Iterable[_PlaybackAnchor], sample_rate: int, now: float
    ) -> PlaybackCursor:
        """
        Pure cursor derivation from callback anchors (oldest first) and the
        stream clock.

        The chunk being heard is the newest one whose DAC time has arrived;
        newer anchors belong to callbacks still running ahead of the DAC.
        Extrapolation stops at that chunk's end, so the position never runs
        ahead into audio that isn't audible yet, and it never moves backwards
        when a later callback re-anchors (each chunk starts where the
        previous one ended).

        Past the end of a chunk, playback counts as audible unless the chunk
        is known to be followed by silence (underrun or pause). Back-to-back
        chunks can leave a sliver of clock jitter between them, which must
        not read as a gap.
        """
        current: _PlaybackAnchor | None = None
        for anchor in anchors:
            if anchor.dac_time <= now:
                current = anchor
        if current is None:
            return PlaybackCursor()
        position = current.start + int((now - current.dac_time) * sample_rate)
        if position < current.end:
            return PlaybackCursor(position, True)
        return PlaybackCursor(current.end, not current.then_silent)

    @property
    def play_position_samples(self) -> int:
        """Current cursor position in cumulative-stream frames; see cursor()."""
        return self.cursor().position

    @property
    def play_position_seconds(self) -> float:
        return self.play_position_samples / self.sample_rate

    @property
    def is_playback_complete(self) -> bool:
        """
        True once the last audio sample has actually been heard — i.e. the
        internal buffer is empty AND the stream clock has passed the DAC end
        time of the last chunk, including any tail left scheduled by a
        clear_buffer().  Use this instead of buffer_duration + sleep
        to wait for playback to truly finish.
        """
        stream = self.stream
        if stream is None:
            return True
        with self.lock:
            buf_empty = len(self.buffer) == 0
            dac_end = max(self.last_audio_dac_end, self.cleared_audio_dac_end)
        try:
            return buf_empty and stream.time >= dac_end
        except (self._portaudio_error, OSError):
            # Treat a concurrently torn-down stream as effectively done for
            # shutdown/wait logic.
            return True

    def pause(self) -> None:
        """
        Pauses the audio stream. While paused, the stream will output silence.
        """
        print("Pausing stream.")
        # This flag is checked by the callback function.
        # Setting a boolean is an atomic operation in Python, but using a lock is best practice
        # for consistency and to avoid subtle race conditions.
        with self.lock:
            self.is_paused = True

    def unpause(self) -> None:
        """
        Resumes the audio stream after it has been paused.
        """
        print("Unpausing stream.")
        with self.lock:
            self.is_paused = False
