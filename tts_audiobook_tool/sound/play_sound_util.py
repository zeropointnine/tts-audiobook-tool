import threading
import uuid
from collections.abc import Callable

import numpy as np

from tts_audiobook_tool.app_types import Sound
from tts_audiobook_tool.constants import APP_SAMPLE_RATE
from tts_audiobook_tool.sound.sound_device_stream import SoundDeviceStream
from tts_audiobook_tool.sound.sound_file_util import SoundFileUtil
from tts_audiobook_tool.sound.sound_output import (
    AudioBackendUnavailable,
    get_sound_output_error,
    load_sounddevice,
)


class PlaySoundUtil:
    """Plays one clip at a time, reporting start errors separately from later failures."""

    _current_playback_thread: threading.Thread | None = None
    _stop_playback_event: threading.Event | None = None
    _current_sound_id = ""
    _playback_operation_lock = threading.RLock()
    _playback_state_lock = threading.Lock()

    @staticmethod
    def play_sound_file_async(
        path: str, *, on_error: Callable[[str], None] | None = None
    ) -> tuple[str, str]:
        """Return the playback ID or an error loading the file or starting playback."""
        result = SoundFileUtil.load(path, target_sr=APP_SAMPLE_RATE)
        if isinstance(result, str):
            return "", result
        return PlaySoundUtil.play_sound_async(result, on_error=on_error)

    @staticmethod
    def play_sound_async(
        sound: Sound, *, on_error: Callable[[str], None] | None = None
    ) -> tuple[str, str]:
        """Start playback and return (id, error). Later errors go to on_error on a worker thread."""
        with PlaySoundUtil._playback_operation_lock:
            PlaySoundUtil.stop_sound_async()
            error = get_sound_output_error()
            if error:
                return "", error
            try:
                sd = load_sounddevice()
            except AudioBackendUnavailable as exc:
                return "", str(exc)

            sound_data = sound.data.reshape(-1, 1) if sound.data.ndim == 1 else sound.data
            sound_id = uuid.uuid4().hex
            stop_event = threading.Event()
            finished = threading.Event()
            current_frame = 0

            def callback(outdata: np.ndarray, frames: int, _time, _status) -> None:
                nonlocal current_frame
                count = min(frames, len(sound_data) - current_frame)
                outdata[:count] = sound_data[current_frame : current_frame + count]
                outdata[count:] = 0
                current_frame += count
                # CallbackStop drains the last block already copied to outdata.
                if current_frame == len(sound_data):
                    raise sd.CallbackStop

            stream = None
            try:
                with SoundDeviceStream.block_sigint_during_stream_start():
                    stream = sd.OutputStream(
                        samplerate=sound.sr,
                        channels=sound_data.shape[1],
                        callback=callback,
                        dtype="float32",
                        finished_callback=finished.set,
                    )
                    stream.start()
            except (sd.PortAudioError, OSError, ValueError) as exc:
                if stream is not None:
                    try:
                        stream.close()
                    except (sd.PortAudioError, OSError):
                        pass
                return "", f"Could not start audio output: {exc}"

            def monitor_playback() -> None:
                error = ""
                try:
                    # Some host APIs can stop driving callbacks after device loss.
                    # Do not wait forever for finished_callback in that case.
                    while not stop_event.is_set() and not finished.wait(0.05):
                        if not stream.active:
                            break
                    if stop_event.is_set():
                        stream.abort()
                    elif current_frame < len(sound_data):
                        error = "Audio output stopped before playback finished."
                except (sd.PortAudioError, OSError) as exc:
                    error = f"Audio playback failed: {exc}"
                finally:
                    try:
                        stream.close()
                    except (sd.PortAudioError, OSError) as exc:
                        error = error or f"Could not close audio output: {exc}"
                    finally:
                        with PlaySoundUtil._playback_state_lock:
                            if PlaySoundUtil._current_sound_id == sound_id:
                                PlaySoundUtil._current_sound_id = ""
                                PlaySoundUtil._current_playback_thread = None
                                PlaySoundUtil._stop_playback_event = None
                if error and on_error is not None and not stop_event.is_set():
                    on_error(error)

            thread = threading.Thread(target=monitor_playback, daemon=True)
            with PlaySoundUtil._playback_state_lock:
                PlaySoundUtil._current_sound_id = sound_id
                PlaySoundUtil._current_playback_thread = thread
                PlaySoundUtil._stop_playback_event = stop_event
                thread.start()
            return sound_id, ""

    @staticmethod
    def current_sound_id() -> str:
        """Return the active sound ID, or an empty string if no sound is playing."""
        with PlaySoundUtil._playback_state_lock:
            return PlaySoundUtil._current_sound_id

    @staticmethod
    def stop_sound_async() -> bool:
        """Request cancellation. Return True if a sound was playing."""
        with PlaySoundUtil._playback_operation_lock:
            with PlaySoundUtil._playback_state_lock:
                thread = PlaySoundUtil._current_playback_thread
                stop_event = PlaySoundUtil._stop_playback_event
            if thread is None or stop_event is None:
                return False
            stop_event.set()
            if thread is not threading.current_thread():
                thread.join(timeout=0.5)
            return True
