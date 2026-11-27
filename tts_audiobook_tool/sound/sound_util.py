import base64
import mimetypes
import librosa
import numpy as np
from numpy import ndarray
import numpy
from tts_audiobook_tool.app_types import Sound
from tts_audiobook_tool.sound.sound_file_util import SoundFileUtil
from tts_audiobook_tool.constants import *
from tts_audiobook_tool.util import *

class SoundUtil:
    """
    "Core" sound utility functions
    """

    @staticmethod
    def resample_if_necessary(sound: Sound, target_sr: int) -> Sound:
        """
        Returns new Sound with target sample rate (or identity if unnecessary)
        """        
        if sound.sr == target_sr:
            return sound
        new_data = librosa.resample(sound.data, orig_sr=sound.sr, target_sr=target_sr, res_type="soxr_hq")
        return Sound(new_data, target_sr)

    @staticmethod
    def warm_up_resampler() -> None:
        """
        librosa sets up resampling on its first call, which takes about a
        second. Call this ahead of latency-sensitive playback.
        """
        librosa.resample(
            np.zeros(64, dtype=np.float32),
            orig_sr=APP_SAMPLE_RATE // 2, target_sr=APP_SAMPLE_RATE, res_type="soxr_hq",
        )

    @staticmethod
    def seconds_to_sample_index(seconds: float, sample_rate: int) -> int:
        """Round a boundary to the nearest sample, tolerating float drift."""
        return round(seconds * sample_rate)

    @staticmethod
    def trim(sound: Sound, start_time: float | None, end_time: float | None) -> Sound:

        if start_time is None:
            start_time = 0
        if end_time is None:
            end_time = sound.duration
        if end_time > sound.duration:
            # TODO: something is reporting an end_time that is longer than the sound duration :/
            end_time = sound.duration

        start_samples = SoundUtil.seconds_to_sample_index(start_time, sound.sr)
        end_samples = SoundUtil.seconds_to_sample_index(end_time, sound.sr)
        if end_samples > len(sound.data):
            end_samples = len(sound.data)

        # Ensure valid trim range
        if not (0 <= start_samples < end_samples <= len(sound.data)):
            raise ValueError(f"Invalid trim range - start {start_time} end {end_time} duration {sound.duration}")

        trimmed_data = sound.data[start_samples : end_samples]
        trimmed_data = np.copy(trimmed_data) # Create a copy to ensure it's not a view

        return Sound(trimmed_data, sound.sr)

    @staticmethod
    def normalize(arr: ndarray, headroom_db: float = 0.0) -> np.ndarray:
        """
        Does peak normalization of audio, with specified headroom in dB (use positive number)
        """
        # Convert dB to linear scale
        if headroom_db < 0:
            headroom_db = 0
        headroom_linear = 10 ** (-headroom_db / 20)

        # Peak normalize to 1.0, then apply headroom
        normalized_arr = librosa.util.normalize(arr, norm=np.inf) * headroom_linear

        return normalized_arr

    @staticmethod
    def attenuate_if_necessary(arr: ndarray, headroom_db: float = 0.0) -> np.ndarray:
        """
        Only attenuates audio if peak exceeds allowed ceiling.
        Does not amplify quieter audio.
        """
        if headroom_db < 0:
            headroom_db = 0
        headroom_linear = 10 ** (-headroom_db / 20)

        peak = np.max(np.abs(arr))
        if peak <= 0 or peak <= headroom_linear:
            return arr

        return arr * (headroom_linear / peak)

    @staticmethod
    def is_data_invalid(sound: Sound) -> list[str]:
        """ Returns list of 'reasons' why sound data is invalid """

        if not isinstance(sound.data, np.ndarray):
            return [f"Data is not a NumPy array, but {type(sound.data)}"]

        # Check for empty data or incorrect dimensions
        if sound.data.size == 0 or sound.data.ndim not in [1, 2]:
            return [f"Invalid shape or empty data. Shape: {sound.data.shape}"]

        reasons = []

        if np.isnan(sound.data).any():
            reasons.append("Data contains NaN value/s")

        if np.isinf(sound.data).any():
            reasons.append("Data contains Inf value/s")

        if np.max(np.abs(sound.data)) > 1.0:
            reasons.append(f"Value/s out of range, max value found: {np.max(np.abs(sound.data)):.2f}")

        return reasons

    @staticmethod
    def add_silence(sound: Sound, duration: float) -> Sound:
        silence = np.zeros(int(sound.sr * duration), dtype=sound.data.dtype) # Match dtype for concatenation
        new_data = np.concatenate([sound.data, silence])
        new_sound = Sound(new_data, sound.sr)
        return new_sound

    @staticmethod
    def make_silence_sound(seconds: float, sr: int, dtype: np.dtype) -> Sound:
        data = np.zeros(int(sr * seconds), dtype=dtype)
        return Sound(data, sr)

    @staticmethod
    def as_stereo(data: np.ndarray) -> np.ndarray:
        """ Mono (n,) -> (n, 2), the same signal in both channels; stereo as is """
        return np.stack([data, data], axis=1) if data.ndim == 1 else data

    @staticmethod
    def center_in_silence(
        sound: Sound,
        total_duration: float,
        preceding_silence: float = 0.0,
        following_silence: float = 0.0,
    ) -> Sound:
        """
        Pads mono `sound` with leading and trailing silence so that its total
        length is `int(sr * total_duration)` samples, with the sound centered
        (an odd remainder sample goes to the end).

        `preceding_silence` / `following_silence` are seconds of silence already
        adjacent to the result on either side (eg pseudo-silence at the ends of
        neighboring segments). They count toward the total, so the padding is
        reduced by their sum and split to keep the sound centered in the whole
        gap, as far as non-negative padding allows.

        When no padding remains, the sound is returned unchanged (never
        truncated).
        """
        sr = sound.sr
        preceding = int(sr * max(0.0, preceding_silence))
        following = int(sr * max(0.0, following_silence))
        pad = int(sr * total_duration) - len(sound.data) - preceding - following
        if pad <= 0:
            return sound
        # Centered in the whole gap: preceding + lead == following + trail
        lead = min(max((pad + following - preceding) // 2, 0), pad)
        new_data = np.concatenate([
            np.zeros(lead, dtype=sound.data.dtype),
            sound.data,
            np.zeros(pad - lead, dtype=sound.data.dtype),
        ])
        return Sound(new_data, sound.sr)

    @staticmethod
    def append_sound_using_path(base_sound: Sound, appended_sound_path: str) -> Sound:
        """
        Concatenates a Sound using the specified file path to `base_sound`.
        Resamples the loaded sound to match the base sound.
        On error, prints feedback and simply returns the base_sound.
        """

        load_result = SoundFileUtil.load(appended_sound_path)
        if isinstance(load_result, str):
            printt(f"Couldn't load sound {appended_sound_path} {load_result}")
            return base_sound

        appended_sound = load_result
        appended_sound = SoundUtil.resample_if_necessary(appended_sound, base_sound.sr)

        new_data = numpy.concatenate((base_sound.data, appended_sound.data))
        return Sound(new_data, base_sound.sr)

    @staticmethod
    def make_audio_data_uri(sound_file_path: str) -> str:
        mime_type, _ = mimetypes.guess_type(sound_file_path)
        if not mime_type:
            mime_type = "audio/wav"

        with open(sound_file_path, "rb") as sound_file:
            encoded_audio = base64.b64encode(sound_file.read()).decode("ascii")

        return f"data:{mime_type};base64,{encoded_audio}"


