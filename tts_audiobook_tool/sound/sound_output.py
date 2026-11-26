"""The optional native audio device backend (not used for audio file I/O)."""

from types import ModuleType


class AudioBackendUnavailable(RuntimeError):
    """The sounddevice module or its native backend could not initialize."""


def load_sounddevice() -> ModuleType:
    # Importing sounddevice loads and initializes PortAudio, not just its Python API.
    try:
        import sounddevice as sd
    except Exception as exc:
        if isinstance(exc, OSError) and str(exc) == "PortAudio library not found":
            message = "PortAudio library not found. Install PortAudio to use local audio."
        else:
            message = f"Could not initialize local audio: {exc}"
        raise AudioBackendUnavailable(message) from exc
    return sd


def get_sound_output_error() -> str:
    """Check the default output without opening a stream; an empty string means available."""
    try:
        sd = load_sounddevice()
    except AudioBackendUnavailable as exc:
        return str(exc)

    try:
        default_output = sd.default.device[1]
        if isinstance(default_output, int) and default_output < 0:
            return "No default audio output device is available."
        if not sd.query_devices(kind="output")["max_output_channels"]:
            return "No default audio output device is available."
    except (sd.PortAudioError, OSError, ValueError) as exc:
        return f"Could not query the default audio output device: {exc}"
    return ""
