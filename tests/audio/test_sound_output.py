import subprocess
import sys
import textwrap
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tts_audiobook_tool.sound import sound_output


class FakePortAudioError(Exception):
    pass


def test_output_check_recovers_after_a_device_becomes_available(monkeypatch):
    # A prior absence is not cached, and the preflight never opens a device.
    sd = SimpleNamespace(
        default=SimpleNamespace(device=(-1, -1)),
        query_devices=Mock(return_value={"max_output_channels": 2}),
        PortAudioError=FakePortAudioError,
    )
    monkeypatch.setattr(sound_output, "load_sounddevice", lambda: sd)
    assert sound_output.get_sound_output_error() == "No default audio output device is available."
    sd.query_devices.assert_not_called()
    sd.default.device = (-1, 3)
    assert sound_output.get_sound_output_error() == ""
    sd.query_devices.assert_called_once_with(kind="output")


def test_output_query_failure_is_reported(monkeypatch):
    sd = SimpleNamespace(
        default=SimpleNamespace(device=(-1, 3)),
        query_devices=Mock(side_effect=FakePortAudioError("device disappeared")),
        PortAudioError=FakePortAudioError,
    )
    monkeypatch.setattr(sound_output, "load_sounddevice", lambda: sd)
    assert sound_output.get_sound_output_error() == "Could not query the default audio output device: device disappeared"


@pytest.mark.skipif(sys.platform != "linux", reason="sounddevice may bundle native PortAudio on other platforms")
def test_interactive_app_import_and_chimes_without_portaudio():
    # Simulate the real Linux import failure without changing the host's installed libraries.
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent('''
            import ctypes.util
            import sys

            find_library = ctypes.util.find_library
            def hide_portaudio(name):
                return None if "portaudio" in name.lower() else find_library(name)
            ctypes.util.find_library = hide_portaudio

            from tts_audiobook_tool.app import App
            from tts_audiobook_tool import app_support
            from tts_audiobook_tool.sound.sound_device_stream import SoundDeviceStream
            from tts_audiobook_tool.sound.sound_output import get_sound_output_error

            assert "sounddevice" not in sys.modules
            assert "PortAudio library not found" in get_sound_output_error()
            assert SoundDeviceStream().start() is False
            app_support.play_done_sound()
            app_support.play_fatal_gen_sound()
        ''')],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
