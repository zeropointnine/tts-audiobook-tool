import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from tts_audiobook_tool.app_types import Sound
from tts_audiobook_tool.sound import play_sound_util
from tts_audiobook_tool.sound.play_sound_util import PlaySoundUtil


class FakePortAudioError(Exception):
    pass


class FakeCallbackStop(Exception):
    pass


class FakeOutputStream:
    def __init__(self, **kwargs):
        self.callback = kwargs["callback"]
        self.finished_callback = kwargs["finished_callback"]
        self.active = False
        self.closed = False
        self.aborted = False

    def start(self):
        self.active = True

    def close(self):
        self.closed = True

    def abort(self):
        self.aborted = True


@pytest.fixture
def device(monkeypatch):
    # Drive the output callbacks without opening a system audio device.
    output_stream = Mock(side_effect=FakeOutputStream)
    sd = SimpleNamespace(OutputStream=output_stream, PortAudioError=FakePortAudioError, CallbackStop=FakeCallbackStop)
    monkeypatch.setattr(play_sound_util, "load_sounddevice", lambda: sd)
    monkeypatch.setattr(play_sound_util, "get_sound_output_error", lambda: "")
    yield output_stream
    PlaySoundUtil.stop_sound_async()


def sound():
    return Sound(np.full(10, 0.25, dtype=np.float32), 48000)


def test_final_block_drains_before_playback_id_is_cleared(device) -> None:
    stream = FakeOutputStream(callback=None, finished_callback=None)
    kwargs = {}

    def create_stream(**params):
        kwargs.update(params)
        return stream

    device.side_effect = create_stream
    on_error = Mock()
    sound_id, error = PlaySoundUtil.play_sound_async(sound(), on_error=on_error)
    assert sound_id and not error
    assert PlaySoundUtil.current_sound_id() == sound_id
    thread = PlaySoundUtil._current_playback_thread
    assert thread is not None

    out = np.empty((16, 1), dtype=np.float32)
    with pytest.raises(FakeCallbackStop):
        kwargs["callback"](out, len(out), None, None)
    np.testing.assert_array_equal(out[:, 0], [0.25] * 10 + [0] * 6)
    assert PlaySoundUtil.current_sound_id() == sound_id
    kwargs["finished_callback"]()
    thread.join(timeout=1)
    assert PlaySoundUtil.current_sound_id() == ""
    assert stream.closed
    on_error.assert_not_called()


def test_preflight_failure_does_not_open_output_stream(device, monkeypatch) -> None:
    monkeypatch.setattr(play_sound_util, "get_sound_output_error", lambda: "No output device")
    assert PlaySoundUtil.play_sound_async(sound()) == ("", "No output device")
    device.assert_not_called()


def test_start_failure_closes_stream_and_never_returns_playing_id(device) -> None:
    stream = FakeOutputStream(callback=None, finished_callback=None)
    stream.start = Mock(side_effect=FakePortAudioError("Device disconnected"))
    device.side_effect = None
    device.return_value = stream
    assert PlaySoundUtil.play_sound_async(sound()) == ("", "Could not start audio output: Device disconnected")
    assert stream.closed
    assert PlaySoundUtil.current_sound_id() == ""


def test_playback_reports_device_loss_without_finished_callback(device) -> None:
    # An inactive stream with unplayed frames must not leave the UI playing forever.
    stream = FakeOutputStream(callback=None, finished_callback=None)
    device.side_effect = None
    device.return_value = stream
    failures = []
    reported = threading.Event()

    def on_error(error: str) -> None:
        failures.append(error)
        reported.set()

    sound_id, error = PlaySoundUtil.play_sound_async(sound(), on_error=on_error)
    assert sound_id and not error
    stream.active = False
    assert reported.wait(timeout=1)
    assert failures == ["Audio output stopped before playback finished."]
    assert stream.closed
    assert PlaySoundUtil.current_sound_id() == ""


def test_cancel_aborts_and_closes_without_reporting_failure(device) -> None:
    stream = FakeOutputStream(callback=None, finished_callback=None)
    device.side_effect = None
    device.return_value = stream
    on_error = Mock()
    sound_id, error = PlaySoundUtil.play_sound_async(sound(), on_error=on_error)
    assert sound_id and not error
    assert PlaySoundUtil.stop_sound_async()
    assert stream.aborted and stream.closed
    assert PlaySoundUtil.current_sound_id() == ""
    on_error.assert_not_called()


def test_play_sound_file_async_returns_playback_result() -> None:
    with (
        patch.object(PlaySoundUtil, "play_sound_async", return_value=("sound-id", "")),
        patch("tts_audiobook_tool.sound.play_sound_util.SoundFileUtil.load", return_value=sound()),
    ):
        assert PlaySoundUtil.play_sound_file_async("sound.wav") == ("sound-id", "")


def test_play_sound_file_async_returns_blank_id_and_load_error() -> None:
    with patch("tts_audiobook_tool.sound.play_sound_util.SoundFileUtil.load", return_value="load failed"):
        assert PlaySoundUtil.play_sound_file_async("sound.wav") == ("", "load failed")
