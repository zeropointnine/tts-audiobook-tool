from unittest.mock import Mock

import pytest

from tts_audiobook_tool import util
from tts_audiobook_tool.app_support import app_hint_util
from tts_audiobook_tool.prefs import Prefs
from tts_audiobook_tool.sound import sound_output
from tts_audiobook_tool.tts import Tts


@pytest.fixture(autouse=True)
def isolate_startup_hint_checks(monkeypatch):
    monkeypatch.setattr(util, "does_import_test_pass", lambda _: True)
    monkeypatch.setattr(util, "is_long_path_enabled", lambda: True)
    monkeypatch.setattr(Tts, "get_available_tts_models", staticmethod(lambda: []))


def test_sound_output_hint_shows_probe_error_once(monkeypatch, capsys):
    # A healthy run doesn't mark the hint seen; a failed run persists it across restarts.
    error = "PortAudio library not found. Install PortAudio to use local audio."
    probe = Mock(side_effect=["", error])
    monkeypatch.setattr(sound_output, "get_sound_output_error", probe)

    app_hint_util.show_shared_startup_hints(Prefs(), is_server=False)
    assert capsys.readouterr().out == ""

    app_hint_util.show_shared_startup_hints(Prefs.load(), is_server=False)
    out = capsys.readouterr().out
    assert error in out
    assert "%1" not in out

    app_hint_util.show_shared_startup_hints(Prefs.load(), is_server=False)
    assert capsys.readouterr().out == ""
    assert probe.call_count == 2


def test_server_startup_hints_do_not_probe_audio_output(monkeypatch):
    probe = Mock()
    monkeypatch.setattr(sound_output, "get_sound_output_error", probe)

    app_hint_util.show_shared_startup_hints(Prefs(), is_server=True)

    probe.assert_not_called()
