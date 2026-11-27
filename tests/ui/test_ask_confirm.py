import pytest

from tts_audiobook_tool import ask
from tts_audiobook_tool.text_util import strip_ansi_codes


@pytest.mark.parametrize(
    ("key", "options", "confirmed", "echo"),
    [
        ("Y", {"echo_yes": True}, True, "Y\n"),
        ("y", {"echo_yes": True}, True, "y\n"),
        ("n", {"echo_yes": True}, False, ""),
        ("Y", {}, True, ""),
    ],
)
def test_confirm_echoes_only_an_opted_in_affirmative_hotkey(
    monkeypatch, capsys, key, options, confirmed, echo,
):
    # The echo preserves the key's case and the blank line before follow-up output.
    monkeypatch.setattr(ask, "can_hotkey", True)
    monkeypatch.setattr(ask, "_clear_input_buffer", lambda: None)
    monkeypatch.setattr(ask, "_read_hotkey_windows", lambda: key)
    monkeypatch.setattr(ask, "_read_hotkey_posix", lambda: key)

    assert ask.ask_confirm("Continue?", **options) is confirmed
    assert strip_ansi_codes(capsys.readouterr().out) == f"Continue? \n{echo}\n"


@pytest.mark.parametrize("starts_in_hotkey_mode", [False, True])
def test_confirm_does_not_repeat_line_input_echo(monkeypatch, capsys, starts_in_hotkey_mode):
    # Line input shows the typed answer itself, including after a failed hotkey read.
    def fail_hotkey_read():
        raise OSError("hotkey unavailable")

    def line_input(message, lower, *, extra_line):
        print(f"{message}{' ' if message else ''}Y")
        return "y" if lower else "Y"

    monkeypatch.setattr(ask, "can_hotkey", starts_in_hotkey_mode)
    monkeypatch.setattr(ask, "_clear_input_buffer", lambda: None)
    monkeypatch.setattr(ask, "_read_hotkey_windows", fail_hotkey_read)
    monkeypatch.setattr(ask, "_read_hotkey_posix", fail_hotkey_read)
    monkeypatch.setattr(ask, "ask_input", line_input)

    assert ask.ask_confirm("Continue?", echo_yes=True)
    assert strip_ansi_codes(capsys.readouterr().out) == "Continue? Y\n"
