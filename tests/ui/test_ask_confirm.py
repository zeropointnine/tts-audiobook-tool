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


@pytest.mark.parametrize("ack_key", ["\r", "\n", "\x1b"])
def test_enter_to_continue_accepts_enter_or_lone_escape(monkeypatch, ack_key):
    # Other keys (including escape sequences such as arrow keys) are ignored
    # until Enter or a lone Escape arrives.
    keys = iter(["x", "\x1b[A", ack_key, "unreachable"])
    monkeypatch.setattr(ask, "can_hotkey", True)
    monkeypatch.setattr(ask, "_clear_input_buffer", lambda: None)
    monkeypatch.setattr(ask, "_read_hotkey_windows", lambda: next(keys))
    monkeypatch.setattr(ask, "_read_hotkey_posix", lambda: next(keys))

    ask.ask_enter_to_continue()

    assert next(keys) == "unreachable"


def test_enter_to_continue_returns_after_hotkey_read_failure(monkeypatch):
    # The downgrade to line input must not leave the prompt looping forever.
    def fail_hotkey_read():
        raise OSError("hotkey unavailable")

    monkeypatch.setattr(ask, "can_hotkey", True)
    monkeypatch.setattr(ask, "_clear_input_buffer", lambda: None)
    monkeypatch.setattr(ask, "_read_hotkey_windows", fail_hotkey_read)
    monkeypatch.setattr(ask, "_read_hotkey_posix", fail_hotkey_read)
    monkeypatch.setattr(ask, "ask_input", lambda *_args, **_kwargs: "")

    ask.ask_enter_to_continue()

    assert ask.can_hotkey is False
