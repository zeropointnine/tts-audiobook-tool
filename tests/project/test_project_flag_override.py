from __future__ import annotations

import json
from pathlib import Path

import pytest

from tts_audiobook_tool.prefs import Prefs
from tts_audiobook_tool.project_support.project_load_util import ProjectLoadUtil
from tts_audiobook_tool.start import Start, resolve_project_override


def _valid(path: str) -> str:
    return ""

def _invalid(path: str) -> str:
    return f"Doesn't exist: {path}"

def _report_should_not_be_called() -> None:
    raise AssertionError("report_invalid should not be called")

def _confirm_should_not_be_called(message: str) -> bool:
    raise AssertionError(f"confirm should not be called (got {message!r})")

def _enter_should_not_be_called() -> None:
    raise AssertionError("enter_to_continue should not be called")


# --- Pure helper ---

def test_valid_override_returns_path_and_continues():
    assert resolve_project_override(
        "/p/new", "/p/stored", _valid, _report_should_not_be_called, _confirm_should_not_be_called, _enter_should_not_be_called
    ) == ("/p/new", True)

def test_invalid_with_stored_and_yes_keeps_stored():
    # report_invalid is expected to be called (error is shown before the prompt)
    assert resolve_project_override(
        "/p/bad", "/p/stored", _invalid, lambda: None, lambda m: True, _enter_should_not_be_called
    ) == ("/p/stored", True)

def test_invalid_with_stored_and_no_aborts():
    assert resolve_project_override(
        "/p/bad", "/p/stored", _invalid, lambda: None, lambda m: False, _enter_should_not_be_called
    ) == ("", False)

def test_invalid_without_stored_prompts_enter_and_continues_empty():
    calls: list[str] = []
    assert resolve_project_override(
        "/p/bad", "", _invalid, lambda: calls.append("report"), _confirm_should_not_be_called,
        lambda: calls.append("enter"),
    ) == ("", True)
    assert calls == ["report", "enter"]

def test_invalid_reports_before_any_prompt():
    calls: list[str] = []
    resolve_project_override(
        "/p/bad", "/p/stored", _invalid, lambda: calls.append("report"),
        lambda m: calls.append("confirm") or True, lambda: None,
    )
    assert calls == ["report", "confirm"]


# --- apply_project_override integration (app mode) ---

def _make_start(monkeypatch, args: list[str], stored_project_dir: str) -> Start:
    """Builds a Start instance with the given CLI args, bypassing argparse."""
    monkeypatch.setattr("sys.argv", ["tts_audiobook_tool", *args])

    Path(Prefs.get_file_path()).write_text(json.dumps({"project_dir": stored_project_dir}), encoding="utf-8")

    start = Start.__new__(Start)
    start.is_server = "--server" in args
    start.server_host = "127.0.0.1"
    start.server_port = 5001
    start.project_path = args[args.index("--project") + 1] if "--project" in args else ""
    return start

def _stored_project_dir() -> str:
    payload = json.loads(Path(Prefs.get_file_path()).read_text(encoding="utf-8"))
    return payload["project_dir"]

def test_no_flag_is_noop(monkeypatch, capsys):
    start = _make_start(monkeypatch, [], "/p/stored")

    start.apply_project_override()

    assert _stored_project_dir() == "/p/stored"
    assert capsys.readouterr().out == ""

def test_valid_override_updates_prefs_file(monkeypatch):
    monkeypatch.setattr(ProjectLoadUtil, "is_valid_project_dir", staticmethod(lambda d: ""))
    start = _make_start(monkeypatch, ["--project", "/p/new"], "/p/stored")

    start.apply_project_override()

    assert _stored_project_dir() == "/p/new"

def test_invalid_no_stored_prompts_enter_and_continues_with_empty_path(monkeypatch, capsys):
    monkeypatch.setattr(ProjectLoadUtil, "is_valid_project_dir", staticmethod(_invalid))
    enter_calls: list[str] = []
    monkeypatch.setattr("tts_audiobook_tool.ask.ask_enter_to_continue", lambda *args, **kwargs: enter_calls.append("enter"))
    start = _make_start(monkeypatch, ["--project", "/p/bad"], "")

    start.apply_project_override()

    assert _stored_project_dir() == ""
    assert "/p/bad does not appear to be a project directory" in capsys.readouterr().out
    assert enter_calls == ["enter"]

def test_invalid_stored_confirm_yes_keeps_stored(monkeypatch, capsys):
    monkeypatch.setattr(ProjectLoadUtil, "is_valid_project_dir", staticmethod(_invalid))
    confirm_messages: list[str] = []
    monkeypatch.setattr("tts_audiobook_tool.ask.ask_confirm", lambda message: confirm_messages.append(message) or True)
    start = _make_start(monkeypatch, ["--project", "/p/bad"], "/p/stored")

    start.apply_project_override()

    assert _stored_project_dir() == "/p/stored"
    out = capsys.readouterr().out
    assert "/p/bad does not appear to be a project directory" in out
    assert confirm_messages == ["Do you want to load last used project path (/p/stored)?"]

def test_invalid_stored_confirm_no_exits(monkeypatch):
    monkeypatch.setattr(ProjectLoadUtil, "is_valid_project_dir", staticmethod(_invalid))
    monkeypatch.setattr("tts_audiobook_tool.ask.ask_confirm", lambda message: False)
    start = _make_start(monkeypatch, ["--project", "/p/bad"], "/p/stored")

    with pytest.raises(SystemExit) as excinfo:
        start.apply_project_override()

    assert excinfo.value.code == 1
    assert _stored_project_dir() == "/p/stored"


# --- Server mode: validate + exit on failure; never touches prefs, no prompt ---

def test_server_invalid_path_exits_without_touching_prefs_or_prompting(monkeypatch, capsys):
    monkeypatch.setattr(ProjectLoadUtil, "is_valid_project_dir", staticmethod(_invalid))
    confirm_messages: list[str] = []
    monkeypatch.setattr("tts_audiobook_tool.ask.ask_confirm", lambda message: confirm_messages.append(message) or False)
    start = _make_start(monkeypatch, ["--server", "--project", "/p/bad"], "/p/stored")

    with pytest.raises(SystemExit) as excinfo:
        start.apply_project_override()

    assert excinfo.value.code == 1
    assert _stored_project_dir() == "/p/stored"
    assert confirm_messages == []
    assert "does not appear to be a project directory" in capsys.readouterr().out

def test_server_valid_path_is_noop_for_prefs(monkeypatch):
    monkeypatch.setattr(ProjectLoadUtil, "is_valid_project_dir", staticmethod(lambda d: ""))
    start = _make_start(monkeypatch, ["--server", "--project", "/p/new"], "/p/stored")

    start.apply_project_override()

    assert _stored_project_dir() == "/p/stored"


def test_server_start_rejects_invalid_project_before_optional_hint(monkeypatch, tmp_path):
    from tts_audiobook_tool.app_support import app_hint_util

    start = _make_start(monkeypatch, ["--server", "--project", str(tmp_path / "missing")], "")
    # Skip machine-specific checks so the real startup ordering is exercised.
    for check in (
        "init_tts_or_exit",
        "exit_on_wrong_torch_flavor_windows",
        "exit_on_cuda_unavailable_for_cuda_only_model",
        "exit_on_missing_ffmpeg_libs",
        "exit_on_incompatible_chatterbox_package",
        "exit_on_missing_or_outdated_packages",
    ):
        monkeypatch.setattr(start, check, lambda: None)

    def unexpected_hint(*args, **kwargs):
        pytest.fail("Server reached the optional startup hint before rejecting --project")

    monkeypatch.setattr(app_hint_util, "show_shared_startup_hints", unexpected_hint)

    with pytest.raises(SystemExit) as excinfo:
        start.start()

    assert excinfo.value.code == 1
