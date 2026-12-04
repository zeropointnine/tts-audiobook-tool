from pathlib import Path

from tts_audiobook_tool.textual import picker_app
from tts_audiobook_tool.textual.fspicker import PickerScreen, PickSpec
from tts_audiobook_tool.textual.picker_app import PickerApp, run_picker
from tts_audiobook_tool.text_util import strip_ansi_codes
from textual_editor_stubs import run, wait_until


def test_escape_exits_with_empty_string(tmp_path: Path) -> None:
    # The host app turns the screen's None (cancel) into ""
    app = PickerApp(PickerScreen(PickSpec.choose_directory(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            await pilot.press("escape")
            await wait_until(pilot, lambda: app.return_value is not None, what="exit")

    run(exercise())
    assert app.return_value == ""


class _StubApp:
    """Stands in for PickerApp so run_picker runs without a terminal."""
    result: str | None = ""
    exception: Exception | None = None

    def __init__(self, picker) -> None:
        self.picker = picker
        self._exception = _StubApp.exception

    def run(self, inline: bool) -> str | None:
        assert inline is False
        return _StubApp.result


def _use_stub_app(monkeypatch, result: str | None, exception: Exception | None = None) -> None:
    _StubApp.result = result
    _StubApp.exception = exception
    monkeypatch.setattr(picker_app, "PickerApp", _StubApp)


def test_chosen_path_is_normalized_and_echoed(monkeypatch, tmp_path: Path, capsys) -> None:
    # Like ask_file_path's GUI branch, the chosen path is echoed into the terminal flow
    _use_stub_app(monkeypatch, str(tmp_path / "x" / ".." / "book.epub"))

    path = run_picker(PickerScreen(PickSpec.choose_file(), tmp_path, title="Select EPUB file:"))

    assert path == str(tmp_path / "book.epub")
    # The trailing ":" of the title is dropped after the picker's name
    out = strip_ansi_codes(capsys.readouterr().out)
    assert out == f"File picker: Select EPUB file\n{tmp_path / 'book.epub'}\n\n"


def test_directory_picker_is_named_as_such(monkeypatch, tmp_path: Path, capsys) -> None:
    _use_stub_app(monkeypatch, "")
    run_picker(PickerScreen(PickSpec.choose_directory(), tmp_path, title="Select project"))
    assert "Directory picker: " in capsys.readouterr().out


def test_cancel_returns_empty_string(monkeypatch, tmp_path: Path) -> None:
    _use_stub_app(monkeypatch, "")
    assert run_picker(PickerScreen(PickSpec.choose_file(), tmp_path, title="title")) == ""


def test_app_failure_is_reported_and_returns_empty_string(monkeypatch, tmp_path: Path) -> None:
    errors = []
    _use_stub_app(monkeypatch, None, exception=ValueError("boom"))
    monkeypatch.setattr(picker_app.ask, "ask_error", errors.append)

    assert run_picker(PickerScreen(PickSpec.choose_file(), tmp_path, title="title")) == ""
    assert errors == ["ValueError: boom"]
