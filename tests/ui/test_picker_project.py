from pathlib import Path

from tts_audiobook_tool.app_types import FileDialogType
from tts_audiobook_tool.menus import project_menu
from tts_audiobook_tool.menus.project_menu import ProjectMenu
from tts_audiobook_tool.textual.fspicker import PickerScreen, PickSpec
from tts_audiobook_tool.textual.fspicker.parts import DirectoryNavigation
from tts_audiobook_tool.textual.picker_app import PickerApp
from textual_editor_stubs import run, wait_until


def _built_picker(monkeypatch, initialdir: str) -> PickerScreen:
    """Calls ask_project_dir_path, capturing the picker it would run."""
    captured = []
    monkeypatch.setattr(
        project_menu, "run_picker", lambda picker: captured.append(picker) or "",
    )
    ProjectMenu.ask_project_dir_path(
        "console", "Select existing project directory", initialdir, dialog_type=FileDialogType.TUI,
    )
    return captured[0]


def test_builds_directory_picker_at_initialdir(monkeypatch, tmp_path: Path) -> None:
    picker = _built_picker(monkeypatch, str(tmp_path))
    assert picker.spec == PickSpec.choose_directory()
    assert picker.dialog_title == "Select existing project directory"


def test_select_button_returns_navigated_directory(monkeypatch, tmp_path: Path) -> None:
    # Entering a subdirectory from the list then pressing Select returns that directory
    (tmp_path / "sub").mkdir()
    picker = _built_picker(monkeypatch, str(tmp_path))
    app = PickerApp(picker)

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.screen.query_one(DirectoryNavigation)
            # Directory listings load on a worker thread
            await wait_until(pilot, lambda: not nav.is_scanning and nav.option_count == 2, what="initial listing")
            await pilot.press("down", "enter")  # ".." -> "sub", then open it
            await wait_until(pilot, lambda: nav.location == tmp_path / "sub", what="entered sub")
            await pilot.click("#select")
            await wait_until(pilot, lambda: app.return_value is not None, what="exit")

    run(exercise())
    assert app.return_value == str(tmp_path / "sub")
