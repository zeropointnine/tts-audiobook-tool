from pathlib import Path
from types import SimpleNamespace

from textual.widgets import Button, Static

from tts_audiobook_tool.app_types import FileDialogType
from tts_audiobook_tool.menus import project_new_menu
from tts_audiobook_tool.menus.project_new_menu import ProjectNewMenu
from tts_audiobook_tool.textual.fspicker import PickerScreen, PickSpec
from tts_audiobook_tool.textual.fspicker.parts import DirectoryNavigation
from tts_audiobook_tool.textual.picker_app import PickerApp
from textual_editor_stubs import run, wait_until


def _built_picker(monkeypatch, initialdir: str) -> PickerScreen:
    """Calls ask_new_project_dir_path, capturing the picker it would run."""
    captured = []
    monkeypatch.setattr(
        project_new_menu, "run_picker", lambda picker: captured.append(picker) or "",
    )
    ProjectNewMenu.ask_new_project_dir_path(
        "console", "Select empty directory", initialdir, dialog_type=FileDialogType.TUI,
    )
    return captured[0]


def test_builds_new_directory_picker(monkeypatch, tmp_path: Path) -> None:
    # New or existing directories are allowed, with the emptiness check attached
    # and new names tried on the filesystem while the picker is open, plus a
    # "New directory" button
    picker = _built_picker(monkeypatch, str(tmp_path))
    assert picker.spec == PickSpec.new_directory(
        validate=ProjectNewMenu.validate_new_project_dir, probe_create=True, offer_mkdir=True,
    )
    assert picker.dialog_title == "Select empty directory"


def test_initialdir_is_parent_of_current_project(tmp_path: Path) -> None:
    # New projects usually sit beside the current one, so the prompt starts in
    # its parent; with no project it starts in the home directory, and with no
    # parent on disk it falls back to the project's own path
    def state_with(dir_path: str):
        return SimpleNamespace(project=SimpleNamespace(dir_path=dir_path))

    project_dir = tmp_path / "books" / "current"
    project_dir.mkdir(parents=True)
    initialdir = ProjectNewMenu.get_new_project_initialdir
    assert initialdir(state_with(str(project_dir))) == str(tmp_path / "books")  # type: ignore[arg-type]
    assert initialdir(state_with("")) == str(Path.home())  # type: ignore[arg-type]
    gone = tmp_path / "gone" / "current"
    assert initialdir(state_with(str(gone))) == str(gone)  # type: ignore[arg-type]


def test_validator_accepts_missing_or_empty_and_rejects_occupied(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "f.txt").write_text("x")
    validate = ProjectNewMenu.validate_new_project_dir
    assert validate(tmp_path / "not_yet") is None
    assert validate(tmp_path / "empty") is None
    assert validate(tmp_path / "full") == "Directory is not empty"


def test_non_empty_directory_errors_in_dialog_then_new_name_is_returned(monkeypatch, tmp_path: Path) -> None:
    # Selecting the (non-empty) directory shown keeps the picker open with an
    # inline error; typing a new name then returns it, uncreated
    (tmp_path / "existing.txt").write_text("x")
    app = PickerApp(_built_picker(monkeypatch, str(tmp_path)))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            screen = app.screen
            assert isinstance(screen, PickerScreen)
            nav = screen.query_one(DirectoryNavigation)
            await wait_until(pilot, lambda: nav.location == tmp_path and nav.option_count > 0, what="listing")
            screen.query_one("#select", Button).press()
            error = screen.query_one("#error", Static)
            await wait_until(pilot, lambda: str(error.content) == "Directory is not empty", what="error")
            screen.path_input.value = "fresh"
            screen.query_one("#select", Button).press()
            await wait_until(pilot, lambda: app.return_value is not None, what="exit")

    run(exercise())
    assert app.return_value == str(tmp_path / "fresh")
    assert not (tmp_path / "fresh").exists()
