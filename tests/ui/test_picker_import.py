from pathlib import Path

import pytest

from tts_audiobook_tool.app_types import FileDialogType
from tts_audiobook_tool.menus import text_menu
from tts_audiobook_tool.menus.text_menu import ImportFileType, TextMenu
from tts_audiobook_tool.textual.fspicker import PickerScreen, PickSpec
from tts_audiobook_tool.textual.fspicker.parts import DirectoryNavigation
from tts_audiobook_tool.textual.picker_app import PickerApp
from textual_editor_stubs import run, wait_until


def _built_picker(monkeypatch, file_type: ImportFileType, initialdir: str) -> PickerScreen:
    """Calls ask_import_file_path, capturing the picker it would run."""
    captured = []
    monkeypatch.setattr(
        text_menu, "run_picker", lambda picker: captured.append(picker) or "",
    )
    TextMenu.ask_import_file_path(file_type, "console", "Select file", initialdir, dialog_type=FileDialogType.TUI)
    return captured[0]


@pytest.mark.parametrize("file_type", list(ImportFileType))
def test_builds_file_picker_with_type_filters(monkeypatch, tmp_path: Path, file_type: ImportFileType) -> None:
    picker = _built_picker(monkeypatch, file_type, str(tmp_path))
    assert picker.spec == PickSpec.choose_file(filters=text_menu.IMPORT_FILTERS[file_type])
    assert picker.dialog_title == "Select file"


@pytest.mark.parametrize("file_type,wanted", [
    (ImportFileType.EPUB, "book.EPUB"),
    (ImportFileType.TEXT, "book.TXT"),
])
def test_lists_type_by_default_and_returns_chosen_file(
        monkeypatch, tmp_path: Path, file_type: ImportFileType, wanted: str,
) -> None:
    # The type's default filter (eg "EPUB files") hides other files, matching suffixes
    # case-insensitively; choosing one exits with its path
    for name in ("book.EPUB", "book.TXT", "notes.md"):
        (tmp_path / name).write_text("x")
    app = PickerApp(_built_picker(monkeypatch, file_type, str(tmp_path)))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.screen.query_one(DirectoryNavigation)
            await wait_until(pilot, lambda: not nav.is_scanning and nav.option_count == 2, what="initial listing")
            names = [nav.get_option_at_index(i).location.name for i in range(nav.option_count)]  # type: ignore[attr-defined]
            assert names == ["..", wanted]
            await pilot.press("down", "enter")  # list Enter fills the input...
            await pilot.press("enter")  # ...and Enter again opens
            await wait_until(pilot, lambda: app.return_value is not None, what="exit")

    run(exercise())
    assert app.return_value == str((tmp_path / wanted).resolve())
