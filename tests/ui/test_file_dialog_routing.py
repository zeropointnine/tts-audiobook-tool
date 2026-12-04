import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest

from tts_audiobook_tool import ask, ask_phrase_groups
from tts_audiobook_tool.app_types import FileDialogType, SegmentationStrategy
from tts_audiobook_tool.menus import project_menu, text_menu
from tts_audiobook_tool.menus.epub_menu_util import EpubMenuUtil
from tts_audiobook_tool.menus.project_menu import ProjectMenu
from tts_audiobook_tool.prefs import Prefs
from tts_audiobook_tool.project_support.project_load_util import ProjectLoadUtil
from tts_audiobook_tool.state import State


@pytest.mark.parametrize("suffix", [".epub", ".txt", ""])
@pytest.mark.parametrize("dialog_type", [FileDialogType.GUI, FileDialogType.CONSOLE])
def test_file_dialog_preference_routes_each_picker(
    monkeypatch, tmp_path: Path, prefs_path: Path, suffix: str, dialog_type: FileDialogType,
) -> None:
    # All three callers respect the preference without opening either unselected UI.
    selected = tmp_path / f"selected path{suffix}"
    if suffix:
        selected.write_text("Sample text.", encoding="utf-8")
    else:
        selected.mkdir()
    prefs = Prefs(file_dialog_type=dialog_type, last_text_dir=str(tmp_path))
    monkeypatch.chdir(tmp_path)
    typed_input = Mock(return_value=f'"{selected.name}"')
    monkeypatch.setattr(ask, "ask_input", typed_input)
    open_file = Mock(return_value=str(selected))
    open_dir = Mock(return_value=str(selected))
    monkeypatch.setitem(sys.modules, "tkinter", SimpleNamespace(
        filedialog=SimpleNamespace(askopenfilename=open_file, askdirectory=open_dir),
    ))
    for picker in (text_menu, project_menu):
        monkeypatch.setattr(picker, "run_picker", lambda *_: pytest.fail("Unexpected terminal browser"))

    if suffix == ".epub":
        assert EpubMenuUtil.ask_epub_path(prefs) == str(selected)
        assert prefs.last_text_dir == str(tmp_path)
    elif suffix == ".txt":
        monkeypatch.setattr(ask_phrase_groups.PhraseGrouper, "text_to_groups", lambda *a, **kw: [object()])
        _, raw_text, title = ask_phrase_groups.get_from_text_file(10, SegmentationStrategy.SENTENCE, "en", prefs)
        assert (raw_text, title) == ("Sample text.", selected.stem)
    else:
        set_project = Mock()
        state = cast(State, SimpleNamespace(
            project=SimpleNamespace(dir_path=str(tmp_path)), prefs=prefs, set_existing_project=set_project,
        ))
        validate = Mock(return_value="")
        monkeypatch.setattr(ProjectLoadUtil, "is_valid_project_dir", validate)
        assert ProjectMenu.ask_and_set_existing_project(state)
        validate.assert_called_once_with(str(selected))
        set_project.assert_called_once_with(str(selected))

    if dialog_type is FileDialogType.CONSOLE:
        typed_input.assert_called_once()
        open_file.assert_not_called()
        open_dir.assert_not_called()
    elif suffix:
        typed_input.assert_not_called()
        open_dir.assert_not_called()
        open_file.assert_called_once()
        assert open_file.call_args.kwargs["filetypes"][0][1] == f"*{suffix}"
        assert open_file.call_args.kwargs["initialdir"] == str(tmp_path)
    else:
        typed_input.assert_not_called()
        open_file.assert_not_called()
        open_dir.assert_called_once_with(title="Select existing project directory", initialdir=str(tmp_path), mustexist=True)


def test_system_dialogs_start_at_home_without_initialdir(monkeypatch, tmp_path: Path) -> None:
    # With nothing remembered, the system dialogs start in the home directory,
    # not in the cwd (the app's install directory when started by launch.py)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    open_file = Mock(return_value="")
    open_dir = Mock(return_value="")
    monkeypatch.setitem(sys.modules, "tkinter", SimpleNamespace(
        filedialog=SimpleNamespace(askopenfilename=open_file, askdirectory=open_dir),
    ))

    ask.ask_file_path("console", "Select file")
    ask.ask_dir_path("console", "Select directory")
    assert open_file.call_args.kwargs["initialdir"] == str(home)
    assert open_dir.call_args.kwargs["initialdir"] == str(home)
