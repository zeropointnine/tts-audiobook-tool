"""The "New directory" button: a name entered in a small dialog, checked, created, then opened."""
import ntpath
import os
import posixpath
from pathlib import Path

import pytest
from textual.widgets import Button, Input, Static

from tts_audiobook_tool.textual.fspicker import PickerScreen, PickSpec
from tts_audiobook_tool.textual.fspicker.new_directory_dialog import NewDirectoryDialog
from tts_audiobook_tool.textual.fspicker.parts import DirectoryNavigation
from tts_audiobook_tool.textual.fspicker.pick_spec import Errors, check_directory_name
from tts_audiobook_tool.textual.picker_app import PickerApp
from textual_editor_stubs import run, wait_until


# --- check_directory_name: shape only, for either OS's grammar

def test_plain_names_pass() -> None:
    for pathmod in (posixpath, ntpath):
        for name in ("MyBook", "My Book", "~", "a.b", "a.", "C"):
            assert check_directory_name(name, pathmod) is None, (pathmod.__name__, name)


def test_leading_dot_is_rejected() -> None:
    # A leading dot hides the directory: on Linux and macOS, and in the
    # picker's own list on every OS (Windows included)
    for pathmod in (posixpath, ntpath):
        for name in (".hidden", "...hidden", ". a"):
            assert check_directory_name(name, pathmod) == Errors.NAME_HIDDEN, (pathmod.__name__, name)


def test_separators_are_rejected() -> None:
    assert check_directory_name("a/b", posixpath) == Errors.NAME_HAS_SEPARATOR
    # Windows accepts either separator
    assert check_directory_name("a/b", ntpath) == Errors.NAME_HAS_SEPARATOR
    assert check_directory_name("a\\b", ntpath) == Errors.NAME_HAS_SEPARATOR
    # On Linux and macOS a backslash is an ordinary name character
    assert check_directory_name("a\\b", posixpath) is None


def test_dots_and_whitespace_only_names_are_rejected() -> None:
    # "." and "..", and any other name made only of dots and whitespace; dots
    # or spaces alongside anything else are fine (a leading dot aside, below)
    for pathmod in (posixpath, ntpath):
        for name in (".", "..", "...", ". .", ".\t.", ". . ."):
            assert check_directory_name(name, pathmod) == Errors.NAME_INVALID, (pathmod.__name__, name)
        for name in ("a..", "a . .", "a. b"):
            assert check_directory_name(name, pathmod) is None, (pathmod.__name__, name)


def test_windows_drive_relative_name_is_rejected() -> None:
    # "C:foo" has no separator but means "foo in drive C's current directory",
    # so it would escape the directory shown; on Linux it's an ordinary name
    assert check_directory_name("C:foo", ntpath) == Errors.NAME_HAS_DRIVE
    assert check_directory_name("C:foo", posixpath) is None


# --- In the picker

def _app(tmp_path: Path, spec: PickSpec | None = None) -> PickerApp:
    return PickerApp(PickerScreen(spec or PickSpec.new_directory(probe_create=True, offer_mkdir=True), tmp_path))


async def _loaded(pilot, app: PickerApp, location: Path) -> PickerScreen:
    screen = app.screen
    assert isinstance(screen, PickerScreen)
    nav = screen.query_one(DirectoryNavigation)
    await wait_until(pilot, lambda: nav.location == location and nav.option_count > 0, what="listing")
    return screen


async def _open_dialog(pilot, app: PickerApp) -> NewDirectoryDialog:
    app.screen.query_one("#new-directory", Button).press()
    await wait_until(pilot, lambda: isinstance(app.screen, NewDirectoryDialog), what="dialog")
    dialog = app.screen
    assert isinstance(dialog, NewDirectoryDialog)
    return dialog


async def _submit(pilot, dialog: NewDirectoryDialog, name: str) -> None:
    dialog.query_one("#new-directory-name", Input).value = name
    await pilot.press("enter")


def _dialog_error(dialog: NewDirectoryDialog) -> str:
    return str(dialog.query_one("#new-directory-error", Static).content)


def test_button_only_with_offer_mkdir(tmp_path: Path) -> None:
    # Probing alone has no lasting effect; creating needs its own opt-in
    (tmp_path / "x").mkdir()
    app = _app(tmp_path, PickSpec.new_directory(probe_create=True))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            screen = await _loaded(pilot, app, tmp_path)
            assert not screen.query("#new-directory")
            await pilot.press("ctrl+n")
            await pilot.pause()
            assert app.screen is screen

    run(exercise())


def test_creates_trimmed_name_opens_it_and_select_picks_it(tmp_path: Path) -> None:
    # The directory is really created and then shown, without the picker
    # closing; the usual rule (Select on empty input picks the directory
    # shown) then picks it. Spaces around the name are trimmed.
    (tmp_path / "x").mkdir()
    app = _app(tmp_path)

    async def exercise() -> None:
        async with app.run_test() as pilot:
            screen = await _loaded(pilot, app, tmp_path)
            await _submit(pilot, await _open_dialog(pilot, app), "  fresh  ")
            await wait_until(pilot, lambda: app.screen is screen, what="dialog closed")
            await wait_until(pilot, lambda: screen.location == tmp_path / "fresh", what="opened")
            assert (tmp_path / "fresh").is_dir()
            assert app.return_value is None
            screen.query_one("#select", Button).press()
            await wait_until(pilot, lambda: app.return_value is not None, what="exit")

    run(exercise())
    assert app.return_value == str(tmp_path / "fresh")


def test_ctrl_n_opens_dialog_and_escape_closes_only_it(tmp_path: Path) -> None:
    (tmp_path / "x").mkdir()
    app = _app(tmp_path)

    async def exercise() -> None:
        async with app.run_test() as pilot:
            screen = await _loaded(pilot, app, tmp_path)
            screen.path_input.focus()  # works from the path input too
            await pilot.press("ctrl+n")
            await wait_until(pilot, lambda: isinstance(app.screen, NewDirectoryDialog), what="dialog")
            await pilot.press("escape")
            await wait_until(pilot, lambda: app.screen is screen, what="dialog closed")
            await pilot.pause()
            assert app.is_running and app.return_value is None
            assert screen.location == tmp_path

    run(exercise())


def test_blank_name_is_ignored(tmp_path: Path) -> None:
    (tmp_path / "x").mkdir()
    app = _app(tmp_path)

    async def exercise() -> None:
        async with app.run_test() as pilot:
            await _loaded(pilot, app, tmp_path)
            dialog = await _open_dialog(pilot, app)
            await _submit(pilot, dialog, "   ")
            await pilot.pause()
            assert app.screen is dialog
            assert _dialog_error(dialog) == ""

    run(exercise())


@pytest.mark.parametrize(("name", "message"), [
    (f"a{os.sep}b", Errors.NAME_HAS_SEPARATOR),
    ("..", Errors.NAME_INVALID),
    (". . .", Errors.NAME_INVALID),
    (".hidden", Errors.NAME_HIDDEN),
    ("taken", Errors.NAME_EXISTS),
    ("file.txt", Errors.NAME_EXISTS),
])
def test_rejected_name_errors_in_dialog_which_stays_open(tmp_path: Path, name: str, message: str) -> None:
    # The error shows under the input, the typed name stays to be fixed, any
    # edit clears the error, and nothing is created
    (tmp_path / "taken").mkdir()
    (tmp_path / "file.txt").write_text("x")
    (tmp_path / "a").mkdir()  # so "a/b" would otherwise succeed, inside it
    before = sorted(tmp_path.rglob("*"))
    app = _app(tmp_path)

    async def exercise() -> None:
        async with app.run_test() as pilot:
            await _loaded(pilot, app, tmp_path)
            dialog = await _open_dialog(pilot, app)
            await _submit(pilot, dialog, name)
            await wait_until(pilot, lambda: _dialog_error(dialog) == message, what="error")
            assert app.screen is dialog
            assert dialog.query_one("#new-directory-name", Input).value == name
            await pilot.press("x")
            await wait_until(pilot, lambda: _dialog_error(dialog) == "", what="error cleared")

    run(exercise())
    assert sorted(tmp_path.rglob("*")) == before


def test_filesystem_refusal_errors_in_dialog(tmp_path: Path) -> None:
    # A name the filesystem refuses gets the OS's short reason
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    locked = tmp_path / "locked"
    (locked / "x").mkdir(parents=True)
    locked.chmod(0o500)
    app = _app(locked)

    async def exercise() -> None:
        async with app.run_test() as pilot:
            await _loaded(pilot, app, locked)
            dialog = await _open_dialog(pilot, app)
            await _submit(pilot, dialog, "fresh")
            await wait_until(
                pilot, lambda: _dialog_error(dialog) == "Can't create directory: Permission denied", what="error",
            )

    try:
        run(exercise())
    finally:
        locked.chmod(0o700)
