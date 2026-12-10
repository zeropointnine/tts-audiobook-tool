"""Behaviour of the vendored fspicker screen and path completion."""
import asyncio
import errno
import os
import sys
import threading
from collections.abc import Iterable
from pathlib import Path

import pytest
from textual.app import App
from textual.widget import Widget
from textual.widgets import Button, Input, Label, Select, Static
from textual.widgets.option_list import Option

from tts_audiobook_tool.textual.fspicker import Filters, PickerScreen, PickSpec
from tts_audiobook_tool.textual.fspicker.parts import DirectoryNavigation, DriveNavigation, directory_navigation
from tts_audiobook_tool.textual.fspicker.picker_screen import FileFilter, NameFilter
from tts_audiobook_tool.textual.fspicker.safe_tests import is_dir, is_file, is_symlink
from tts_audiobook_tool.textual.fspicker.suggest_path import SuggestPath
from textual_editor_stubs import run, wait_until

_UNSET = object()


class _Host(App[None]):
    """Pushes one picker and records its dismiss result."""

    def __init__(self, dialog: PickerScreen) -> None:
        super().__init__()
        self.dialog = dialog
        self.result: object = _UNSET

    def on_mount(self) -> None:
        self.push_screen(self.dialog, callback=self._done)

    def _done(self, result) -> None:
        self.result = result


async def _loaded(pilot, nav: DirectoryNavigation, location: Path) -> None:
    # Listings load on a worker thread; wait until the wanted directory is shown
    await wait_until(
        pilot,
        lambda: nav.location.resolve() == location.resolve() and not nav.is_scanning,
        what=f"listing of {location}",
    )


async def _submit(pilot, dialog: PickerScreen, text: str) -> None:
    field = dialog.path_input
    field.focus()
    field.value = text
    await pilot.press("enter")


def _error(dialog: PickerScreen) -> str:
    return str(dialog.query_one("#error", Static).content)


async def _press_select(pilot, dialog: PickerScreen) -> None:
    # Button.press() rather than pilot.click(): two quick clicks chain into a double click
    dialog.query_one("#select", Button).press()
    await pilot.pause()


def _names(nav: DirectoryNavigation) -> list[str]:
    return [nav.get_option_at_index(i).location.name for i in range(nav.option_count)]  # type: ignore[attr-defined]


# --- Choose directory

def test_typed_path_enter_navigates_then_enter_again_picks(tmp_path: Path) -> None:
    # Paste a path, Enter shows it, Enter again (empty input) chooses it
    target = tmp_path / "a" / "b"
    target.mkdir(parents=True)
    app = _Host(PickerScreen(PickSpec.choose_directory(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            await _loaded(pilot, nav, tmp_path)
            await _submit(pilot, app.dialog, str(target))
            await _loaded(pilot, nav, target)
            field = app.dialog.path_input
            assert app.result is _UNSET
            assert field.value == "" and field.has_focus
            await pilot.press("enter")
            await wait_until(pilot, lambda: app.result is not _UNSET, what="dismiss")

    run(exercise())
    assert app.result == target.resolve()


def test_select_button_chooses_typed_directory_without_navigating(tmp_path: Path) -> None:
    (tmp_path / "proj").mkdir()
    app = _Host(PickerScreen(PickSpec.choose_directory(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            await _loaded(pilot, app.dialog.navigation, tmp_path)
            app.dialog.path_input.value = "proj"
            await pilot.click("#select")
            await wait_until(pilot, lambda: app.result is not _UNSET, what="dismiss")

    run(exercise())
    assert app.result == (tmp_path / "proj").resolve()


def test_space_on_focused_select_button_chooses_typed_directory(tmp_path: Path) -> None:
    # Space activates the focused select button (SpaceButton), like Enter and
    # like Textual's other choice widgets; the path input keeps typing spaces
    (tmp_path / "proj").mkdir()
    app = _Host(PickerScreen(PickSpec.choose_directory(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            await _loaded(pilot, app.dialog.navigation, tmp_path)
            app.dialog.path_input.value = "proj"
            app.dialog.query_one("#select", Button).focus()
            await pilot.press("space")
            await wait_until(pilot, lambda: app.result is not _UNSET, what="dismiss")

    run(exercise())
    assert app.result == (tmp_path / "proj").resolve()


def test_typed_file_or_missing_path_shows_error(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("x")
    app = _Host(PickerScreen(PickSpec.choose_directory(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            await _loaded(pilot, app.dialog.navigation, tmp_path)
            await _submit(pilot, app.dialog, "notes.txt")
            await wait_until(pilot, lambda: _error(app.dialog) == "Not a directory")
            await _submit(pilot, app.dialog, "nope")
            await wait_until(pilot, lambda: _error(app.dialog) == "The directory must exist")
            assert app.result is _UNSET

    run(exercise())


def test_directory_mode_lists_files_dimmed_and_unselectable(tmp_path: Path) -> None:
    # Files are listed for context, but disabled: the cursor skips them and
    # they can't be chosen (only directories can be, in a directory picker)
    (tmp_path / "sub").mkdir()
    (tmp_path / "notes.txt").write_text("x")
    app = _Host(PickerScreen(PickSpec.choose_directory(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            await _loaded(pilot, nav, tmp_path)
            assert _names(nav) == ["..", "sub", "notes.txt"]
            assert [nav.get_option_at_index(i).disabled for i in range(3)] == [False, False, True]
            assert nav.highlighted == 0
            await pilot.click(nav, offset=(5, 2))  # the "notes.txt" row
            await pilot.pause()
            assert nav.highlighted == 0 and app.result is _UNSET
            await pilot.click(nav, offset=(5, 1))  # the "sub" row, as a control
            await pilot.pause()
            assert nav.highlighted == 1
            await pilot.press("home", "end")
            assert nav.highlighted == 1  # "sub", the last selectable entry

    run(exercise())


def test_list_sorts_case_insensitively_within_directories_first(tmp_path: Path) -> None:
    # Names interleave regardless of case (a raw sort would list every
    # upper-case name first); equal-folded names fall back to raw-name order
    for name in ("beta", "Alpha", "gamma"):
        (tmp_path / name).mkdir()
    expected = ["..", "Alpha", "beta", "gamma"]
    if sys.platform != "win32":
        # A case-insensitive filesystem can't hold both spellings
        (tmp_path / "Book").mkdir()
        (tmp_path / "book").mkdir()
        expected = ["..", "Alpha", "beta", "Book", "book", "gamma"]
    app = _Host(PickerScreen(PickSpec.choose_directory(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            await _loaded(pilot, nav, tmp_path)
            assert _names(nav) == expected

    run(exercise())


# --- Choose file shares the same typed-path handling

def test_file_open_typed_directory_navigates_and_typed_file_returns(tmp_path: Path) -> None:
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "clip.wav").write_text("x")
    app = _Host(PickerScreen(PickSpec.choose_file(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            await _loaded(pilot, nav, tmp_path)
            await _submit(pilot, app.dialog, "sub")
            await _loaded(pilot, nav, sub)
            await _submit(pilot, app.dialog, "clip.wav")
            await wait_until(pilot, lambda: app.result is not _UNSET, what="dismiss")

    run(exercise())
    assert app.result == (sub / "clip.wav").resolve()


def test_file_open_enter_on_blank_input_does_nothing(tmp_path: Path) -> None:
    # No error for Enter with nothing typed; the select button still explains what's missing
    (tmp_path / "clip.wav").write_text("x")
    app = _Host(PickerScreen(PickSpec.choose_file(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            await _loaded(pilot, app.dialog.navigation, tmp_path)
            for blank in ("", "   "):
                await _submit(pilot, app.dialog, blank)
                await pilot.pause()
                assert _error(app.dialog) == "" and app.result is _UNSET
            await _press_select(pilot, app.dialog)
            await wait_until(pilot, lambda: _error(app.dialog) == "A file must be chosen")

    run(exercise())


async def _highlight(pilot, nav: DirectoryNavigation, name: str) -> int:
    nav.focus()
    index = _names(nav).index(name)
    nav.highlighted = index
    await pilot.pause()
    return index


def test_enter_on_listed_file_picks_it(tmp_path: Path) -> None:
    (tmp_path / "clip.wav").write_text("x")
    app = _Host(PickerScreen(PickSpec.choose_file(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            await _loaded(pilot, nav, tmp_path)
            await _highlight(pilot, nav, "clip.wav")
            await pilot.press("enter")
            await wait_until(pilot, lambda: app.result is not _UNSET, what="dismiss")

    run(exercise())
    assert app.result == (tmp_path / "clip.wav").resolve()


def _row_offset(nav: DirectoryNavigation, name: str) -> tuple[int, int]:
    """A click offset (relative to `nav`) landing on the named row."""
    return (2, nav.content_region.y - nav.region.y + _names(nav).index(name))


def test_click_on_listed_file_fills_input_and_double_click_picks(tmp_path: Path) -> None:
    # A single click puts the name in the input (focus stays on the list); a double click picks the file
    (tmp_path / "a.wav").write_text("x")
    (tmp_path / "clip.wav").write_text("x")
    app = _Host(PickerScreen(PickSpec.choose_file(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            await _loaded(pilot, nav, tmp_path)
            offset = _row_offset(nav, "clip.wav")
            await pilot.click(nav, offset=offset)
            await wait_until(pilot, lambda: app.dialog.path_input.value == "clip.wav", what="fill")
            await pilot.pause(0.6)  # past the double-click window, so the next click isn't chained
            assert nav.has_focus and app.result is _UNSET
            await pilot.double_click(nav, offset=offset)
            await wait_until(pilot, lambda: app.result is not _UNSET, what="dismiss")

    run(exercise())
    assert app.result == (tmp_path / "clip.wav").resolve()


def test_click_on_listed_file_then_open_picks_it(tmp_path: Path) -> None:
    # The ordinary mouse flow: click a file, then the Open button
    (tmp_path / "a.wav").write_text("x")
    (tmp_path / "clip.wav").write_text("x")
    app = _Host(PickerScreen(PickSpec.choose_file(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            await _loaded(pilot, nav, tmp_path)
            await pilot.click(nav, offset=_row_offset(nav, "clip.wav"))
            await wait_until(pilot, lambda: app.dialog.path_input.value == "clip.wav", what="fill")
            await _press_select(pilot, app.dialog)
            await wait_until(pilot, lambda: app.result is not _UNSET, what="dismiss")

    run(exercise())
    assert app.result == (tmp_path / "clip.wav").resolve()


def test_click_on_directory_or_parent_in_file_picker_leaves_input_alone(tmp_path: Path) -> None:
    # Only pickable entries fill the input: not directories in a file picker, nor ".."
    (tmp_path / "sub").mkdir()
    app = _Host(PickerScreen(PickSpec.choose_file(), tmp_path, default_name="keep.txt"))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            await _loaded(pilot, nav, tmp_path)
            for name in ("..", "sub"):
                await pilot.click(nav, offset=_row_offset(nav, name))
                await pilot.pause(0.6)
                assert app.dialog.path_input.value == "keep.txt"
                assert nav.location == tmp_path

    run(exercise())


def test_click_on_listed_directory_then_select_picks_it(tmp_path: Path) -> None:
    # Directory picker: a single click names the directory, so Select picks it, not the one shown
    (tmp_path / "proj").mkdir()
    app = _Host(PickerScreen(PickSpec.choose_directory(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            await _loaded(pilot, nav, tmp_path)
            await pilot.click(nav, offset=_row_offset(nav, "proj"))
            await wait_until(pilot, lambda: app.dialog.path_input.value == "proj", what="fill")
            assert nav.location == tmp_path
            await _press_select(pilot, app.dialog)
            await wait_until(pilot, lambda: app.result is not _UNSET, what="dismiss")

    run(exercise())
    assert app.result == (tmp_path / "proj").resolve()


def test_double_click_into_directory_clears_clicked_name(tmp_path: Path) -> None:
    # Directory picker: the first click of a double click fills the name; opening the
    # directory then clears it, since it named an entry of the old directory
    (tmp_path / "a").mkdir()
    app = _Host(PickerScreen(PickSpec.choose_directory(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            await _loaded(pilot, nav, tmp_path)
            await pilot.double_click(nav, offset=_row_offset(nav, "a"))
            await _loaded(pilot, nav, tmp_path / "a")
            await pilot.pause()
            assert app.dialog.path_input.value == ""

    run(exercise())


def test_navigating_keeps_a_clicked_name_once_edited(tmp_path: Path) -> None:
    # Save mode: a clicked name the user then edits is theirs, and survives browsing elsewhere
    (tmp_path / "book.m4b").write_text("x")
    (tmp_path / "sub").mkdir()
    app = _Host(PickerScreen(PickSpec.new_file(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            field = app.dialog.path_input
            await _loaded(pilot, nav, tmp_path)
            await pilot.click(nav, offset=_row_offset(nav, "book.m4b"))
            await wait_until(pilot, lambda: field.value == "book.m4b", what="fill")
            field.value = "book2.m4b"
            await pilot.pause(0.6)
            await pilot.double_click(nav, offset=_row_offset(nav, "sub"))
            await _loaded(pilot, nav, tmp_path / "sub")
            await pilot.pause()
            assert field.value == "book2.m4b"

    run(exercise())


def test_click_on_existing_directory_in_create_mode_leaves_input_alone(tmp_path: Path) -> None:
    # A new-directory picker can't pick an existing directory, so clicking one is just browsing
    (tmp_path / "old").mkdir()
    app = _Host(PickerScreen(PickSpec.new_directory(allow_existing=False), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            await _loaded(pilot, nav, tmp_path)
            await pilot.click(nav, offset=_row_offset(nav, "old"))
            await pilot.pause()
            assert app.dialog.path_input.value == ""

    run(exercise())


@pytest.mark.parametrize("name", ["~notes.txt", "'notes.txt'"])
def test_click_on_specially_read_name_fills_a_path_anchored_here(tmp_path: Path, name: str) -> None:
    # Typed, a name starting with "~" would be read as a home directory, and
    # one wrapped in quotes would lose them, so either is filled as "./name"
    (tmp_path / name).write_text("x")
    (tmp_path / "notes.txt").write_text("x")
    app = _Host(PickerScreen(PickSpec.choose_file(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            await _loaded(pilot, nav, tmp_path)
            await pilot.click(nav, offset=_row_offset(nav, name))
            await wait_until(pilot, lambda: app.dialog.path_input.value == f".{os.sep}{name}", what="fill")
            await _press_select(pilot, app.dialog)
            await wait_until(pilot, lambda: app.result is not _UNSET, what="dismiss")

    run(exercise())
    assert app.result == (tmp_path / name).resolve()


def test_enter_on_listed_existing_file_asks_before_replacing(tmp_path: Path) -> None:
    # Save mode: Enter on an existing file in the list prompts; Enter again replaces it
    (tmp_path / "book.m4b").write_text("x")
    app = _Host(PickerScreen(PickSpec.new_file(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            await _loaded(pilot, nav, tmp_path)
            await _highlight(pilot, nav, "book.m4b")
            await pilot.press("enter")
            await wait_until(pilot, lambda: "Save again" in _error(app.dialog))
            assert app.result is _UNSET and nav.has_focus
            await pilot.press("enter")
            await wait_until(pilot, lambda: app.result is not _UNSET, what="dismiss")

    run(exercise())
    assert app.result == (tmp_path / "book.m4b").resolve()


def test_opening_a_linked_directory_from_the_list_keeps_the_link(tmp_path: Path) -> None:
    # Opening `elsewhere` (a symlink to deep/real) shows it as tmp_path/elsewhere;
    # its `..` leads back to tmp_path, not deep; and a file picked inside keeps the link
    (tmp_path / "deep" / "real").mkdir(parents=True)
    (tmp_path / "deep" / "real" / "clip.wav").write_text("x")
    try:
        os.symlink(tmp_path / "deep" / "real", tmp_path / "elsewhere", target_is_directory=True)
    except (OSError, NotImplementedError) as error:  # eg, Windows without the symlink privilege
        pytest.skip(f"can't create symlinks: {error}")
    linked = tmp_path / "elsewhere"
    app = _Host(PickerScreen(PickSpec.choose_file(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation

            def shown(location: Path):
                return lambda: nav.location == location and not nav.is_scanning

            await _loaded(pilot, nav, tmp_path)
            await _highlight(pilot, nav, "elsewhere")
            await pilot.press("enter")
            await wait_until(pilot, shown(linked), what="linked directory")
            await _highlight(pilot, nav, "..")
            await pilot.press("enter")
            await wait_until(pilot, shown(tmp_path), what="back up")
            await _highlight(pilot, nav, "elsewhere")
            await pilot.press("enter")
            await wait_until(pilot, shown(linked), what="linked directory again")
            await _highlight(pilot, nav, "clip.wav")
            await pilot.press("enter")
            await wait_until(pilot, lambda: app.result is not _UNSET, what="dismiss")

    run(exercise())
    assert app.result == linked / "clip.wav"


# --- New file / new directory

def test_new_file_existing_needs_second_confirmation(tmp_path: Path) -> None:
    # The first Enter on an existing file asks; Enter again replaces. Editing the input re-arms the question.
    (tmp_path / "book.m4b").write_text("x")
    app = _Host(PickerScreen(PickSpec.new_file(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            await _loaded(pilot, app.dialog.navigation, tmp_path)
            await _submit(pilot, app.dialog, "book.m4b")
            await wait_until(pilot, lambda: "Save again" in _error(app.dialog))
            app.dialog.path_input.value = "book.m4"
            app.dialog.path_input.value = "book.m4b"
            await pilot.press("enter")
            await wait_until(pilot, lambda: "Save again" in _error(app.dialog))
            assert app.result is _UNSET
            await pilot.press("enter")
            await wait_until(pilot, lambda: app.result is not _UNSET, what="dismiss")

    run(exercise())
    assert app.result == (tmp_path / "book.m4b").resolve()


def test_new_directory_returns_typed_name_without_creating_it(tmp_path: Path) -> None:
    app = _Host(PickerScreen(PickSpec.new_directory(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            await _loaded(pilot, app.dialog.navigation, tmp_path)
            assert str(app.dialog.query_one("#select", Button).label) == "Select"
            await _submit(pilot, app.dialog, "fresh")
            await wait_until(pilot, lambda: app.result is not _UNSET, what="dismiss")

    run(exercise())
    assert app.result == (tmp_path / "fresh").resolve()
    assert not (tmp_path / "fresh").exists()


def test_start_location_falls_back_to_nearest_existing_ancestor(tmp_path: Path) -> None:
    app = _Host(PickerScreen(PickSpec.new_directory(), tmp_path / "gone" / "deeper"))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            await _loaded(pilot, app.dialog.navigation, tmp_path)

    (tmp_path / "x").mkdir()  # something to list
    run(exercise())


def test_start_location_equal_to_reactive_default_is_still_listed(tmp_path: Path, monkeypatch) -> None:
    # The location reactive defaults to cwd; starting there (eg, no remembered
    # directory) is no change, so mounting must scan without relying on the watcher
    monkeypatch.setattr(DirectoryNavigation._location, "_default", tmp_path)
    (tmp_path / "x").mkdir()
    app = _Host(PickerScreen(PickSpec.new_directory(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            await _loaded(pilot, nav, tmp_path)
            assert _names(nav) == ["..", "x"]

    run(exercise())


def test_validate_failure_shows_inline_and_keeps_picker_open(tmp_path: Path) -> None:
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "f").write_text("x")
    (tmp_path / "empty").mkdir()
    spec = PickSpec.new_directory(validate=lambda p: "Must be empty" if any(p.iterdir()) else None)
    app = _Host(PickerScreen(spec, tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            await _loaded(pilot, app.dialog.navigation, tmp_path)
            app.dialog.path_input.value = "full"
            await _press_select(pilot, app.dialog)
            await wait_until(pilot, lambda: _error(app.dialog) == "Must be empty")
            assert app.result is _UNSET
            app.dialog.path_input.value = "empty"
            await _press_select(pilot, app.dialog)
            await wait_until(pilot, lambda: app.result is not _UNSET, what="dismiss")

    run(exercise())
    assert app.result == (tmp_path / "empty").resolve()


def test_error_shows_above_input_without_shifting_layout(tmp_path: Path) -> None:
    # The error line always occupies its row, so showing one doesn't shrink the list
    (tmp_path / "a.txt").write_text("x")
    app = _Host(PickerScreen(PickSpec.choose_file(), tmp_path))

    async def exercise() -> None:
        async with app.run_test(size=(60, 20)) as pilot:
            dialog = app.dialog
            await _loaded(pilot, dialog.navigation, tmp_path)
            nav_before = dialog.navigation.region
            dialog.set_error("A very long error message that can't possibly fit in sixty columns of width")
            await pilot.pause()
            error = dialog.query_one("#error", Static).region
            assert dialog.navigation.region == nav_before
            assert error.height == 1 and error.bottom == dialog.path_input.region.y

    run(exercise())


def test_header_shows_title_and_can_be_replaced(tmp_path: Path) -> None:
    app = _Host(PickerScreen(PickSpec.choose_directory(), tmp_path, title="Select project"))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            text = app.dialog.query_one("#header-text", Static)
            assert str(text.content) == "Select project"
            app.dialog.set_header_text("Something else")
            await pilot.pause()
            assert str(text.content) == "Something else"

    run(exercise())


def test_select_label_and_placeholder_follow_mode(tmp_path: Path) -> None:
    async def labels(spec: PickSpec) -> tuple[str, str]:
        app = _Host(PickerScreen(spec, tmp_path))
        async with app.run_test():
            return str(app.dialog.query_one("#select", Button).label), app.dialog.path_input.placeholder

    assert run(labels(PickSpec.choose_file()))[0] == "Open"
    assert run(labels(PickSpec.new_file()))[0] == "Save"
    assert run(labels(PickSpec.choose_directory()))[0] == "Select"
    create, placeholder = run(labels(PickSpec.new_directory(allow_existing=False)))
    assert (create, placeholder) == ("Create", "New directory name or path")


# --- Extending the screen

class _PreviewPicker(PickerScreen):
    """A per-picker UI: a side pane following the highlight, plus its own Input, Select and Button."""

    def compose_side(self) -> Iterable[Widget]:
        yield Label("", id="preview")
        yield Input("", id="volume")

    def compose_input_extras(self) -> Iterable[Widget]:
        yield from super().compose_input_extras()
        yield Select([("a", 1), ("b", 2)], value=1, allow_blank=False, id="voice")

    def compose_buttons(self) -> Iterable[Widget]:
        yield Button("Play", id="play")
        yield from super().compose_buttons()

    def watch_highlighted_path(self, path: Path | None) -> None:
        if path is not None and self.is_mounted:
            self.query_one("#preview", Label).update(path.name)


class _HeaderExtrasPicker(PickerScreen):
    def compose_header_extras(self) -> Iterable[Widget]:
        yield Label("extra", id="extra")


def test_header_extras_sit_flush_right(tmp_path: Path) -> None:
    # The header-extras section sits at the header's right edge, the title at its left
    app = _Host(_HeaderExtrasPicker(PickSpec.choose_file(), tmp_path, title="Title"))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            await pilot.pause()
            header = app.dialog.query_one("#header").content_region
            assert app.dialog.query_one("#extra").region.right == header.right
            assert app.dialog.query_one("#header-text").region.x == header.x

    run(exercise())


def test_escape_hint_replaces_cancel_button(tmp_path: Path) -> None:
    # As in the app's other full-screen UIs, there's no cancel button: a dim
    # hint flush right on the title row names the key, and Escape cancels
    app = _Host(PickerScreen(PickSpec.choose_file(), tmp_path, title="Title"))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            await pilot.pause()
            dialog = app.dialog
            assert not dialog.query("#cancel")
            assert [button.id for button in dialog.query(Button)] == ["select"]
            hint = dialog.query_one("#escape-hint", Static)
            assert str(hint.content) == "[ESC] cancel"
            assert hint.region.right == dialog.query_one("#header").content_region.right
            assert hint.region.y == dialog.query_one("#header-text").region.y
            await pilot.press("escape")
            await wait_until(pilot, lambda: app.result is None, what="cancel")

    run(exercise())


@pytest.mark.parametrize("label,width", [
    ("Text files", FileFilter.MAX_WIDTH),
    ("Very long file type filter label", len("Very long file type filter label") + FileFilter.CHROME_WIDTH),
])
def test_file_filter_width_is_capped_unless_label_needs_more(tmp_path: Path, label: str, width: int) -> None:
    # On a wide screen the filter stops at MAX_WIDTH cells, but grows past it
    # so that a long label still shows in full
    filters = Filters((label, lambda _p: True))
    app = _Host(PickerScreen(PickSpec.choose_file(filters=filters), tmp_path))

    async def exercise() -> None:
        async with app.run_test(size=(200, 40)) as pilot:
            await pilot.pause()
            file_filter = app.dialog.query_one("#file-filter", FileFilter)
            assert file_filter.region.width == width
            assert file_filter.query_one("#label", Static).region.width >= len(label)

    run(exercise())


def test_subclass_adds_widgets_without_disturbing_the_base(tmp_path: Path) -> None:
    # The base queries and listens by id only, so a subclass's own Input/Select/Button
    # neither break lookups nor trigger picker behavior (filtering, confirming)
    (tmp_path / "a.wav").write_text("x")
    (tmp_path / "b.txt").write_text("x")
    filters = Filters(("WAV", lambda p: p.suffix == ".wav"), ("All", lambda _p: True))
    app = _Host(_PreviewPicker(PickSpec.choose_file(filters=filters), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            await _loaded(pilot, nav, tmp_path)
            await wait_until(pilot, lambda: _names(nav) == ["..", "a.wav"], what="filtered listing")
            # The subclass's Select doesn't change the file filter
            app.dialog.query_one("#voice", Select).value = 2
            await pilot.pause()
            assert _names(nav) == ["..", "a.wav"]
            # The subclass's Input doesn't confirm
            volume = app.dialog.query_one("#volume", Input)
            volume.focus()
            await pilot.press("5", "enter")
            assert app.result is _UNSET
            # The preview follows the highlight
            nav.focus()
            await pilot.press("down")
            await wait_until(
                pilot, lambda: str(app.dialog.query_one("#preview", Label).content) == "a.wav", what="preview"
            )
            await pilot.click("#play")
            assert app.result is _UNSET
            await _submit(pilot, app.dialog, "a.wav")
            await wait_until(pilot, lambda: app.result is not _UNSET, what="dismiss")

    run(exercise())
    assert app.result == (tmp_path / "a.wav").resolve()


# --- Name filter

def _listed(nav: DirectoryNavigation) -> list[str]:
    """Entry names, or the prompt of a placeholder (eg, "No matches")."""
    options = [nav.get_option_at_index(i) for i in range(nav.option_count)]
    return [
        option.location.name if isinstance(option, directory_navigation.DirectoryEntry) else str(option.prompt).strip()
        for option in options
    ]


def _name_filter(dialog: PickerScreen) -> NameFilter:
    return dialog.query_one("#name-filter", NameFilter)


def test_name_filter_sits_flush_right_on_the_path_line(tmp_path: Path) -> None:
    # One line holds the directory shown (left) and the name filter (right), before the list in tab order
    app = _Host(PickerScreen(PickSpec.choose_file(), tmp_path))

    async def exercise() -> None:
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            dialog = app.dialog
            group = dialog.query_one("#name-filter-group")
            path = dialog.query_one("#current-directory")
            assert group.region.y == path.region.y
            assert group.region.right == dialog.query_one("#location-bar").content_region.right
            assert _name_filter(dialog).region.width == 12
            chain = dialog.focus_chain
            assert chain.index(_name_filter(dialog)) < chain.index(dialog.navigation)

    run(exercise())


def test_name_filter_narrows_files_and_directories_case_insensitively(tmp_path: Path) -> None:
    # A plain substring, matched case-insensitively against directories and files alike;
    # ".." stays, and the highlight moves to the first match
    (tmp_path / "Alpha.txt").write_text("x")
    (tmp_path / "beta.txt").write_text("x")
    (tmp_path / "alphabet_dir").mkdir()
    (tmp_path / "other_dir").mkdir()
    app = _Host(PickerScreen(PickSpec.choose_file(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            await _loaded(pilot, nav, tmp_path)
            _name_filter(app.dialog).value = "LPH"
            await wait_until(pilot, lambda: _listed(nav) == ["..", "alphabet_dir", "Alpha.txt"], what="filtered")
            assert nav.highlighted == 1
            _name_filter(app.dialog).value = ""
            await wait_until(pilot, lambda: len(_listed(nav)) == 5, what="unfiltered")
            assert nav.highlighted == 0

    run(exercise())


def test_name_filter_reuses_scan_and_file_filter_results(tmp_path: Path, monkeypatch) -> None:
    # Typing and clearing use the scan snapshot, including the active file filter.
    # Changing the dropdown refreshes that filter even while a name is entered.
    (tmp_path / "alpha-dir").mkdir()
    (tmp_path / "alpha.wav").touch()
    (tmp_path / "alpha.txt").touch()
    checked: list[str] = []

    def wav_only(path: Path) -> bool:
        checked.append(path.name)
        return path.suffix == ".wav"

    filters = Filters(("WAV", wav_only), ("All", lambda _path: True))
    app = _Host(PickerScreen(PickSpec.choose_file(filters=filters), tmp_path))

    def unexpected_check(path: Path) -> bool:
        pytest.fail(f"Rechecked {path} after scanning")

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            await _loaded(pilot, nav, tmp_path)
            assert _listed(nav) == ["..", "alpha-dir", "alpha.wav"]
            assert set(checked) == {"alpha.txt", "alpha.wav"}
            checked.clear()
            for check in ("is_dir", "is_file", "is_symlink"):
                monkeypatch.setattr(directory_navigation, check, unexpected_check)

            name_filter = _name_filter(app.dialog)
            name_filter.value = "txt"
            await wait_until(pilot, lambda: _listed(nav) == ["..", "No matches"], what="both filters applied")
            name_filter.value = ""
            await wait_until(pilot, lambda: _listed(nav) == ["..", "alpha-dir", "alpha.wav"], what="name cleared")
            name_filter.value = "txt"
            await wait_until(pilot, lambda: nav.name_filter == "txt", what="name filter active")
            app.dialog.query_one("#file-filter", FileFilter).value = 1
            await wait_until(pilot, lambda: _listed(nav) == ["..", "alpha.txt"], what="new file filter applied")
            assert not checked

    run(exercise())


def test_name_filter_lists_no_matches_placeholder(tmp_path: Path) -> None:
    # Nothing matching leaves ".." (highlighted) above a disabled placeholder
    (tmp_path / "a.txt").write_text("x")
    app = _Host(PickerScreen(PickSpec.choose_file(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            await _loaded(pilot, nav, tmp_path)
            _name_filter(app.dialog).value = "zzz"
            await wait_until(pilot, lambda: _listed(nav) == ["..", "No matches"], what="no matches")
            assert nav.get_option_at_index(1).disabled
            assert nav.highlighted == 0

    run(exercise())


def test_name_filter_clears_on_navigation(tmp_path: Path) -> None:
    # The filter was for the directory it was typed in: entering a match shows the new one in full
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "inner.txt").write_text("x")
    (tmp_path / "other.txt").write_text("x")
    app = _Host(PickerScreen(PickSpec.choose_file(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            await _loaded(pilot, nav, tmp_path)
            _name_filter(app.dialog).value = "su"
            await wait_until(pilot, lambda: _listed(nav) == ["..", "sub"], what="filtered")
            nav.focus()
            await pilot.press("enter")
            await _loaded(pilot, nav, tmp_path / "sub")
            await wait_until(pilot, lambda: _name_filter(app.dialog).value == "", what="filter cleared")
            assert nav.name_filter == ""
            assert _listed(nav) == ["..", "inner.txt"]

    run(exercise())


def test_name_filter_takes_typed_keys_and_ignores_enter(tmp_path: Path) -> None:
    # Printable keys go to the filter, not to screen hotkeys ("." toggles hidden files
    # elsewhere), and Enter there neither confirms nor navigates
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / ".hidden").write_text("x")
    app = _Host(PickerScreen(PickSpec.choose_file(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            await _loaded(pilot, nav, tmp_path)
            name_filter = _name_filter(app.dialog)
            name_filter.focus()
            await pilot.press("full_stop", "t")
            await wait_until(pilot, lambda: _listed(nav) == ["..", "a.txt"], what="filtered")
            assert name_filter.value == ".t" and not nav.show_hidden
            await pilot.press("enter")
            await pilot.pause()
            assert app.result is _UNSET and nav.location == tmp_path and name_filter.has_focus

    run(exercise())


def test_name_filter_escape_clears_then_cancels(tmp_path: Path) -> None:
    app = _Host(PickerScreen(PickSpec.choose_file(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            await _loaded(pilot, app.dialog.navigation, tmp_path)
            name_filter = _name_filter(app.dialog)
            name_filter.focus()
            await pilot.press("x", "escape")
            await pilot.pause()
            assert name_filter.value == "" and app.result is _UNSET
            await pilot.press("escape")
            await wait_until(pilot, lambda: app.result is None, what="cancel")

    run(exercise())


def test_name_filter_hidden_and_cleared_when_narrow(tmp_path: Path) -> None:
    # Below NAME_FILTER_MIN_WIDTH the filter is hidden, and cleared so no unseen text narrows the list
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "b.txt").write_text("x")
    app = _Host(PickerScreen(PickSpec.choose_file(), tmp_path))
    width = PickerScreen.NAME_FILTER_MIN_WIDTH

    async def exercise() -> None:
        async with app.run_test(size=(width, 24)) as pilot:
            nav = app.dialog.navigation
            await _loaded(pilot, nav, tmp_path)
            group = app.dialog.query_one("#name-filter-group")
            name_filter = _name_filter(app.dialog)
            assert group.display
            name_filter.focus()
            name_filter.value = "a"
            await wait_until(pilot, lambda: _listed(nav) == ["..", "a.txt"], what="filtered")
            await pilot.resize_terminal(width - 1, 24)
            await wait_until(pilot, lambda: not group.display, what="hidden")
            await wait_until(pilot, lambda: _listed(nav) == ["..", "a.txt", "b.txt"], what="unfiltered")
            assert name_filter.value == "" and nav.has_focus
            await pilot.resize_terminal(width, 24)
            await wait_until(pilot, lambda: group.display, what="shown")

    run(exercise())


# --- Scanning a directory

def _gate_iterdir(monkeypatch, slow: Path) -> threading.Event:
    """Hold scans of `slow` (on the worker thread) until the returned event is set."""
    release = threading.Event()
    iterdir = Path.iterdir

    def gated(self: Path):
        if self == slow:
            release.wait(5)
        return iterdir(self)

    monkeypatch.setattr(Path, "iterdir", gated)
    return release


def test_slow_directory_shows_only_a_placeholder_until_scanned(tmp_path: Path, monkeypatch) -> None:
    # Entering a slow directory drops the old rows at once: Down+Enter mid-scan can't
    # pick the parent's file, which used to stay listed (and selectable) until the scan finished
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "new.txt").write_text("x")
    (tmp_path / "old.txt").write_text("x")
    release = _gate_iterdir(monkeypatch, tmp_path / "sub")
    app = _Host(PickerScreen(PickSpec.choose_file(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            try:
                await _loaded(pilot, nav, tmp_path)
                await _highlight(pilot, nav, "sub")
                await pilot.press("enter")
                await wait_until(pilot, lambda: nav.location == tmp_path / "sub", what="navigation")
                assert nav.is_scanning
                assert nav.option_count == 1
                placeholder = nav.get_option_at_index(0)
                assert placeholder.disabled and str(placeholder.prompt) == DirectoryNavigation.SCANNING_PROMPT
                await pilot.press("down", "enter")
                await pilot.pause()
                assert app.result is _UNSET
                assert nav.highlighted is None and app.dialog.highlighted_path is None
            finally:
                release.set()
            await _loaded(pilot, nav, tmp_path / "sub")
            assert _names(nav) == ["..", "new.txt"]

    run(exercise())


def test_superseded_scan_publishes_nothing(tmp_path: Path, monkeypatch) -> None:
    # A scan still running when the user moves on (cancellation is only checked between
    # entries) mustn't leak its entries into the new listing, re-rooted under the new location
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "o1.txt").write_text("x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "new.txt").write_text("x")
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    is_dir = directory_navigation.is_dir

    def gated_is_dir(path: Path) -> bool:
        # Park the scan of "other" inside its first entry, on the worker thread only
        if path.parent.name == "other" and threading.current_thread() is not threading.main_thread():
            entered.set()
            release.wait(5)
            finished.set()
        return is_dir(path)

    monkeypatch.setattr(directory_navigation, "is_dir", gated_is_dir)
    app = _Host(PickerScreen(PickSpec.choose_file(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            try:
                await _loaded(pilot, nav, tmp_path)
                nav.location = tmp_path / "other"
                await wait_until(pilot, entered.is_set, what="scan of other")
                nav.location = tmp_path / "sub"
                await _loaded(pilot, nav, tmp_path / "sub")
            finally:
                release.set()
            await wait_until(pilot, finished.is_set, what="superseded scan")
            await pilot.pause(0.1)
            assert _names(nav) == ["..", "new.txt"]
            assert [entry.location.name for entry in nav._entries] == ["new.txt"]

    run(exercise())


# --- A directory that can't be entered

@pytest.fixture
def locked(tmp_path: Path) -> Iterable[Path]:
    """tmp_path/locked, with no permissions at all (`chmod 000`)."""
    if not hasattr(os, "geteuid") or os.geteuid() == 0:
        pytest.skip("needs POSIX permissions, enforced (not root)")
    path = tmp_path / "locked"
    path.mkdir()
    path.chmod(0)
    yield path
    path.chmod(0o700)


def test_locked_directory_shows_error_and_can_be_left(locked: Path) -> None:
    # Opening it used to crash the picker: the `..` row's size and time were
    # read with stat(), which needs search permission on the directory shown.
    # Now: a permission error, a `..` row that still leads back up, and Select
    # refuses it rather than returning a directory nothing can be read from
    parent = locked.parent
    app = _Host(PickerScreen(PickSpec.choose_directory(), parent))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            await _loaded(pilot, nav, parent)
            await _highlight(pilot, nav, "locked")
            await pilot.press("enter")
            await _loaded(pilot, nav, locked)
            await wait_until(pilot, lambda: _error(app.dialog) == "Permission error", what="listing error")
            assert _names(nav) == [".."]
            await _press_select(pilot, app.dialog)
            assert _error(app.dialog) == "The directory can't be opened (permission denied)"
            assert app.result is _UNSET
            await _highlight(pilot, nav, "..")
            await pilot.press("enter")
            await _loaded(pilot, nav, parent)
            assert app.result is _UNSET

    run(exercise())


def test_directory_failing_to_list_shows_reason_and_can_be_left(tmp_path: Path, monkeypatch) -> None:
    # A listing failure other than permissions (eg, a network share that drops,
    # or a directory deleted just before the scan; EIO stands in) used to be
    # raised out of the scan's worker thread, closing the app
    (tmp_path / "broken").mkdir()
    iterdir = Path.iterdir

    def failing(self: Path):
        if self == tmp_path / "broken":
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return iterdir(self)

    monkeypatch.setattr(Path, "iterdir", failing)
    app = _Host(PickerScreen(PickSpec.choose_directory(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            await _loaded(pilot, nav, tmp_path)
            await _highlight(pilot, nav, "broken")
            await pilot.press("enter")
            await _loaded(pilot, nav, tmp_path / "broken")
            await wait_until(pilot, lambda: _error(app.dialog) == os.strerror(errno.EIO), what="listing error")
            assert _names(nav) == [".."]
            await _highlight(pilot, nav, "..")
            await pilot.press("enter")
            await _loaded(pilot, nav, tmp_path)
            assert app.result is _UNSET

    run(exercise())


def test_too_long_name_shows_error_without_closing(tmp_path: Path) -> None:
    # A name over the filesystem's limit (255 bytes on Linux) used to raise
    # ENAMETOOLONG out of the live "Selects:" line on the keystroke that made it
    if sys.platform == "win32":
        pytest.skip("Windows has its own name-length limits and errors")
    app = _Host(PickerScreen(PickSpec.choose_directory(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            await _loaded(pilot, app.dialog.navigation, tmp_path)
            await _submit(pilot, app.dialog, "a" * 256)
            await wait_until(pilot, lambda: _error(app.dialog) == os.strerror(errno.ENAMETOOLONG))
            assert app.result is _UNSET

    run(exercise())


# --- Drives (Windows), and filesystem tests that can't tell

class _DriveHost(App[None]):
    """Mounts a drive list with fixed entries, starting on `drive`.

    Entries and drive are set directly: off Windows, `Path.drive` is empty and
    there are no drives to list.
    """

    def __init__(self, drive: str) -> None:
        super().__init__()
        self.drives = DriveNavigation()
        self.drives._entries = [Option("C:", id="C:"), Option("D:", id="D:")]
        self.drives.set_reactive(DriveNavigation.drive, drive)

    def compose(self):
        yield self.drives


def test_drive_list_without_an_entry_for_the_drive_highlights_nothing() -> None:
    # A UNC location (eg, a remembered `\\server\share\dir`, or one typed in)
    # used to raise OptionDoesNotExist from the drive list and close the app
    unc = r"\\server\share"
    app = _DriveHost(unc)

    async def exercise() -> None:
        async with app.run_test() as pilot:
            assert app.drives.highlighted is None
            app.drives.drive = "d:"
            await pilot.pause()
            assert app.drives.highlighted == 1
            app.drives.drive = unc
            await pilot.pause()
            assert app.drives.highlighted is None

    run(exercise())


@pytest.mark.parametrize(
    ("test", "fallback"), [(is_dir, False), (is_file, True), (is_symlink, False)]
)
def test_safe_tests_answer_their_fallback_for_any_os_error(tmp_path: Path, monkeypatch, test, fallback) -> None:
    # pathlib (before 3.14) raises errors other than "not found", eg a dropped
    # network share or bad credentials (EIO stands in); UI code must not crash on them
    def failing(self, *args, **kwargs):
        raise OSError(errno.EIO, "I/O error")

    monkeypatch.setattr(Path, "stat", failing)
    monkeypatch.setattr(Path, "lstat", failing)
    assert test(tmp_path) is fallback


# --- SuggestPath

def test_navigating_drops_suggestion_from_previous_directory(tmp_path: Path) -> None:
    # Input recomputes its suggestion only when its text changes, so a completion
    # made against the old directory must not survive navigation for Right to accept.
    # Moving the location while the input keeps focus is the case Textual's own
    # clear-on-focus doesn't cover.
    (tmp_path / "audio.wav").write_bytes(b"")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "audio-other.wav").write_bytes(b"")
    app = _Host(PickerScreen(PickSpec.choose_file(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = app.dialog.navigation
            field = app.dialog.path_input
            await _loaded(pilot, nav, tmp_path)
            field.focus()
            await pilot.press("a", "u", "d")
            await wait_until(pilot, lambda: field._suggestion == "audio.wav", what="first suggestion")
            nav.location = sub
            await _loaded(pilot, nav, sub)
            assert field.has_focus
            await pilot.press("right")
            await pilot.pause()
            assert field.value == "aud"

    run(exercise())


def _suggest(suggester: SuggestPath, value: str) -> str | None:
    return asyncio.run(suggester.get_suggestion(value))


def test_suggestion_matches_brackets_literally(tmp_path: Path) -> None:
    # App file names look like "[00001] [hash] ..."; [ ] must not act as a glob class
    (tmp_path / "[00001] voice clips").mkdir()
    assert _suggest(SuggestPath(root=tmp_path), "[00001] v") == "[00001] voice clips"


def test_suggestion_prefers_directories_then_name(tmp_path: Path) -> None:
    (tmp_path / "zeta_file.txt").write_text("x")
    (tmp_path / "zeta_dir").mkdir()
    (tmp_path / "zeta_another").mkdir()
    assert _suggest(SuggestPath(root=tmp_path), "z") == "zeta_another"


def test_suggestion_include_filter(tmp_path: Path) -> None:
    (tmp_path / "alpha.txt").write_text("x")
    (tmp_path / "alpha_dir").mkdir()
    (tmp_path / "beta.txt").write_text("x")
    only_dirs = SuggestPath(root=tmp_path, include=Path.is_dir)
    assert _suggest(only_dirs, "a") == "alpha_dir"
    assert _suggest(only_dirs, "b") is None


def test_suggestion_keeps_typed_form(tmp_path: Path, monkeypatch) -> None:
    # Absolute, `~` and trailing-separator input complete without rewriting the prefix
    (tmp_path / "projects").mkdir()
    (tmp_path / "projects" / "book1").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    suggester = SuggestPath(root="/")
    assert _suggest(suggester, f"{tmp_path}/pro") == f"{tmp_path}/projects"
    assert _suggest(suggester, "~/pro") == "~/projects"
    assert _suggest(suggester, "~/projects/") == "~/projects/book1"


def test_suggestion_skips_hidden_and_complete_paths(tmp_path: Path) -> None:
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "done").mkdir()
    suggester = SuggestPath(root=tmp_path)
    assert _suggest(suggester, "./") == "./done"  # ".hidden" isn't offered...
    assert _suggest(suggester, ".h") == ".hidden"  # ...unless the user types the dot
    assert _suggest(suggester, "done") is None


def test_suggestion_ignores_nul(tmp_path: Path) -> None:
    # A NUL (eg, pasted) offers nothing rather than raising out of the suggester
    (tmp_path / "sub").mkdir()
    suggester = SuggestPath(root=tmp_path)
    for value in ("s\x00", "a\x00b/", "sub/\x00"):
        assert _suggest(suggester, value) is None
