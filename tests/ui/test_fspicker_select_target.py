"""The "Selects:" line: what the select button would pick, kept live in directory pickers."""
from pathlib import Path

from textual.widgets import Button

from tts_audiobook_tool.textual.fspicker import PickerScreen, PickSpec
from tts_audiobook_tool.textual.fspicker.parts import DirectoryNavigation, SelectTarget
from tts_audiobook_tool.textual.fspicker.parts.select_target import truncate_start
from tts_audiobook_tool.textual.picker_app import PickerApp
from textual_editor_stubs import run, wait_until


# --- truncate_start

def test_truncate_start_keeps_the_end() -> None:
    # Paths are cut from the start, since their end is the informative part
    assert truncate_start("/a/b/c", 10) == "/a/b/c"
    assert truncate_start("/home/user/books/MyBook", 10) == "…ks/MyBook"
    assert truncate_start("/x/MyBook", 1) == "…"
    assert truncate_start("/x/MyBook", 0) == ""


def test_truncate_start_counts_cells_not_characters() -> None:
    # Wide characters take two cells each
    assert truncate_start("/x/本本本", 5) == "…本本"


# --- In the picker

def _target(screen: PickerScreen) -> Path | None:
    return screen.query_one("#select-target", SelectTarget).target


async def _loaded(pilot, app: PickerApp, location: Path) -> PickerScreen:
    screen = app.screen
    assert isinstance(screen, PickerScreen)
    nav = screen.query_one(DirectoryNavigation)
    await wait_until(pilot, lambda: nav.location == location and nav.option_count > 0, what="listing")
    return screen


def test_target_follows_input_and_navigation(tmp_path: Path) -> None:
    # Empty input: the directory shown; typed text: that path (by the select
    # button's own rule); a path it would refuse: blank, not an early error
    (tmp_path / "sub").mkdir()
    app = PickerApp(PickerScreen(PickSpec.new_directory(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            screen = await _loaded(pilot, app, tmp_path)
            await wait_until(pilot, lambda: _target(screen) == tmp_path, what="initial")
            screen.path_input.value = "sub"
            await wait_until(pilot, lambda: _target(screen) == tmp_path / "sub", what="typed existing")
            screen.path_input.value = "fresh"
            await wait_until(pilot, lambda: _target(screen) == tmp_path / "fresh", what="typed new")
            screen.path_input.value = "a/b"
            await wait_until(pilot, lambda: _target(screen) is None, what="refused")
            screen.navigate_to(tmp_path / "sub")  # also clears the input
            await wait_until(pilot, lambda: _target(screen) == tmp_path / "sub", what="navigated")
            # The line names exactly what Select then returns
            screen.query_one("#select", Button).press()
            await wait_until(pilot, lambda: app.return_value is not None, what="exit")

    run(exercise())
    assert app.return_value == str(tmp_path / "sub")


def test_target_is_blank_where_select_would_refuse(tmp_path: Path) -> None:
    # Choose-directory mode refuses a missing directory
    (tmp_path / "x").mkdir()
    app = PickerApp(PickerScreen(PickSpec.choose_directory(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            screen = await _loaded(pilot, app, tmp_path)
            screen.path_input.value = "missing"
            await wait_until(pilot, lambda: _target(screen) is None, what="refused")

    run(exercise())


def test_long_path_is_cut_from_the_start(tmp_path: Path) -> None:
    deep = tmp_path / ("long-directory-name-" * 3) / "MyBook"
    deep.mkdir(parents=True)
    app = PickerApp(PickerScreen(PickSpec.choose_directory(), deep))

    async def exercise() -> None:
        async with app.run_test(size=(40, 20)) as pilot:
            screen = await _loaded(pilot, app, deep)
            widget = screen.query_one("#select-target", SelectTarget)
            await wait_until(pilot, lambda: widget.target == deep, what="target")
            text = str(widget.render())
            assert text.startswith("Selects: …") and text.endswith("/MyBook")
            assert len(text) == widget.content_size.width

    run(exercise())


def test_file_pickers_have_no_target_line(tmp_path: Path) -> None:
    # A file picker picks the file typed or chosen in the list, which is already clear
    (tmp_path / "a.txt").write_text("x")
    app = PickerApp(PickerScreen(PickSpec.choose_file(), tmp_path))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            screen = await _loaded(pilot, app, tmp_path)
            assert not screen.query("#select-target")

    run(exercise())
