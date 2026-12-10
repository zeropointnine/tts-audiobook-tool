"""The sound picker: P previews the highlighted file, S stops, with a header key hint."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from rich.text import Text
from textual.app import App
from textual.widgets import Input, Select, Static

from tts_audiobook_tool import ask
from tts_audiobook_tool.app_types import FileDialogType, Sound
from tts_audiobook_tool.constants import FILE_REQUESTOR_SOUND_TYPES, SOUND_FILE_SUFFIXES
from tts_audiobook_tool.menus.voice import voice_menu_shared
from tts_audiobook_tool.menus.voice.voice_menu_shared import VoiceMenuShared
from tts_audiobook_tool.prefs import Prefs
from tts_audiobook_tool.textual import sound_picker_screen
from tts_audiobook_tool.textual.fspicker import PickSpec
from tts_audiobook_tool.textual.fspicker.parts import DirectoryNavigation
from tts_audiobook_tool.textual.sound_picker_screen import (
    HINT_PLAY, HINT_STOP, NOT_PLAYABLE, SOUND_FILTERS, SoundPickerScreen,
)
from tts_audiobook_tool.textual.textual_shared import STYLE_ACCENT
from tts_audiobook_tool.tts_models.tts_model_type import TtsModelType
from textual_editor_stubs import run, wait_until

_UNSET = object()


class _Host(App[None]):
    def __init__(self, dialog: SoundPickerScreen) -> None:
        super().__init__()
        self.dialog = dialog
        self.result: object = _UNSET

    def on_mount(self) -> None:
        self.push_screen(self.dialog, callback=self._done)

    def _done(self, result) -> None:
        self.result = result


class _FakePlayer:
    """Stands in for PlaySoundUtil (one clip at a time), SoundFileUtil.load_range and SoundFileUtil.get_duration; plays are recorded by file name."""

    def __init__(self) -> None:
        self.current = ""
        self.played: list[str] = []
        self.stops = 0
        self.start_error = ""
        self.on_errors: list = []
        self.names: dict[int, str] = {}
        self.ranges: list[tuple[float, float]] = []
        """File name of each loaded sound, by its data's id."""
        self.durations: dict[str, float] = {}
        """Duration in seconds by file name; files absent from it probe as None."""
        self._count = 0

    def load_range(self, path: str, start: float, end: float) -> Sound | str:
        name = Path(path).name
        self.ranges.append((start, end))
        if "bad" in name:
            return "Error: unreadable"
        sound = Sound(np.ones(100, dtype=np.float32), 24000)
        self.names[id(sound.data)] = name
        return sound

    def get_duration(self, path: str) -> float | None:
        return self.durations.get(Path(path).name)

    def play_sound_async(self, sound: Sound, *, on_error=None) -> tuple[str, str]:
        if self.start_error:
            return "", self.start_error
        self._count += 1
        self.current = f"id{self._count}"
        self.played.append(self.names[id(sound.data)])
        # As the real monitor does, a failure clears the current id before reporting
        self.on_errors.append(lambda error: self._fail(error, on_error))
        return self.current, ""

    def _fail(self, error: str, on_error) -> None:
        self.current = ""
        if on_error is not None:
            on_error(error)

    def current_sound_id(self) -> str:
        return self.current

    def stop_sound_async(self) -> bool:
        was_playing = bool(self.current)
        self.current = ""
        self.stops += 1
        return was_playing


@pytest.fixture
def player(monkeypatch) -> _FakePlayer:
    fake = _FakePlayer()
    monkeypatch.setattr(sound_picker_screen, "PlaySoundUtil", fake)
    monkeypatch.setattr(
        sound_picker_screen, "SoundFileUtil",
        SimpleNamespace(load_range=fake.load_range, MAX_PREVIEW_SECONDS=60.0, get_duration=fake.get_duration),
    )
    return fake


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    for name in ("a.wav", "b.wav", "bad.wav", "notes.txt"):
        (tmp_path / name).write_text("x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.wav").write_text("x")
    return tmp_path


def _host(folder: Path) -> _Host:
    return _Host(SoundPickerScreen(PickSpec.choose_file(filters=SOUND_FILTERS), folder))


def _hint(app: _Host) -> str:
    return str(app.dialog.query_one("#play-hint", Static).content)


def _stop_hint(app: _Host) -> str:
    return str(app.dialog.query_one("#stop-hint", Static).content)


def _error(app: _Host) -> str:
    return str(app.dialog.query_one("#error", Static).content)


async def _ready(pilot, app: _Host, folder: Path) -> DirectoryNavigation:
    nav = app.dialog.navigation
    await wait_until(
        pilot, lambda: nav.location == folder.absolute() and not nav.is_scanning, what="listing",
    )
    return nav


async def _highlight(pilot, nav: DirectoryNavigation, name: str) -> None:
    names = [nav.get_option_at_index(i).location.name for i in range(nav.option_count)]  # type: ignore[attr-defined]
    nav.highlighted = names.index(name)
    await pilot.pause()


async def _play(pilot) -> None:
    await pilot.press("p")
    await pilot.pause()


def test_no_matches_at_root_clears_preview_target(tmp_path: Path, monkeypatch, player: _FakePlayer) -> None:
    # Model a root with no parent entry to take the highlight when filtering hides the file.
    monkeypatch.setattr(DirectoryNavigation, "is_root", property(lambda _nav: True))
    audio_path = tmp_path / "example.wav"
    audio_path.touch()
    app = _host(tmp_path)

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = await _ready(pilot, app, tmp_path)
            await wait_until(pilot, lambda: app.dialog.highlighted_path == audio_path, what="file highlighted")
            app.dialog.query_one("#name-filter", Input).value = "no match"
            await wait_until(pilot, lambda: nav.highlighted is None, what="no highlight")
            await wait_until(pilot, lambda: app.dialog.highlighted_path is None, what="preview target cleared")
            assert not _hint(app)
            nav.focus()
            await _play(pilot)
            assert not player.ranges

    run(exercise())


async def _stop(pilot) -> None:
    await pilot.press("s")
    await pilot.pause()


def test_hint_shows_only_for_files(player: _FakePlayer, folder: Path) -> None:
    app = _host(folder)

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = await _ready(pilot, app, folder)
            await _highlight(pilot, nav, "..")
            assert _hint(app) == ""
            assert _stop_hint(app) == ""
            await _highlight(pilot, nav, "sub")
            assert _hint(app) == ""
            await _highlight(pilot, nav, "a.wav")
            assert _hint(app) == HINT_PLAY
            assert _stop_hint(app) == ""  # Nothing plays yet
            # Only the key, "P" in "[P]", is accent-colored
            content = app.dialog.query_one("#play-hint", Static).content
            assert isinstance(content, Text)
            assert [(span.start, span.end, str(span.style)) for span in content.spans] == [(1, 2, STYLE_ACCENT)]

    run(exercise())


@pytest.mark.parametrize("duration, expected", [
    (None, ""),
    (12.4, " (12s)"),
    (59.6, " (60s)"),
    (60.0, " (60s)"),
    (60.1, " (>60s)"),
    (95.0, " (>60s)"),
])
def test_duration_suffix(duration: float | None, expected: str) -> None:
    # Whole seconds rounded half-up, capped at the preview length (MAX_PREVIEW_SECONDS)
    assert sound_picker_screen.duration_suffix(duration) == expected


def test_hint_shows_the_clip_duration(player: _FakePlayer, folder: Path) -> None:
    # The duration is probed off-thread when a file is highlighted and appended to the hint
    player.durations["a.wav"] = 12.4
    player.durations["b.wav"] = 75.0
    app = _host(folder)

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = await _ready(pilot, app, folder)
            await _highlight(pilot, nav, "a.wav")
            await wait_until(pilot, lambda: _hint(app) == f"{HINT_PLAY} (12s)", what="duration")
            await _highlight(pilot, nav, "b.wav")
            await wait_until(pilot, lambda: _hint(app) == f"{HINT_PLAY} (>60s)", what="cap")

    run(exercise())


def test_p_plays_and_s_stops(player: _FakePlayer, folder: Path) -> None:
    # P plays the file and the Stop label appears right-aligned; S stops it and the label goes
    app = _host(folder)

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = await _ready(pilot, app, folder)
            await _highlight(pilot, nav, "a.wav")
            await _play(pilot)
            await wait_until(pilot, lambda: player.played == ["a.wav"], what="play")
            assert player.ranges == [(0.0, 60.0)]  # Only the first minute is decoded
            await wait_until(pilot, lambda: _stop_hint(app) == HINT_STOP, what="stop label")
            await _stop(pilot)
            assert player.current == ""
            await wait_until(pilot, lambda: _stop_hint(app) == "", what="stop label gone")

    run(exercise())


def test_p_replays_the_playing_clip(player: _FakePlayer, folder: Path) -> None:
    # P always plays: pressing it on the playing clip restarts it instead of stopping it
    app = _host(folder)

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = await _ready(pilot, app, folder)
            await _highlight(pilot, nav, "a.wav")
            await _play(pilot)
            await wait_until(pilot, lambda: player.played == ["a.wav"], what="play")
            await _play(pilot)
            await wait_until(pilot, lambda: player.played == ["a.wav", "a.wav"], what="replay")
            assert player.current != ""  # Still playing after the replay

    run(exercise())


def test_p_on_another_file_replaces_playback(player: _FakePlayer, folder: Path) -> None:
    app = _host(folder)

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = await _ready(pilot, app, folder)
            await _highlight(pilot, nav, "a.wav")
            await _play(pilot)
            await wait_until(pilot, lambda: player.played == ["a.wav"], what="play a")
            await _highlight(pilot, nav, "b.wav")
            # While anything plays, the Stop label shows on the right regardless of the highlight
            await wait_until(pilot, lambda: _stop_hint(app) == HINT_STOP, what="stop label")
            await _play(pilot)
            await wait_until(pilot, lambda: player.played == ["a.wav", "b.wav"], what="play b")
            await wait_until(pilot, lambda: _stop_hint(app) == HINT_STOP, what="still showing")

    run(exercise())


def test_s_stops_any_playback_and_p_ignores_directories(player: _FakePlayer, folder: Path) -> None:
    # S stops whatever plays, including a clip the picker didn't start; off a file, P does nothing
    player.current = "elsewhere"
    app = _host(folder)

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = await _ready(pilot, app, folder)
            await _highlight(pilot, nav, "sub")
            assert _hint(app) == ""
            assert _stop_hint(app) == HINT_STOP  # Off a file, only Stop shows while something plays
            await _play(pilot)
            assert player.current == "elsewhere"  # P on a directory does nothing
            stops = player.stops
            await _play(pilot)
            assert player.stops == stops
            assert player.played == []
            await _stop(pilot)
            assert player.current == ""
            await wait_until(pilot, lambda: _stop_hint(app) == "", what="stop label gone")

    run(exercise())


async def _change_highlight(pilot, app: _Host, nav: DirectoryNavigation) -> None:
    await _highlight(pilot, nav, "b.wav")


async def _type_in_input(pilot, app: _Host, nav: DirectoryNavigation) -> None:
    app.dialog.path_input.value = "x"
    await pilot.pause()


async def _change_filter(pilot, app: _Host, nav: DirectoryNavigation) -> None:
    app.dialog.query_one("#file-filter", Select).value = 1
    await pilot.pause()


async def _toggle_hidden(pilot, app: _Host, nav: DirectoryNavigation) -> None:
    await pilot.press("full_stop")
    await pilot.pause()


async def _enter_directory(pilot, app: _Host, nav: DirectoryNavigation) -> None:
    nav.location = nav.location / "sub"
    await pilot.pause()


@pytest.mark.parametrize("trigger", [
    _change_highlight, _type_in_input, _change_filter, _toggle_hidden, _enter_directory,
])
def test_not_playable_error_clears(player: _FakePlayer, folder: Path, trigger) -> None:
    app = _host(folder)

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = await _ready(pilot, app, folder)
            await _highlight(pilot, nav, "bad.wav")
            await _play(pilot)
            await wait_until(pilot, lambda: _error(app) == NOT_PLAYABLE, what="error")
            assert _hint(app) == HINT_PLAY
            await trigger(pilot, app, nav)
            await wait_until(pilot, lambda: _error(app) == "", what="error cleared")

    run(exercise())


def test_other_errors_survive_play_error_triggers(player: _FakePlayer, folder: Path) -> None:
    # Only play errors clear on a highlight change; picker errors stay until their own triggers
    app = _host(folder)

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = await _ready(pilot, app, folder)
            app.dialog.set_error("A file must be chosen")
            await _highlight(pilot, nav, "b.wav")
            assert _error(app) == "A file must be chosen"

    run(exercise())


def test_playback_errors_are_shown_unless_superseded(player: _FakePlayer, folder: Path) -> None:
    # A start error shows as-is; a later failure shows only for the current preview
    app = _host(folder)

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = await _ready(pilot, app, folder)
            await _highlight(pilot, nav, "a.wav")
            player.start_error = "No output device"
            await _play(pilot)
            await wait_until(pilot, lambda: _error(app) == "No output device", what="start error")
            player.start_error = ""
            await _play(pilot)
            await wait_until(pilot, lambda: len(player.on_errors) == 1, what="play a")
            assert _error(app) == ""  # The next P clears it
            await _highlight(pilot, nav, "b.wav")
            await _play(pilot)
            await wait_until(pilot, lambda: len(player.on_errors) == 2, what="play b")
            player.on_errors[0]("stale failure")
            await pilot.pause()
            assert _error(app) == ""
            player.on_errors[1]("Audio output stopped")
            await wait_until(pilot, lambda: _error(app) == "Audio output stopped", what="late error")
            assert _hint(app) == HINT_PLAY

    run(exercise())


def test_hint_reverts_when_playback_ends(player: _FakePlayer, folder: Path) -> None:
    app = _host(folder)

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = await _ready(pilot, app, folder)
            await _highlight(pilot, nav, "a.wav")
            await _play(pilot)
            await wait_until(pilot, lambda: _stop_hint(app) == HINT_STOP, what="stop label")
            player.current = ""  # The clip finished by itself
            await wait_until(pilot, lambda: _stop_hint(app) == "", what="stop label gone")

    run(exercise())


@pytest.mark.parametrize("own_preview", [True, False])
def test_closing_stops_only_its_own_preview(player: _FakePlayer, folder: Path, own_preview: bool) -> None:
    app = _host(folder)

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = await _ready(pilot, app, folder)
            if own_preview:
                await _highlight(pilot, nav, "a.wav")
                await _play(pilot)
                await wait_until(pilot, lambda: player.current != "", what="play")
            else:
                player.current = "elsewhere"
            await pilot.press("escape")
            await wait_until(pilot, lambda: app.result is None, what="cancel")
            await pilot.pause()

    run(exercise())
    assert player.current == ("" if own_preview else "elsewhere")


def test_play_hint_has_its_own_header_line(player: _FakePlayer, folder: Path) -> None:
    # The preview hint sits below the title, left-aligned with it; the stop hint sits on
    # the same line right-aligned under the Escape hint. Both lines are kept while blank,
    # so the header never changes height
    app = _Host(SoundPickerScreen(PickSpec.choose_file(), folder, title="Select clip"))

    async def exercise() -> None:
        async with app.run_test() as pilot:
            nav = await _ready(pilot, app, folder)
            header = app.dialog.query_one("#header")
            title = app.dialog.query_one("#header-text").region
            blank_height = header.region.height
            assert _hint(app) == ""
            assert _stop_hint(app) == ""
            await _highlight(pilot, nav, "a.wav")
            await wait_until(pilot, lambda: _hint(app) == HINT_PLAY, what="hint")
            await pilot.pause()
            escape = app.dialog.query_one("#escape-hint").region
            hint = app.dialog.query_one("#play-hint").region
            stop = app.dialog.query_one("#stop-hint").region
            assert (escape.y, escape.right) == (title.y, header.content_region.right)
            assert hint.y == title.y + 1
            assert hint.x == title.x
            assert stop.y == hint.y
            assert stop.right == header.content_region.right
            assert header.region.height == blank_height

    run(exercise())


def test_picker_and_system_dialog_list_the_same_sound_files() -> None:
    # The Textual filter and the tkinter glob offer the same label and suffixes;
    # the Textual one matches regardless of case
    (gui_label, gui_glob), (gui_all, _) = FILE_REQUESTOR_SOUND_TYPES
    assert (SOUND_FILTERS[0].name, SOUND_FILTERS[1].name) == (gui_label, gui_all)
    assert gui_glob.split() == [f"*{suffix}" for suffix in SOUND_FILE_SUFFIXES]
    for suffix in SOUND_FILE_SUFFIXES:
        assert SOUND_FILTERS[0](Path(f"clip{suffix.upper()}"))
    assert not SOUND_FILTERS[0](Path("clip.txt"))


# --- Routing

@pytest.mark.parametrize("dialog_type", list(FileDialogType))
def test_ask_voice_file_follows_file_dialog_preference(
        monkeypatch, tmp_path: Path, prefs_path: Path, dialog_type: FileDialogType,
) -> None:
    # Each preference opens only its own UI, starting from the last voice directory
    prefs = Prefs(file_dialog_type=dialog_type, last_voice_dir=str(tmp_path))
    calls: dict[str, object] = {}
    monkeypatch.setattr(voice_menu_shared, "run_picker", lambda picker: calls.setdefault("tui", picker) and "")
    monkeypatch.setattr(ask, "ask_console_path", lambda *a, **kw: calls.setdefault("console", (a, kw)) and "")
    monkeypatch.setattr(ask, "ask_file_path", lambda *a, **kw: calls.setdefault("gui", (a, kw)) and "")

    assert VoiceMenuShared.ask_voice_file(prefs, list(TtsModelType)[0], "Select clip") == ""

    expected = {FileDialogType.TUI: "tui", FileDialogType.CONSOLE: "console", FileDialogType.GUI: "gui"}
    assert list(calls) == [expected[dialog_type]]
    if dialog_type is FileDialogType.TUI:
        picker = calls["tui"]
        assert isinstance(picker, SoundPickerScreen)
        assert picker.spec == PickSpec.choose_file(filters=SOUND_FILTERS)
        assert picker.dialog_title == "Select clip"
        assert picker._location == tmp_path.absolute()
    elif dialog_type is FileDialogType.CONSOLE:
        assert calls["console"] == (("Select clip",), {"prefill": str(tmp_path)})
    else:
        _, kwargs = calls["gui"]  # type: ignore[misc]
        assert kwargs["filetypes"] == FILE_REQUESTOR_SOUND_TYPES
        assert kwargs["initialdir"] == str(tmp_path)
