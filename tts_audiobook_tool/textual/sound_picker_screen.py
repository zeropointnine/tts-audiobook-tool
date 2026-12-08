"""A file picker for sound files, with P to preview the highlighted file and S to stop playback."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from pathlib import Path
from typing import ClassVar

from rich.text import Text
from textual import on, work
from textual.binding import Binding, BindingType
from textual.widget import Widget
from textual.widgets import Select, Static
from textual.worker import get_current_worker

from tts_audiobook_tool.app_types import Sound
from tts_audiobook_tool.constants import ALL_FILES_LABEL, SOUND_FILE_SUFFIXES, SOUND_FILES_LABEL
from tts_audiobook_tool.sound.play_sound_util import PlaySoundUtil
from tts_audiobook_tool.sound.sound_file_util import SoundFileUtil
from tts_audiobook_tool.textual.fspicker import Filters, PickerScreen
from tts_audiobook_tool.textual.fspicker.parts import DirectoryNavigation
from tts_audiobook_tool.textual.fspicker.safe_tests import is_file
from tts_audiobook_tool.textual.textual_shared import STYLE_ACCENT

SOUND_FILTERS = Filters(
    (SOUND_FILES_LABEL, lambda path: path.suffix.lower() in SOUND_FILE_SUFFIXES),
    (ALL_FILES_LABEL, lambda _path: True),
)
"""The usual filters for a sound picker (matching `FILE_REQUESTOR_SOUND_TYPES`)."""

NOT_PLAYABLE = "File is not playable"
HINT_PLAY = "[P] Preview audio"
HINT_STOP = "[S] Stop"

# Past this duration the hint labels it ">60s" instead of whole seconds. It matches
# `SoundFileUtil.MAX_PREVIEW_SECONDS`, so the label also says the preview is truncated.
DURATION_LABEL_MAX_SECONDS = 60.0

_KEY_HINT_PATTERN = re.compile(r"\[(.)\]")


def make_hint_text(hint: str) -> Text:
    """The hint with each key ("P" or "S" in "[P]"/"[S]") in the accent color."""
    text = Text(hint)
    for match in _KEY_HINT_PATTERN.finditer(hint):
        text.stylize(STYLE_ACCENT, match.start() + 1, match.start() + 2)
    return text


def duration_suffix(duration: float | None) -> str:
    """The highlighted file's duration for the hint: " (12s)" rounded to the second,
    " (>60s)" past the label cap, or "" when the duration is unknown."""
    if duration is None or not math.isfinite(duration) or duration <= 0:
        return ""
    if duration > DURATION_LABEL_MAX_SECONDS:
        return " (>60s)"
    return f" ({math.floor(duration + 0.5)}s)"

# How often the hint follows playback that ends by itself
_HINT_POLL_SECONDS = 0.25


class SoundPickerScreen(PickerScreen):
    """A `PickerScreen` that previews sound files.

    P plays the highlighted file (raw, its first `SoundFileUtil.MAX_PREVIEW_SECONDS`),
    replaying it if it's the one playing; S stops any playback. The preview hint is below
    the title on the header's left: "[P] Preview audio" with the highlighted file's
    duration (probed off-thread and cached); while anything plays, "[S] Stop" shows
    right-aligned under the Escape hint on the same line. Play errors show in `#error`
    and clear when the highlight, the listing or the path input changes.
    """

    DEFAULT_CSS = """
    /* Always one row (blank when there's no hint), so the header never changes height.
       Left-aligned below the title, in `#header-main` */
    SoundPickerScreen #play-hint {
        height: 1;
        padding: 0 1;
        color: #888888;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    /* Right-aligned under the Escape hint, like every `#header-extras` line;
       always one row (blank when nothing plays), so the header never changes height */
    SoundPickerScreen #stop-hint {
        height: 1;
        padding: 0 1;
        color: #888888;
    }
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("p,P", "play", show=False),
        Binding("s,S", "stop", show=False),
    ]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._request: object | None = None
        """Token of the current preview, from P until it stops or fails."""
        self._preview_path: Path | None = None
        self._sound_id = ""
        """Set once the current preview has started playing."""
        self._play_error_shown = False
        self._hint = ""
        self._stop_hint = ""
        self._durations: dict[Path, float | None] = {}
        """Probed durations by path, so re-highlighting a file doesn't re-probe it."""

    # --- Layout

    def compose_header(self) -> Iterable[Widget]:
        # Below the title, left-aligned: the preview hint
        yield from super().compose_header()
        yield Static("", id="play-hint", markup=False)

    def compose_header_extras(self) -> Iterable[Widget]:
        # Below the Escape hint, right-aligned like it: the stop hint
        yield from super().compose_header_extras()
        yield Static("", id="stop-hint", markup=False)

    def on_mount(self) -> None:
        # The base's on_mount runs too (Textual dispatches along the MRO)
        self._refresh_play_hint()
        self._probe_highlighted_duration()
        self.set_interval(_HINT_POLL_SECONDS, self._refresh_play_hint)

    def on_unmount(self) -> None:
        # Stop only the picker's own preview, never unrelated playback
        self._request = None
        if self._sound_id and PlaySoundUtil.current_sound_id() == self._sound_id:
            PlaySoundUtil.stop_sound_async()
        self._sound_id = ""

    # --- State

    def _highlighted_file(self) -> Path | None:
        path = self.highlighted_path
        return path if path is not None and is_file(path) else None

    def _is_loading(self) -> bool:
        return self._request is not None and not self._sound_id

    def _anything_playing(self) -> bool:
        return self._is_loading() or bool(PlaySoundUtil.current_sound_id())

    def _refresh_play_hint(self) -> None:
        path = self._highlighted_file()
        play_hint = (HINT_PLAY + duration_suffix(self._durations.get(path))) if path is not None else ""
        stop_hint = HINT_STOP if self._anything_playing() else ""
        if play_hint != self._hint:
            self._hint = play_hint
            self.query_one("#play-hint", Static).update(make_hint_text(play_hint))
        if stop_hint != self._stop_hint:
            self._stop_hint = stop_hint
            self.query_one("#stop-hint", Static).update(make_hint_text(stop_hint))

    def _probe_highlighted_duration(self) -> None:
        """Make sure the highlighted file's duration is cached, probing off the UI thread."""
        path = self._highlighted_file()
        if path is not None and path not in self._durations:
            self._probe_duration(path)

    @work(thread=True, exclusive=True, group="sound-duration")
    def _probe_duration(self, path: Path) -> None:
        duration = SoundFileUtil.get_duration(str(path))
        self._durations[path] = duration
        try:
            self.app.call_from_thread(self._refresh_play_hint)
        except RuntimeError:
            pass  # The app is exiting

    def _reset_preview(self) -> None:
        self._request = None
        self._preview_path = None
        self._sound_id = ""

    # --- Errors

    def set_error(self, message: str = "") -> None:
        # Any other error (or clearing) replaces a play error
        self._play_error_shown = False
        super().set_error(message)

    def _show_play_error(self, message: str) -> None:
        super().set_error(message)
        self._play_error_shown = True

    def _clear_play_error(self) -> None:
        """Clear a play error, leaving any other error alone."""
        if self._play_error_shown:
            self.set_error()

    def watch_highlighted_path(self) -> None:
        if self.is_mounted:
            self._clear_play_error()
            self._refresh_play_hint()
            self._probe_highlighted_duration()

    @on(DirectoryNavigation.Changed, "#navigation")
    def _refresh_hint_on_navigate(self) -> None:
        self._refresh_play_hint()
        self._probe_highlighted_duration()

    @on(Select.Changed, "#file-filter")
    def _clear_play_error_on_filter(self) -> None:
        self._clear_play_error()

    def action_toggle_hidden(self) -> None:
        super().action_toggle_hidden()
        self._clear_play_error()

    # --- Playback

    def action_play(self) -> None:
        """Play or replay the highlighted file, replacing any current playback.
        Off a file, it does nothing; S stops."""
        path = self._highlighted_file()
        if path is None:
            return
        self._clear_play_error()
        self._start_preview(path)
        self._refresh_play_hint()

    def action_stop(self) -> None:
        """Stop the current audio, whatever is playing and whatever is highlighted."""
        self._stop_preview()
        self._refresh_play_hint()

    def _stop_preview(self) -> None:
        self._reset_preview()
        self.workers.cancel_group(self, "sound-preview")
        PlaySoundUtil.stop_sound_async()

    def _start_preview(self, path: Path) -> None:
        request = self._request = object()
        self._preview_path = path
        self._sound_id = ""
        # The previous clip stops now, not once the new one has loaded
        PlaySoundUtil.stop_sound_async()
        self._load_preview(request, path)

    @work(thread=True, exclusive=True, group="sound-preview", exit_on_error=False)
    def _load_preview(self, request: object, path: Path) -> None:
        """Load off the UI thread. Only the start of a long file is decoded."""
        result = SoundFileUtil.load_range(str(path), 0.0, SoundFileUtil.MAX_PREVIEW_SECONDS)
        if get_current_worker().is_cancelled:
            return
        try:
            self.app.call_from_thread(self._play_loaded, request, result)
        except RuntimeError:
            pass  # The app is exiting

    def _play_loaded(self, request: object, result: Sound | str) -> None:
        if request is not self._request:
            return  # Superseded or stopped
        if isinstance(result, str) or result.data.size == 0:
            self._fail_preview(NOT_PLAYABLE)
            return

        def on_error(error: str) -> None:
            # From the playback thread; post to the UI without blocking it
            self.call_later(self._on_playback_error, request, error)

        sound_id, error = PlaySoundUtil.play_sound_async(result, on_error=on_error)
        if error:
            self._fail_preview(error)
            return
        self._sound_id = sound_id
        self._refresh_play_hint()

    def _on_playback_error(self, request: object, error: str) -> None:
        if request is self._request:
            self._fail_preview(error)

    def _fail_preview(self, message: str) -> None:
        self._reset_preview()
        self._show_play_error(message)
        self._refresh_play_hint()