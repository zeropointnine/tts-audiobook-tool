"""The picker screen: one engine for every file and directory picker."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import ClassVar, NamedTuple

from rich.cells import cell_len
from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.reactive import var
from textual.screen import ModalScreen
from textual.widget import Widget
from textual.widgets import Button, Input, Label, Select, Static
from textual.widgets._select import SelectCurrent, SelectOverlay

from .parts import (
    CurrentDirectory,
    DirectoryNavigation,
    DriveNavigation,
    ReverseHighlightOptionList,
    SelectTarget,
)
from .new_directory_dialog import NewDirectoryDialog
from .path_maker import MakePath
from .pick_spec import (
    Choose,
    ConfirmOverwrite,
    Existence,
    Kind,
    Navigate,
    PickSpec,
    Reject,
    check_directory_name,
    decide,
    os_error_message,
    strip_outer_quotes,
)
from .probe import canonical_path, make_directory, probe_create
from .safe_tests import is_dir
from .suggest_path import SuggestPath

from tts_audiobook_tool.textual.space_button import SpaceButton


class Dialog(Vertical):
    """The main dialog area. Fills the screen, without a border."""


class DialogHeader(Horizontal):
    """The area at the top of the dialog: the title on the left, extras flush right. Sizes to its contents."""


class HeaderExtras(Vertical):
    """Flush right in the header, from the title row down: key hints and the like, one per line, right-aligned."""


class InputBar(Horizontal):
    """The bar holding the path input, any extras, and the buttons."""


class LocationBar(Horizontal):
    """The line above the list: the directory shown on the left, the name filter flush right."""


class NameFilter(Input):
    """The name filter's input: narrows the list to entries whose names contain its text.

    Escape clears the text, or cancels the picker if there's none. Enter does nothing.
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "clear_or_cancel", show=False),
    ]

    def __init__(self, **kwargs) -> None:
        super().__init__(compact=True, **kwargs)

    async def action_clear_or_cancel(self) -> None:
        if self.value:
            self.value = ""
        else:
            await self.run_action("screen.cancel")

    async def action_submit(self) -> None:
        # Not posting `Submitted`: the filter applies as it's typed, and nothing
        # up the DOM should mistake its Enter for a confirmation
        pass


# The ignore covers a mismatch within Textual itself: `SelectOverlay._on_blur`
# and `OptionList._on_blur` name their parameter differently
class FileFilterOverlay(SelectOverlay, ReverseHighlightOptionList):  # pyright: ignore[reportIncompatibleMethodOverride]
    """The drop-down list of `FileFilter`, highlighted like the directory list."""


class FileFilter(Select[int]):
    """The file type filtering drop-down.

    Shares the input bar's spare width but is capped at `MAX_WIDTH` cells, unless
    its widest label needs more to show in full.
    """

    MAX_WIDTH: ClassVar[int] = 25
    CHROME_WIDTH: ClassVar[int] = 8
    """Cells around the label: `SelectCurrent`'s tall border (2), its padding (4), and the arrow with its gap (2)."""

    def __init__(self, options: Iterable[tuple[str, int]], **kwargs) -> None:
        options = list(options)
        super().__init__(options, **kwargs)
        widest = max((cell_len(label) for label, _ in options), default=0)
        self.styles.max_width = max(self.MAX_WIDTH, widest + self.CHROME_WIDTH)

    def compose(self) -> ComposeResult:
        # Mirrors `Select.compose` (Textual 8.2.8), with the overlay swapped
        yield SelectCurrent(self.prompt)
        yield FileFilterOverlay(type_to_search=self._type_to_search).data_bind(
            compact=Select.compact
        )


class ModeUI(NamedTuple):
    """Mode-dependent UI defaults."""

    select_label: str
    placeholder: str


def default_location() -> Path:
    """Where a picker starts with no location given: the home directory, or
    cwd if home can't be determined. Not cwd first: an app's cwd is often its
    install directory, rarely where the user's files are.
    """
    try:
        home = MakePath.of("~").expanduser()
    except RuntimeError:  # home directory can't be determined
        return MakePath.of(".").absolute()
    return home if is_dir(home) else MakePath.of(".").absolute()


def nearest_existing_directory(location: str | Path) -> Path:
    """The navigator can only list a directory that exists (eg, not a deleted
    project or a directory still to be created), so start from the nearest
    existing ancestor; `default_location()` with no location, or no such ancestor.
    """
    if not location:
        return default_location()
    path = MakePath.of(location).expanduser().absolute()
    for candidate in (path, *path.parents):
        if is_dir(candidate):
            return candidate
    return default_location()


class PickerScreen(ModalScreen[Path | None]):
    """A picker for one file or directory path. Dismisses with the `Path`, or `None` if cancelled.

    Where changes go:

    - Mode (file/directory, must exist/may be new): `PickSpec`. Never subclass for it.
    - Mode-dependent UI defaults (button label, placeholder): `MODE_UI`.
    - Per call (title, labels, start location, default name): constructor.
    - Per picker type (extra panes, buttons, previews): subclass, overriding
      the `compose_*` sections (call `super()` to wrap rather than replace) and
      adding `DEFAULT_CSS` / `BINDINGS`. Widgets can follow `highlighted_path`.
    - What counts as a valid pick: `PickSpec.validate`, or override `validate()`.

    Required widgets (a subclass may move, wrap or restyle them, but must keep
    them with these ids): `#dialog` (`Dialog`), `#header` (`DialogHeader`),
    `#header-text` (`Static`), `#error` (`Static`), `#navigation`
    (`DirectoryNavigation`), `#path-input` (`Input`), `#select` (`Button`).
    Optional: `#new-directory` (`Button`, when the spec has `offer_mkdir`),
    `#select-target` (`SelectTarget`, in directory pickers; the
    `compose_footer` section), `#location-bar` (the `compose_current_directory`
    section) holding `#current-directory` and `#name-filter-group` (with
    `#name-filter`, a `NameFilter`; hidden below `NAME_FILTER_MIN_WIDTH`), `#drives` (Windows),
    `#file-filter` (when the spec has filters), `#header-main` (holds the
    `compose_header` section), `#header-extras` (flush right in the header;
    the `compose_header_extras` section) and `#escape-hint` (in it).

    There is no cancel button: Escape cancels, as the header's hint says, as
    in the app's other full-screen UIs.

    Textual runs each class's own handlers (eg `on_mount`) along the MRO, so a
    subclass handler must not call `super()`'s. The base only queries and
    handles events by these ids, so subclasses are free to add their own
    `Input`s, `Select`s and `Button`s.
    """

    DEFAULT_CSS = """
    PickerScreen {
        align: center middle;

        #dialog {
            width: 100%;
            height: 100%;
            background: $panel;

            OptionList, OptionList:focus {
                background: $panel;
                background-tint: $panel;
            }
        }

        /* COL_ACCENT title over a COL_DIM rule */
        #header {
            height: auto;
            border-bottom: solid #888888;
        }
        /* The title column sizes to its text (capped, so the hints stay visible) and
           the extras column takes the rest, so each of its lines can right-align
           on its own: Textual's `align` would move them only as one block, and
           full-width lines in an auto-width column can't size it */
        #header-main {
            width: auto;
            max-width: 65%;
            height: auto;
        }
        #header-extras {
            width: 1fr;
            height: auto;
        }
        #header-extras > * {
            width: 100%;
            text-align: right;
        }
        #header-text {
            width: auto;
            color: #ffaa44;
            padding: 0 1;
            text-wrap: nowrap;
            text-overflow: ellipsis;
        }
        /* COL_DIM */
        #escape-hint {
            padding: 0 1;
            color: #888888;
        }

        /* The directory shown, over a COL_DIM rule, with the name filter flush right */
        #location-bar {
            height: auto;
            border-bottom: solid #888888;
        }
        #name-filter-group {
            width: auto;
            height: 1;
            padding-right: 1;
            Label {
                margin-right: 1;
            }
        }
        #name-filter {
            width: 12;
            background: $panel;
        }
        &.-narrow #name-filter-group {
            display: none;
        }

        #navigation {
            height: 1fr;
            padding: 0;
            /* Entries start right below the rule above */
            border-top: none;
        }

        /* COL_ERROR. Always one row (blank when there's no error), spacing the input
           bar from the list, so showing an error never changes the layout */
        #error {
            width: 100%;
            height: 1;
            padding: 0 1;
            color: #ff0000;
            text-wrap: nowrap;
            text-overflow: ellipsis;
        }

        #input-bar {
            height: auto;
            align: right middle;
            padding-right: 1;
            #select {
                min-width: 12;
            }
            #new-directory {
                min-width: 15;
            }
            /* COL_DIM borders, COL_ACCENT when focused (or hovered, for buttons) */
            Input, Button, Select > SelectCurrent, Select > SelectOverlay {
                border: tall #888888;
            }
            Input:focus, Button:focus, Button:hover, Select:focus > SelectCurrent {
                border: tall #ffaa44;
            }
            #path-input {
                width: 2fr;
            }
            /* Capped by `FileFilter` (its max-width) */
            #file-filter {
                width: 1fr;
            }
        }
    }
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("full_stop", "toggle_hidden"),
        Binding("escape", "cancel"),
        Binding("ctrl+n", "new_directory"),
    ]

    NAME_FILTER_MIN_WIDTH: ClassVar[int] = 60
    """Narrower than this (in cells), the name filter is hidden, and cleared."""

    # Unannotated: Textual's own annotation (`ClassVar[...] | None`) reads as an instance variable
    HORIZONTAL_BREAKPOINTS = [
        (0, "-narrow"),
        (NAME_FILTER_MIN_WIDTH, "-wide"),
    ]

    MODE_UI: ClassVar[dict[tuple[Kind, Existence], ModeUI]] = {
        (Kind.FILE, Existence.MUST_EXIST): ModeUI("Open", "File name or path"),
        (Kind.FILE, Existence.MAY_EXIST): ModeUI("Save", "File name or path"),
        (Kind.FILE, Existence.MUST_NOT_EXIST): ModeUI("Save", "New file name or path"),
        (Kind.DIRECTORY, Existence.MUST_EXIST): ModeUI(
            "Select", "Directory path, or empty for this one"
        ),
        (Kind.DIRECTORY, Existence.MAY_EXIST): ModeUI(
            "Select", "Directory path (new or existing), or empty for this one"
        ),
        (Kind.DIRECTORY, Existence.MUST_NOT_EXIST): ModeUI("Create", "New directory name or path"),
    }
    """Mode-dependent UI defaults, keyed by the spec's kind and existence."""

    highlighted_path: var[Path | None] = var[Path | None](None)
    """The entry highlighted in the directory list (for previews and the like)."""

    def __init__(
        self,
        spec: PickSpec,
        location: str | Path = "",
        *,
        title: str = "",
        select_label: str = "",
        default_name: str = "",
        double_click_directories: bool = True,
        suggest_completions: bool = True,
    ) -> None:
        """
        Args:
            spec: What to pick.
            location: Starting directory; if missing, its nearest existing ancestor.
                Empty for `default_location()` (home).
            title: The dialog's title, shown in the header (see `set_header_text`).
            select_label: Select button label; defaults by mode (see `MODE_UI`).
            default_name: Initial text of the path input (eg, a suggested file name).
            double_click_directories: Require a double click to open directories with the mouse.
            suggest_completions: Offer path completions in the input.
        """
        super().__init__()
        self.spec = spec
        self.dialog_title = title
        self._location = nearest_existing_directory(location)
        self._select_label = select_label or self.mode_ui.select_label
        self._default_name = default_name
        self._double_click_directories = double_click_directories
        self._suggest_path = (
            SuggestPath(root=self._location, include=self._suggestion_include)
            if suggest_completions
            else None
        )
        self._pending_overwrite: Path | None = None
        """An existing file the user has been asked to confirm replacing."""
        self._click_filled: str | None = None
        """The input text put there by the latest click on a list entry, cleared on navigation if unedited."""

    @property
    def mode_ui(self) -> ModeUI:
        return self.MODE_UI[(self.spec.kind, self.spec.existence)]

    # --- Required widgets

    @property
    def dialog(self) -> Dialog:
        return self.query_one("#dialog", Dialog)

    @property
    def navigation(self) -> DirectoryNavigation:
        return self.query_one("#navigation", DirectoryNavigation)

    @property
    def path_input(self) -> Input:
        return self.query_one("#path-input", Input)

    @property
    def location(self) -> Path:
        """The directory currently shown."""
        return self.navigation.location

    # --- Layout sections (override to extend; `yield from super().compose_x()` to keep the base's)

    def compose(self) -> ComposeResult:
        with Dialog(id="dialog"):
            with DialogHeader(id="header"):
                with Vertical(id="header-main"):
                    yield from self.compose_header()
                with HeaderExtras(id="header-extras"):
                    yield from self.compose_header_extras()
            yield from self.compose_current_directory()
            with Horizontal(id="body"):
                yield from self.compose_navigation()
                yield from self.compose_side()
            yield Static(id="error", markup=False)
            with InputBar(id="input-bar"):
                yield from self.compose_input()
                yield from self.compose_input_extras()
                yield from self.compose_buttons()
            yield from self.compose_footer()

    def compose_header(self) -> Iterable[Widget]:
        """Inside `#header`, above its dividing rule. Holds the title line (and any lines below it)."""
        yield Static(self.dialog_title, id="header-text", markup=False)

    def compose_header_extras(self) -> Iterable[Widget]:
        """Flush right in `#header`, stacked down from the title row, each line right-aligned.

        Holds the Escape key hint; a subclass can add lines below it (eg, the sound picker's play hint).
        """
        yield Static("[ESC] cancel", id="escape-hint", markup=False)

    def compose_current_directory(self) -> Iterable[Widget]:
        """The line above the list: the directory shown, and the name filter flush right."""
        yield LocationBar(
            CurrentDirectory(id="current-directory"),
            Horizontal(Label("Name:"), NameFilter(id="name-filter"), id="name-filter-group"),
            id="location-bar",
        )

    def compose_navigation(self) -> Iterable[Widget]:
        if sys.platform == "win32":
            drives = DriveNavigation(self._location)
            drives.id = "drives"
            yield drives
        navigation = DirectoryNavigation(
            self._location,
            double_click_directories=self._double_click_directories,
            files_selectable=not self.spec.picks_directories,
        )
        navigation.id = "navigation"
        yield navigation

    def compose_side(self) -> Iterable[Widget]:
        """Beside the directory list (eg, a preview pane). Empty by default."""
        return ()

    def compose_input(self) -> Iterable[Widget]:
        yield Input(
            self._default_name,
            placeholder=self.mode_ui.placeholder,
            suggester=self._suggest_path,
            id="path-input",
        )

    def compose_input_extras(self) -> Iterable[Widget]:
        """Between the path input and the buttons. Holds the file filter, if any."""
        if self.spec.filters:
            yield FileFilter(
                self.spec.filters.selections,
                prompt="File filter",
                value=0,
                allow_blank=False,
                id="file-filter",
            )

    def compose_buttons(self) -> Iterable[Widget]:
        if self.spec.offer_mkdir:
            yield SpaceButton("New directory", id="new-directory")
        yield SpaceButton(self._select_label, id="select")

    def compose_footer(self) -> Iterable[Widget]:
        """Below the input bar. In directory pickers, the line naming what Select would pick."""
        if self.spec.picks_directories:
            yield SelectTarget(id="select-target")

    def on_mount(self) -> None:
        if self.spec.filters:
            self.navigation.file_filter = self.spec.filters[0]
        self._update_current_directory()
        self._update_select_target()
        self.navigation.focus()

    # --- Hooks

    def validate(self, path: Path) -> str | None:
        """Final check on a path about to be returned: an error message, or `None` to accept.

        Defaults to the spec's `validate`.
        """
        return self.spec.validate(path) if self.spec.validate else None

    # --- Header

    def set_header_text(self, text: str) -> None:
        """Replace the header's title line."""
        self.query_one("#header-text", Static).update(text)

    # --- Errors

    def set_error(self, message: str = "") -> None:
        """Show an error on the line above the input bar (or clear it, with no message)."""
        self.query_one("#error", Static).update(message)

    @on(DirectoryNavigation.Changed, "#navigation")
    @on(Input.Changed, "#path-input")
    def _clear_error(self) -> None:
        self._pending_overwrite = None
        self.set_error()

    @on(DirectoryNavigation.ScanFailed, "#navigation")
    def _show_scan_error(self, event: DirectoryNavigation.ScanFailed) -> None:
        self.set_error(os_error_message(event.error))

    # --- Navigation

    @on(DirectoryNavigation.Changed, "#navigation")
    def _update_current_directory(self) -> None:
        location = self.location
        for current_directory in self.query("#current-directory").results(CurrentDirectory):
            current_directory.current_directory = location
        if self._suggest_path is not None:
            self._suggest_path.root = location
            # Input only recomputes its suggestion when its value changes, so one
            # completed against the old directory would otherwise survive for Right to accept
            for path_input in self.query("#path-input").results(Input):
                path_input._suggestion = ""

    @on(DirectoryNavigation.Changed, "#navigation")
    @on(Input.Changed, "#path-input")
    def _update_select_target(self) -> None:
        """Name what the select button would pick, by the same rule it uses (`decide()`).

        Blank where it would show an error instead (eg, a half-typed path), so
        typing isn't nagged before anything is confirmed. Shows the path as
        `decide()` resolves it: no probe, and so no canonical form.
        """
        for select_target in self.query("#select-target").results(SelectTarget):
            decision = decide(self.spec, self.path_input.value, self.location, from_button=True)
            select_target.target = decision.path if isinstance(decision, Choose) else None

    # --- Name filter

    @on(Input.Changed, "#name-filter")
    def _apply_name_filter(self, event: Input.Changed) -> None:
        self.navigation.name_filter = event.value

    @on(DirectoryNavigation.Changed, "#navigation")
    def _clear_name_filter(self) -> None:
        """Blank the filter on navigating (the list has already dropped it): it was for the old directory."""
        for name_filter in self.query("#name-filter").results(NameFilter):
            name_filter.value = ""

    def on_resize(self, event: events.Resize) -> None:
        """Clear the name filter as it's hidden, so the list isn't narrowed by text that can't be seen."""
        if event.size.width >= self.NAME_FILTER_MIN_WIDTH:
            return
        for name_filter in self.query("#name-filter").results(NameFilter):
            if name_filter.has_focus:
                self.navigation.focus()
            name_filter.value = ""

    @on(DriveNavigation.DriveSelected)
    def _change_drive(self, event: DriveNavigation.DriveSelected) -> None:
        self.navigation.location = event.drive_root

    @on(DirectoryNavigation.Highlighted, "#navigation")
    def _track_highlight(self, event: DirectoryNavigation.Highlighted) -> None:
        self.highlighted_path = event.path

    @on(DirectoryNavigation.Changed, "#navigation")
    def _forget_highlight(self) -> None:
        # The list is cleared while the new location is scanned; nothing is highlighted until it's shown
        self.highlighted_path = None

    @on(DirectoryNavigation.Clicked, "#navigation")
    def _fill_from_click(self, event: DirectoryNavigation.Clicked) -> None:
        """Put a clicked pickable entry's name in the input, so the select button acts on it.

        Focus stays on the list (eg, for the second click of a double click).
        """
        if not self._fills_on_click(event.path):
            return
        name = event.path.name
        # A name typed with a leading "~" means a home directory, and one wrapped
        # in quotes loses them as typed, so anchor such names here
        anchor = name.startswith("~") or strip_outer_quotes(name) != name
        text = f".{os.sep}{name}" if anchor else name
        self.path_input.value = text
        self._click_filled = text

    def _fills_on_click(self, path: Path) -> bool:
        """Does a single click on this entry fill the input? Only for entries this picker could pick."""
        if path.name == "..":
            return False
        if self.spec.picks_directories:
            # In "create" mode an existing directory can't be picked; clicking it is just browsing
            return is_dir(path) and self.spec.existence is not Existence.MUST_NOT_EXIST
        return not is_dir(path)

    @on(DirectoryNavigation.Changed, "#navigation")
    def _forget_click_fill(self) -> None:
        """Clear a clicked name, still unedited, on navigating: it would name an entry of the old directory.

        Text typed (or given as `default_name`) is kept, eg a name to save under while browsing.
        """
        if self._click_filled is not None and self.path_input.value == self._click_filled:
            self.path_input.value = ""
        self._click_filled = None

    @on(DirectoryNavigation.Selected, "#navigation")
    def _pick_selected_file(self, event: DirectoryNavigation.Selected) -> None:
        """Confirm a file chosen in the list (Enter or double click), leaving the input alone.

        Focus stays on the list, eg for a second Enter to confirm an overwrite.
        """
        self.confirm(from_button=False, typed=str(event.path))

    @on(Select.Changed, "#file-filter")
    def _change_filter(self, event: Select.Changed) -> None:
        if self.spec.filters and isinstance(event.value, int):
            self.navigation.file_filter = self.spec.filters[event.value]
        else:
            self.navigation.file_filter = None
        self.navigation.focus()

    def action_toggle_hidden(self) -> None:
        self.navigation.toggle_hidden()

    def action_cancel(self) -> None:
        self.dismiss(None)

    def _suggestion_include(self, candidate: Path) -> bool:
        """Directories always complete (they lead somewhere); files only if they're pickable."""
        if is_dir(candidate):
            return True
        if self.spec.picks_directories:
            return False
        file_filter = self.navigation.file_filter
        return file_filter is None or file_filter(candidate)

    def navigate_to(self, directory: Path) -> None:
        """Show the given directory, keeping focus in the input."""
        if sys.platform == "win32" and directory.drive:
            self.query_one("#drives", DriveNavigation).drive = directory.drive
        self.navigation.location = directory
        self.path_input.value = ""
        self.path_input.focus()

    # --- Confirmation

    @on(Input.Submitted, "#path-input")
    def _confirm_from_input(self, event: Input.Submitted) -> None:
        event.stop()
        # Blank input in a file picker has nothing to act on, so Enter there is a no-op
        # (in directory pickers it means the directory shown)
        if not self.spec.picks_directories and not self.path_input.value.strip():
            return
        self.confirm(from_button=False)

    @on(Button.Pressed, "#select")
    def _confirm_from_button(self, event: Button.Pressed) -> None:
        event.stop()
        self.confirm(from_button=True)

    def confirm(self, *, from_button: bool, typed: str | None = None) -> None:
        """Act on `typed`, by default the input's text (the directory shown, if empty). See `decide()`."""
        if typed is None:
            typed = self.path_input.value
        decision = decide(self.spec, typed, self.location, from_button=from_button)
        match decision:
            case Navigate(path):
                self.navigate_to(path)
            case Reject(message):
                self.set_error(message)
            case ConfirmOverwrite(path):
                if path == self._pending_overwrite:
                    self._accept(path)
                else:
                    self.set_error(f"{path.name} exists; {self._select_label} again to replace it")
                    self._pending_overwrite = path
            case Choose(path):
                self._accept(path)

    def _accept(self, path: Path) -> None:
        if self.spec.probe_create:
            # `decide()` only chooses an existing directory or a missing path
            probed = canonical_path(path) if is_dir(path) else probe_create(path)
            if isinstance(probed, str):
                self.set_error(probed)
                return
            path = probed
        error = self.validate(path)
        if error:
            self.set_error(error)
        else:
            self.dismiss(path)

    # --- New directory (with `offer_mkdir`)

    @on(Button.Pressed, "#new-directory")
    def _new_directory_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.action_new_directory()

    def action_new_directory(self) -> None:
        """Ask for a name and create that directory in the one shown, then open it."""
        if not self.spec.offer_mkdir:
            return
        self.app.push_screen(
            NewDirectoryDialog(self.location, self.make_named_directory), callback=self._open_new_directory,
        )

    def make_named_directory(self, name: str) -> Path | str:
        """Create directory `name` in the one shown: returns it (canonical), or an error message.

        Unlike a path typed in the input, `name` must be a plain name, and an
        existing entry by that name is an error rather than a pick.
        """
        error = check_directory_name(name)
        if error is not None:
            return error
        return make_directory(self.location / name)

    def _open_new_directory(self, path: Path | None) -> None:
        """Show the directory just made, so the usual confirm rules (eg, Select on empty input) pick it."""
        if path is not None:
            self.navigate_to(path)
