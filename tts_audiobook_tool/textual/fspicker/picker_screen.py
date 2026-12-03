"""The picker screen: one engine for every file and directory picker."""

from __future__ import annotations

import sys
from collections.abc import Iterable
from pathlib import Path
from typing import ClassVar, NamedTuple

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.reactive import var
from textual.screen import ModalScreen
from textual.widget import Widget
from textual.widgets import Button, Input, Select
from textual.widgets._select import SelectCurrent, SelectOverlay

from .parts import (
    CurrentDirectory,
    DirectoryNavigation,
    DriveNavigation,
    ReverseHighlightOptionList,
)
from .path_maker import MakePath
from .pick_spec import (
    Choose,
    ConfirmOverwrite,
    Errors,
    Existence,
    Kind,
    Navigate,
    PickSpec,
    Reject,
    decide,
)
from .safe_tests import is_dir
from .suggest_path import SuggestPath


class Dialog(Vertical):
    """The main dialog area. Errors show as its border subtitle."""


class InputBar(Horizontal):
    """The bar holding the path input, any extras, and the buttons."""


# The ignore covers a mismatch within Textual itself: `SelectOverlay._on_blur`
# and `OptionList._on_blur` name their parameter differently
class FileFilterOverlay(SelectOverlay, ReverseHighlightOptionList):  # pyright: ignore[reportIncompatibleMethodOverride]
    """The drop-down list of `FileFilter`, highlighted like the directory list."""


class FileFilter(Select[int]):
    """The file type filtering drop-down."""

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


def nearest_existing_directory(location: str | Path) -> Path:
    """The navigator can only list a directory that exists (eg, not a deleted
    project or a directory still to be created), so start from the nearest
    existing ancestor; cwd if there is none.
    """
    path = MakePath.of(location or ".").expanduser().absolute()
    for candidate in (path, *path.parents):
        if is_dir(candidate):
            return candidate
    return MakePath.of(".").absolute()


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
    them with these ids): `#dialog` (`Dialog`), `#navigation`
    (`DirectoryNavigation`), `#path-input` (`Input`), `#select` and `#cancel`
    (`Button`). Optional: `#current-directory`, `#drives` (Windows),
    `#file-filter` (when the spec has filters). The base only queries and
    handles events by these ids, so subclasses are free to add their own
    `Input`s, `Select`s and `Button`s.
    """

    DEFAULT_CSS = """
    PickerScreen {
        align: center middle;

        #dialog {
            width: 100%;
            max-width: 120;
            height: 100%;
            max-height: 120;
            margin: 2 2;
            border: solid #888888;
            background: $panel;
            border-title-color: $text;
            border-title-background: $panel;
            border-subtitle-color: $text;
            border-subtitle-background: $error;

            OptionList, OptionList:focus {
                background: $panel;
                background-tint: $panel;
            }
        }

        #navigation {
            height: 1fr;
        }

        #input-bar {
            height: auto;
            align: right middle;
            padding-top: 1;
            padding-right: 1;
            Button {
                margin-left: 1;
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
            #file-filter {
                width: 1fr;
            }
        }
    }
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("full_stop", "toggle_hidden"),
        Binding("escape", "cancel"),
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
        location: str | Path = ".",
        *,
        title: str = "",
        select_label: str = "",
        cancel_label: str = "Cancel",
        default_name: str = "",
        double_click_directories: bool = True,
        suggest_completions: bool = True,
    ) -> None:
        """
        Args:
            spec: What to pick.
            location: Starting directory; if missing, its nearest existing ancestor.
            title: The dialog's title.
            select_label: Select button label; defaults by mode (see `MODE_UI`).
            cancel_label: Cancel button label.
            default_name: Initial text of the path input (eg, a suggested file name).
            double_click_directories: Require a double click to open directories with the mouse.
            suggest_completions: Offer path completions in the input.
        """
        super().__init__()
        self.spec = spec
        self.dialog_title = title
        self._location = nearest_existing_directory(location)
        self._select_label = select_label or self.mode_ui.select_label
        self._cancel_label = cancel_label
        self._default_name = default_name
        self._double_click_directories = double_click_directories
        self._suggest_path = (
            SuggestPath(root=self._location, include=self._suggestion_include)
            if suggest_completions
            else None
        )
        self._pending_overwrite: Path | None = None
        """An existing file the user has been asked to confirm replacing."""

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
        with Dialog(id="dialog") as dialog:
            dialog.border_title = self.dialog_title
            yield from self.compose_header()
            with Horizontal(id="body"):
                yield from self.compose_navigation()
                yield from self.compose_side()
            with InputBar(id="input-bar"):
                yield from self.compose_input()
                yield from self.compose_input_extras()
                yield from self.compose_buttons()
            yield from self.compose_footer()

    def compose_header(self) -> Iterable[Widget]:
        yield CurrentDirectory(id="current-directory")

    def compose_navigation(self) -> Iterable[Widget]:
        if sys.platform == "win32":
            drives = DriveNavigation(self._location)
            drives.id = "drives"
            yield drives
        navigation = DirectoryNavigation(
            self._location,
            double_click_directories=self._double_click_directories,
            show_files=not self.spec.picks_directories,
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
        yield Button(self._select_label, id="select")
        yield Button(self._cancel_label, id="cancel")

    def compose_footer(self) -> Iterable[Widget]:
        """Below the input bar. Empty by default."""
        return ()

    def on_mount(self) -> None:
        if self.spec.filters:
            self.navigation.file_filter = self.spec.filters[0]
        self._update_current_directory()
        self.navigation.focus()

    # --- Hooks

    def validate(self, path: Path) -> str | None:
        """Final check on a path about to be returned: an error message, or `None` to accept.

        Defaults to the spec's `validate`.
        """
        return self.spec.validate(path) if self.spec.validate else None

    # --- Errors

    def set_error(self, message: str = "") -> None:
        """Show an error (or clear it, with no message)."""
        self.dialog.border_subtitle = message

    @on(DirectoryNavigation.Changed, "#navigation")
    @on(Input.Changed, "#path-input")
    def _clear_error(self) -> None:
        self._pending_overwrite = None
        self.set_error()

    @on(DirectoryNavigation.PermissionError, "#navigation")
    def _show_permission_error(self) -> None:
        self.set_error(Errors.PERMISSION)

    # --- Navigation

    @on(DirectoryNavigation.Changed, "#navigation")
    def _update_current_directory(self) -> None:
        location = self.location
        for current_directory in self.query("#current-directory").results(CurrentDirectory):
            current_directory.current_directory = location
        if self._suggest_path is not None:
            self._suggest_path.root = location

    @on(DriveNavigation.DriveSelected)
    def _change_drive(self, event: DriveNavigation.DriveSelected) -> None:
        self.navigation.location = event.drive_root

    @on(DirectoryNavigation.Highlighted, "#navigation")
    def _track_highlight(self, event: DirectoryNavigation.Highlighted) -> None:
        self.highlighted_path = event.path

    @on(DirectoryNavigation.Selected, "#navigation")
    def _fill_selected_file(self, event: DirectoryNavigation.Selected) -> None:
        """A file chosen in the list goes into the input; Enter there confirms it."""
        self.path_input.value = event.path.name
        self.path_input.focus()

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

    @on(Button.Pressed, "#cancel")
    def _cancel_pressed(self, event: Button.Pressed) -> None:
        event.stop()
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
        self.confirm(from_button=False)

    @on(Button.Pressed, "#select")
    def _confirm_from_button(self, event: Button.Pressed) -> None:
        event.stop()
        self.confirm(from_button=True)

    def confirm(self, *, from_button: bool) -> None:
        """Act on the path in the input (or the directory shown, if it's empty). See `decide()`."""
        decision = decide(self.spec, self.path_input.value, self.location, from_button=from_button)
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
        error = self.validate(path)
        if error:
            self.set_error(error)
        else:
            self.dismiss(path)
