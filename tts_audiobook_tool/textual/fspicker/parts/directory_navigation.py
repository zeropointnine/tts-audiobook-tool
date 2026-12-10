"""Provides a widget for directory navigation."""

##############################################################################
# Backward compatibility.
from __future__ import annotations

##############################################################################
# Python imports.
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import ClassVar, Final, NamedTuple

##############################################################################
# Rich imports.
from rich.console import RenderableType
from rich.style import Style
from rich.table import Table
from rich.text import Text

##############################################################################
# Textual imports.
from textual import events, work
from textual.message import Message
from textual.reactive import var
from textual.widgets import OptionList
from textual.widgets.option_list import Option
from textual.worker import get_current_worker

##############################################################################
# Local imports.
from ..icons import DEFAULT_FOLDER_ICON, Icons
from ..path_filters import Filter
from ..path_maker import MakePath
from ..pick_spec import absolute_path
from ..safe_tests import is_dir, is_file, is_symlink
from .reverse_highlight_option_list import ReverseHighlightOptionList


##############################################################################
class DirectoryEntryStyling(NamedTuple):
    """Styling for directory entries."""

    hidden: Style
    """Styling for hidden entries."""

    name: Style
    """Styling for a name."""

    size: Style
    """Styling for a size."""

    time: Style
    """Styling for a time."""


##############################################################################
class DirectoryEntry(Option):
    """A directory entry for the `DirectoryNavigation` class."""

    LINK_ICON: Final[Text] = Text.from_markup(":link:")
    """The icon to use for links."""

    def __init__(
        self, location: Path, styles: DirectoryEntryStyling, *, is_directory: bool, disabled: bool = False
    ) -> None:
        self.location: Path = location.absolute()
        """The location of this directory entry."""
        self.is_directory = is_directory
        """The type observed during the scan (or known for `..`)."""
        self._styles = styles
        super().__init__(self._as_renderable(location), disabled=disabled)

    @classmethod
    def _name(cls, location: Path) -> Text:
        """Get a formatted name for the given location.

        Args:
            location: The location to get the name for.

        Returns:
            The formatted name.
        """
        return Text.assemble(
            location.name, " ", cls.LINK_ICON if is_symlink(location) else ""
        )

    @staticmethod
    def _mtime(location: Path) -> str:
        """Get a formatted modification time for the given location.

        Args:
            location: The location to get the modification time for.

        Returns:
            The formatted modification time, to the nearest second.
        """
        try:
            mtime = location.stat().st_mtime
        except OSError:  # eg, deleted since listed, or no search permission on its directory
            mtime = 0
        try:
            mdatetime = datetime.fromtimestamp(int(mtime))
        except OSError:
            # It's possible, on Windows anyway, for the attempt to convert a
            # time like this to throw an OSError. So we'll capture that and
            # default to the epoch.
            #
            # https://github.com/davep/textual-fspicker/issues/6#issuecomment-2669234263
            mdatetime = datetime.fromtimestamp(0)
        return mdatetime.isoformat().replace("T", " ")

    @staticmethod
    def _size(location: Path) -> str:
        """Get a formatted size for the given location.

        Args:
            location: The location to get the size for.

        Returns:
            The formatted size.
        """
        try:
            entry_size = location.stat().st_size
        except OSError:  # as for `_mtime`
            entry_size = 0
        # TODO: format well for a file browser.
        return str(entry_size)

    def _style(self, base: Style, location: Path) -> Style:
        """Decide the best style to use.

        Args:
            base: The base style to start with.
            location: The location to decide the style for.
        """
        return (
            base
            + Style(
                color=self._styles.hidden.color,
                italic=self._styles.hidden.italic,
                bold=self._styles.hidden.bold,
                underline=self._styles.hidden.underline,
            )
            if DirectoryNavigation.is_hidden(location)
            else base
        )

    def _as_renderable(self, location: Path) -> RenderableType:
        """Create the renderable for this entry.

        Args:
            location: The location to turn into a renderable.

        Returns:
            The entry as a Rich renderable.
        """

        prompt = Table.grid(expand=True)
        prompt.add_column(no_wrap=True, width=1)
        prompt.add_column(no_wrap=True, justify="left", width=3)
        prompt.add_column(
            no_wrap=True,
            justify="left",
            ratio=1,
            style=self._style(self._styles.name, location),
        )
        prompt.add_column(
            no_wrap=True,
            justify="right",
            width=10,
            style=self._style(self._styles.size, location),
        )
        prompt.add_column(
            no_wrap=True,
            justify="right",
            width=20,
            style=self._style(self._styles.time, location),
        )
        prompt.add_column(no_wrap=True, width=1)
        if location.name == "..":
            # Always a directory, and nothing in it worth a size or time; not
            # asked of the OS, which can't answer when the directory shown
            # can't be entered (eg, `chmod 000`)
            prompt.add_row("", DEFAULT_FOLDER_ICON, ".. ", "", "", "")
        else:
            prompt.add_row(
                "",
                Icons.best_for(location),
                self._name(location),
                self._size(location),
                self._mtime(location),
                "",
            )
        return prompt


##############################################################################
class DirectoryNavigation(ReverseHighlightOptionList):
    """A directory navigation widget.

    Provides a single-pane widget that lets the user navigate their way
    through a filesystem, changing in and out of directories, and selecting
    a file.
    """

    BINDINGS = [
        ("backspace", "navigate_up"),
    ]

    COMPONENT_CLASSES: ClassVar[set[str]] = {
        "directory-navigation--hidden",
        "directory-navigation--name",
        "directory-navigation--size",
        "directory-navigation--time",
    }
    """Component styles for the directory navigation widget."""

    DEFAULT_CSS = """
    DirectoryNavigation, DirectoryNavigation:focus {
        border: blank;
    }

    DirectoryNavigation > .directory-navigation--hidden {
        color: $text-muted;
        text-style: italic;
    }

    DirectoryNavigation > .directory-navigation--name {
        /*color: $text;*/
    }

    DirectoryNavigation > .directory-navigation--size {
        color: #888888;
    }

    DirectoryNavigation > .directory-navigation--time {
        color: #888888;
    }

    /* Listed but unselectable entries (files, in a directory picker); matches COL_DIM */
    DirectoryNavigation > .option-list--option-disabled {
        color: #888888;
    }
    """
    """Default styling for the widget."""

    SCANNING_PROMPT: ClassVar[str] = " ..."
    """The placeholder listed while a scan is running (indented to the icon column)."""

    NO_MATCHES_PROMPT: ClassVar[str] = "    No matches"
    """The placeholder listed when the name filter matches nothing (indented to the name column)."""

    @dataclass
    class _BaseMessage(Message):
        """Base class for directory navigation messages."""

        navigation: DirectoryNavigation
        """The directory navigation control sending the message."""

        @property
        def control(self) -> DirectoryNavigation:
            """An alias for `navigation`."""
            return self.navigation

    class Changed(_BaseMessage):
        """Message sent when the current directory has changed."""

    @dataclass
    class _PathMessage(_BaseMessage):
        """Base class for messages relating to a location in the filesystem."""

        path: Path = MakePath.of()
        """The path to the entry that was selected."""

    @dataclass
    class Highlighted(_BaseMessage):
        """Message sent when an entry is highlighted, or no highlight remains."""

        path: Path | None

    class Selected(_PathMessage):
        """Message sent when a file is selected (Enter, or a double click)."""

    class Clicked(_PathMessage):
        """Message sent when a single click on an entry neither selects nor opens it
        (a file, or a directory when a double click is needed to open one)."""

    @dataclass
    class ScanFailed(_BaseMessage):
        """Message sent when a location couldn't be listed (fully): eg, no
        permission, a disconnected network share, or deleted meanwhile.

        Whatever was listed before the error is still shown.
        """

        path: Path
        """The location that was being listed."""

        error: OSError
        """Why the listing failed."""

    _location: var[Path] = var[Path](MakePath.of(".").absolute(), init=False)
    """The current location for the directory."""

    file_filter: var[Filter | None] = var[Filter | None](None)
    """The active file filter."""

    name_filter: var[str] = var("")
    """Only entries whose names contain this (case-insensitively) are listed; `..` always is.

    Reset on every change of location.
    """

    files_selectable: var[bool] = var(True)
    """Can files be highlighted and selected? If not, they're listed dimmed (eg, in a directory picker)."""

    show_hidden: var[bool] = var(False)
    """Should hidden entries be shown?"""

    sort_display: var[bool] = var(True)
    """Should the display be sorted?"""

    def __init__(
        self,
        location: Path | str = ".",
        double_click_directories: bool = True,
        files_selectable: bool = True,
    ) -> None:
        """Initialise the directory navigation widget.

        Args:
            location: The starting location.
            double_click_directories: Double click to open directories.
            files_selectable: Can files be highlighted and selected? If not, they're listed dimmed.
        """
        super().__init__()
        # Set without triggering the watcher, so the first load already applies it
        self.set_reactive(DirectoryNavigation.files_selectable, files_selectable)
        self.location = location
        self._entries: list[DirectoryEntry] = []
        """The entries in the list of directories, from the latest finished scan."""
        self._filtered_entries: list[DirectoryEntry] = []
        """Entries in display order, with the file-type filter already applied."""
        self._scan_generation = 0
        """Bumped by every scan; only the latest scan may publish its results."""
        self._scanning = False
        """Is a scan of the current location still running? The list shows only a placeholder meanwhile."""
        self._double_click_directories = double_click_directories
        """Should the user need to double-click to select a directory with the mouse?"""
        self._open_directory = False
        """Flag to track if a directory should be opened."""
        self._select_file = False
        """Flag to track if a file should be selected (Enter or double click, not a single click)."""

    @property
    def location(self) -> Path:
        """The current location of the navigation widget."""
        return self._location

    @location.setter
    def location(self, new_location: Path | str) -> None:
        # Not resolved: a symlinked directory keeps its path (see `absolute_path`)
        new_location = absolute_path(MakePath.of(new_location).expanduser())
        if self.is_mounted:
            self._location = new_location
        else:
            self._initial_location = new_location

    def on_mount(self) -> None:
        """Populate the widget once the DOM is ready."""
        # Not a plain assignment: the watcher only fires on a change, and the
        # initial location may equal the reactive's default (cwd at import time)
        self.set_reactive(DirectoryNavigation._location, self._initial_location)
        self._watch__location()

    def _settle_highlight(self) -> None:
        """Settle the highlight somewhere useful if it's not anywhere.

        Never on a disabled entry: those can't be highlighted (and
        `validate_highlighted` doesn't skip them by itself). With a name filter,
        on the first match, falling back to `..` if no match can be highlighted.
        """
        if self.highlighted is not None:
            return
        enabled = [index for index, option in enumerate(self.options) if not option.disabled]
        if self.name_filter:
            matches = [index for index in enabled if not self._is_parent_entry(self.options[index])]
            if matches:
                self.highlighted = matches[0]
                return
        self.highlighted = enabled[0] if enabled else None

    @staticmethod
    def _is_parent_entry(option: Option) -> bool:
        return isinstance(option, DirectoryEntry) and option.location.name == ".."

    @property
    def is_scanning(self) -> bool:
        """Is the current location still being scanned (so the list isn't populated yet)?"""
        return self._scanning

    @property
    def is_root(self) -> bool:
        """Are we at the root of the filesystem?"""
        return self._location == MakePath.of(self._location.parent)

    @staticmethod
    def is_hidden(path: Path) -> bool:
        """Does the given path appear to be hidden?

        Args:
            path: The path to test.

        Returns:
            `True` if the path appears to be hidden, `False` if not.

        Note:
            For the moment this simply checks for the 'dot hack'. Eventually
            I'll extend this to detect hidden files in the most appropriate
            way for the current operating system.
        """
        return path.name.startswith(".") and path.name != ".."

    def action_navigate_up(self) -> None:
        """Navigate to the parent location"""
        self._location = self._location.parent

    def _refresh_filtered_entries(self) -> None:
        """Apply the file filter and sort order before interactive name filtering.

        A custom file filter can do I/O; don't call it again on every keystroke.
        """
        file_filter = self.file_filter
        entries = [
            entry for entry in self._entries
            if entry.is_directory or file_filter is None or file_filter(entry.location)
        ]
        if self.sort_display:
            # Directories before files, with the raw name breaking casefold ties
            entries.sort(key=lambda entry: (
                not entry.is_directory,
                entry.location.name.casefold(),
                entry.location.name,
            ))
        self._filtered_entries = entries
        self._repopulate_display()

    @property
    def _styles(self) -> DirectoryEntryStyling:
        """The styles to use for a directory entry."""
        try:
            return DirectoryEntryStyling(
                self.get_component_rich_style("directory-navigation--hidden"),
                self.get_component_rich_style(
                    "directory-navigation--name", partial=True
                ),
                self.get_component_rich_style(
                    "directory-navigation--size", partial=True
                ),
                self.get_component_rich_style(
                    "directory-navigation--time", partial=True
                ),
            )
        except KeyError:
            return DirectoryEntryStyling(Style(), Style(), Style(), Style())

    def _repopulate_display(self) -> None:
        """Repopulate the display of directories.

        While a scan is running the list holds only a disabled placeholder,
        so nothing from the previous location can be highlighted or selected.
        """
        styles = self._styles
        with self.app.batch_update():
            self.clear_options()
            if self._scanning:
                self.add_option(Option(self.SCANNING_PROMPT, disabled=True))
            else:
                if not self.is_root:
                    self.add_option(DirectoryEntry(self._location / "..", styles, is_directory=True))
                needle = self.name_filter.casefold()
                shown = [
                    entry for entry in self._filtered_entries
                    if (self.show_hidden or not self.is_hidden(entry.location))
                    and (not needle or needle in entry.location.name.casefold())
                ]
                self.add_options(shown)
                if needle and not shown:
                    self.add_option(Option(self.NO_MATCHES_PROMPT, disabled=True))
        self._settle_highlight()
        if self.highlighted is None:
            # OptionList only emits a highlight event for a selectable option.
            self.post_message(self.Highlighted(self, None))

    def _scan(self) -> None:
        """Clear the list and start scanning the current location."""
        self._scan_generation += 1
        self._scanning = True
        self._entries = []
        self._filtered_entries = []
        self._repopulate_display()
        self._load(self._location, self.files_selectable, self._scan_generation)

    @work(exclusive=True, thread=True)
    def _load(self, location: Path, files_selectable: bool, generation: int) -> None:
        """Scan `location` off the UI thread, then hand the result to `_publish`.

        Everything the scan needs is passed in and its results are collected
        locally: a superseded scan may still be running (cancellation is only
        checked between entries), and must not touch the widget's state.
        """

        # Because we might end up slicing and dicing the list, and there's
        # little point in reloading the data from the filesystem again if
        # all the user is doing is requesting hidden files be shown/hidden,
        # or the sort order be changed, or something, we're going to keep a
        # parallel copy of *all* possible options for the list and then
        # populate from that.
        entries: list[DirectoryEntry] = []
        error: OSError | None = None
        worker = get_current_worker()
        styles = self._styles
        try:
            for entry in location.iterdir():
                if worker.is_cancelled:
                    return
                if is_dir(entry):
                    entries.append(DirectoryEntry(location / entry.name, styles, is_directory=True))
                elif is_file(entry):
                    entries.append(DirectoryEntry(
                        location / entry.name, styles, is_directory=False, disabled=not files_selectable
                    ))
        except OSError as scan_error:
            # Not just permissions: raised out of a thread worker, any error closes the app
            error = scan_error

        if worker.is_cancelled:
            return
        try:
            self.app.call_from_thread(self._publish, generation, location, entries, error)
        except RuntimeError:
            pass  # The app is exiting

    def _publish(
        self, generation: int, location: Path, entries: list[DirectoryEntry], error: OSError | None
    ) -> None:
        """Show a finished scan's results, unless a newer scan has started since."""
        if generation != self._scan_generation:
            return
        self._scanning = False
        self._entries = entries
        if error is not None:
            self.post_message(self.ScanFailed(self, location, error))
        self._refresh_filtered_entries()

    def _watch__location(self) -> None:
        """Reload the content if the location changes."""
        # A name filter is for the directory it was typed in; reset without its
        # watcher, as the scan repopulates the list anyway
        self.set_reactive(DirectoryNavigation.name_filter, "")
        self.post_message(self.Changed(self))
        self._scan()

    def _watch_show_hidden(self) -> None:
        """Refresh the display if the show-hidden flag has changed."""
        self._repopulate_display()

    def _watch_files_selectable(self) -> None:
        """Reload the content if the files-selectable flag has changed."""
        self._scan()

    def _watch_sort_display(self) -> None:
        """Refresh the display if the sort option has been changed."""
        self._refresh_filtered_entries()

    def _watch_file_filter(self) -> None:
        """Refresh the display when the file filter has been changed."""
        self._refresh_filtered_entries()

    def _watch_name_filter(self) -> None:
        """Refresh the display when the name filter has been changed."""
        self._repopulate_display()

    def toggle_hidden(self) -> None:
        """Toggle the display of hidden filesystem entries."""
        self.show_hidden = not self.show_hidden

    def _on_option_list_option_highlighted(
        self, event: OptionList.OptionHighlighted
    ) -> None:
        """Handle an entry in the list being highlighted.

        Args:
            event: The event to handle.
        """
        event.stop()
        # Not the scanning placeholder (disabled, so it shouldn't get here anyway)
        if isinstance(event.option, DirectoryEntry):
            self.post_message(self.Highlighted(self, event.option.location))

    def on_click(self, event: events.Click) -> None:
        # Don't open directories if a double click is required, but there is no double click.
        self._open_directory = not (self._double_click_directories and event.chain != 2)
        # A single click on a file only highlights it
        self._select_file = event.chain == 2

    def on_key(self, event: events.Key) -> None:
        self._open_directory = True
        self._select_file = True

    def _on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Handle an entry in the list being selected.

        Args:
            event: The event to handle.
        """
        event.stop()
        if not isinstance(event.option, DirectoryEntry):
            return  # The scanning placeholder
        # If the user has selected a directory (".." always is, even where it
        # can't be checked: from a directory that can't be entered)...
        if event.option.location.name == ".." or is_dir(event.option.location):
            if self._open_directory:
                # ...we do navigation and don't post anything from here.
                # (".." included: the setter removes it as text, not following links)
                self.location = event.option.location
            else:
                self.post_message(self.Clicked(self, event.option.location))
        elif self._select_file:
            # If it's not a directory it should be a file; that should be a
            # selection event.
            self.post_message(self.Selected(self, event.option.location))
        else:
            self.post_message(self.Clicked(self, event.option.location))


### directory_navigation.py ends here
