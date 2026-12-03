"""The small dialog that asks for a new directory's name, and creates it."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import ClassVar

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, Static


class NewDirectoryDialog(ModalScreen[Path | None]):
    """Asks for a directory name and creates it. Dismisses with the new directory, or `None` if cancelled.

    Enter on blank (or whitespace-only) input does nothing; otherwise the
    trimmed name goes to `create`. Its error, if any, shows below the input,
    and the dialog stays open; any edit clears it.
    """

    AUTO_FOCUS = "#new-directory-name"

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "cancel", show=False),
    ]

    DEFAULT_CSS = """
    NewDirectoryDialog {
        align: center middle;
        background: transparent;

        #new-directory-dialog {
            width: 72;
            max-width: 100%;
            height: auto;
            padding: 0 1;
            border: round #888888;
            background: $panel;
        }
        /* COL_ACCENT title, COL_DIM location */
        #new-directory-title {
            color: #ffaa44;
        }
        #new-directory-location {
            color: #888888;
            text-wrap: nowrap;
            text-overflow: ellipsis;
        }
        #new-directory-name {
            margin-top: 1;
            border: tall #ffaa44;
        }
        /* COL_ERROR. Always one row (blank when there's no error), so showing
           one never changes the layout */
        #new-directory-error {
            height: 1;
            color: #ff0000;
            text-wrap: nowrap;
            text-overflow: ellipsis;
        }
    }
    """

    def __init__(self, location: Path, create: Callable[[str], Path | str]) -> None:
        """
        Args:
            location: The directory the new one goes in (shown, not used).
            create: Creates the named directory: returns it, or an error message.
        """
        super().__init__()
        self._location = location
        self._create = create

    def compose(self) -> ComposeResult:
        with Vertical(id="new-directory-dialog"):
            yield Static("Enter directory name", id="new-directory-title", markup=False)
            yield Static(f"In {self._location}", id="new-directory-location", markup=False)
            yield Input(id="new-directory-name")
            yield Static(id="new-directory-error", markup=False)

    def set_error(self, message: str = "") -> None:
        """Show an error below the input (or clear it, with no message)."""
        self.query_one("#new-directory-error", Static).update(message)

    @on(Input.Changed, "#new-directory-name")
    def _clear_error(self) -> None:
        self.set_error()

    @on(Input.Submitted, "#new-directory-name")
    def _submit(self, event: Input.Submitted) -> None:
        event.stop()
        name = event.value.strip()
        if not name:
            return
        result = self._create(name)
        if isinstance(result, str):
            self.set_error(result)
        else:
            self.dismiss(result)

    def action_cancel(self) -> None:
        self.dismiss(None)
