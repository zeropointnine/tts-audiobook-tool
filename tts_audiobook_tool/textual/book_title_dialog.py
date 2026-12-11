from typing import ClassVar

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, Static

from tts_audiobook_tool.constants import COL_ACCENT, COL_DIM


class BookTitleDialog(ModalScreen[str | None]):
    """Edit the book title.

    Enter returns the stripped value, or "" for /clear. Escape, a backdrop
    click, or submitting empty input returns None.
    """

    AUTO_FOCUS = "#book-title-input"
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "cancel", "Cancel", show=False),
    ]

    CSS = """
    BookTitleDialog {
        align: center middle;
        background: transparent;
    }

    #book-title-dialog {
        width: 72;
        height: auto;
        padding: 1 2;
        border: round #888888;
        background: ansi_default;
    }

    #book-title-heading {
        height: 4;
    }
    """

    def __init__(self, title: str) -> None:
        super().__init__()
        self.initial_title = title

    def compose(self) -> ComposeResult:
        yield Vertical(
            Static(
                Text.from_ansi(
                    f"{COL_ACCENT}Book title\n"
                    f"{COL_DIM}This value is used in the optional browser player\n"
                    f'{COL_DIM}(Enter "/clear" to clear title)'
                ),
                id="book-title-heading",
                markup=False,
            ),
            Input(
                self.initial_title,
                id="book-title-input",
                compact=True,
                select_on_focus=False,
            ),
            id="book-title-dialog",
        )

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "book-title-input":
            return
        event.stop()
        value = event.value.strip()
        if not value:
            # Empty input: same as cancel
            self.dismiss(None)
            return
        self.dismiss("" if value == "/clear" else value)

    def action_cancel(self) -> None:
        self.dismiss(None)

    def on_click(self, event: events.Click) -> None:
        """Cancel only when the modal backdrop, rather than the dialog, is clicked."""
        dialog = self.query_one("#book-title-dialog", Vertical)
        clicked_widget = event.widget
        if clicked_widget is None or (
            clicked_widget is not dialog and dialog not in clicked_widget.ancestors
        ):
            self.dismiss(None)
