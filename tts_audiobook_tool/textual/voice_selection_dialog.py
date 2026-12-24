from collections.abc import Sequence
from typing import ClassVar

from rich.cells import cell_len
from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import OptionList, Static
from textual.widgets.option_list import Option

from tts_audiobook_tool.constants import COL_ACCENT, COL_DEFAULT
from tts_audiobook_tool.textual.multi_select_dialog import (
    DIALOG_CHROME_HEIGHT,
    MultiSelectDialog,
)

HEADING = "Select lines by voice"


class VoiceSelectionDialog(ModalScreen[int | None]):
    """Select one voice, by highlight and Enter/Space, to select its lines.

    Subdialog of MultiSelectDialog's collapsed "Select by voice" item.
    Mirrors CutPointSelectionDialog: an OptionList with arrow-key
    navigation and no number-key hotkeys. Dismisses with the chosen
    zero-based voice index, or None when cancelled.
    """

    AUTO_FOCUS = "#multi-select-list"
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "cancel", show=False),
        Binding("space", "select_highlighted", show=False),
    ]
    # Keep the parent chooser's dimensions, spacing and list styling.
    CSS = MultiSelectDialog.CSS.replace("MultiSelectDialog", "VoiceSelectionDialog")

    def __init__(
        self,
        voice_line_counts: Sequence[int],
        voice_names: Sequence[str],
        *,
        visible_voice_line_counts: Sequence[int] | None = None,
    ) -> None:
        """visible_voice_line_counts, when given (host list is filtered),
        shows "(visible/total lines)" instead of "(total lines)"."""
        super().__init__()
        self.heading = HEADING
        self.voice_line_counts = list(voice_line_counts)
        self.voice_names = list(voice_names)
        self.visible_voice_line_counts = (
            list(visible_voice_line_counts)
            if visible_voice_line_counts is not None
            else None
        )
        self.labels: list[Text] = []
        for voice_index, count in enumerate(self.voice_line_counts):
            name = (
                self.voice_names[voice_index].strip()
                if voice_index < len(self.voice_names)
                else ""
            )
            name_text = f" {name}" if name else ""
            visible_count = (
                self.visible_voice_line_counts[voice_index]
                if self.visible_voice_line_counts is not None
                else None
            )
            self.labels.append(
                Text.from_ansi(
                    f"{COL_DEFAULT}Voice {voice_index + 1}{name_text} "
                    f"{MultiSelectDialog.line_count_text(count, visible_count)}"
                )
            )

    def compose(self) -> ComposeResult:
        yield Vertical(
            Static(
                Text.from_ansi(f"{COL_ACCENT}{HEADING}\n"),
                id="multi-select-title",
                markup=False,
            ),
            OptionList(
                *(Option(label) for label in self.labels),
                id="multi-select-list",
                compact=True,
            ),
            id="multi-select-dialog",
        )

    def on_mount(self) -> None:
        # Border and horizontal padding consume six cells; allow a scrollbar.
        self.query_one("#multi-select-dialog", Vertical).styles.width = max(
            62, *(cell_len(label.plain) + 7 for label in [Text(HEADING), *self.labels])
        )
        self.query_one("#multi-select-dialog", Vertical).styles.max_width = "100%"
        self.fit_list_height()
        self.query_one("#multi-select-list", OptionList).highlighted = 0

    def on_resize(self, _event: events.Resize) -> None:
        self.fit_list_height()

    def fit_list_height(self) -> None:
        self.query_one("#multi-select-list", OptionList).styles.max_height = max(
            1, self.size.height - DIALOG_CHROME_HEIGHT
        )

    def choose(self, option_index: int | None) -> None:
        if option_index is not None and 0 <= option_index < len(self.voice_line_counts):
            self.dismiss(option_index)

    def on_option_list_option_highlighted(
        self, event: OptionList.OptionHighlighted
    ) -> None:
        event.stop()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.choose(event.option_index)

    def action_select_highlighted(self) -> None:
        self.choose(self.query_one("#multi-select-list", OptionList).highlighted)

    def action_cancel(self) -> None:
        self.dismiss(None)

    def on_click(self, event: events.Click) -> None:
        dialog = self.query_one("#multi-select-dialog", Vertical)
        if event.widget is None or (
            event.widget is not dialog and dialog not in event.widget.ancestors
        ):
            self.dismiss(None)
