"""A widget for showing what the select button would pick."""

from __future__ import annotations

from pathlib import Path

from rich.cells import cell_len
from rich.text import Text
from textual.reactive import reactive
from textual.widget import Widget


def truncate_start(text: str, width: int) -> str:
    """`text`, cut from the start (with a leading "…") to fit `width` cells.

    For paths, whose end is the informative part.
    """
    if cell_len(text) <= width:
        return text
    if width <= 0:
        return ""
    kept = ""
    for char in reversed(text):
        if cell_len(kept) + cell_len(char) > width - 1:
            break
        kept = char + kept
    return "…" + kept


class SelectTarget(Widget):
    """One line naming the path the select button would pick (blank for none)."""

    DEFAULT_CSS = """
    SelectTarget {
        width: 100%;
        height: 1;
        padding: 0 1;
        color: #888888;  /* COL_DIM */
    }
    """

    PREFIX = "Selects: "

    target: reactive[Path | None] = reactive(None)
    """What the select button would pick, or `None` if it would show an error instead."""

    def render(self) -> Text:
        if self.target is None:
            return Text("")
        width = self.content_size.width - cell_len(self.PREFIX)
        return Text(self.PREFIX + truncate_start(str(self.target), width), no_wrap=True)
