"""An option list whose focused highlight is reverse video of the terminal's default colors."""

from __future__ import annotations

from typing import Final

from rich.segment import Segment
from rich.style import Style
from textual.strip import Strip
from textual.widgets import OptionList


class ReverseHighlightOptionList(OptionList):
    """An `OptionList` that shows its focused highlighted option in reverse video
    of the terminal's default colors (the app's usual list highlight), instead of
    the theme's block cursor colors. Unfocused, the highlight is not shown.
    """

    DEFAULT_CSS = """
    /* Reversed in `render_line`, since Textual drops `reverse` from option styles */
    ReverseHighlightOptionList:focus > .option-list--option-highlighted {
        color: ansi_default;
        background: ansi_default;
        text-style: bold;
    }
    """

    _HIGHLIGHTED_ROW: Final[Style] = Style(color="default", bgcolor="default", reverse=True)
    """Applied over the focused highlighted option. Any colors set within the
    option's prompt (eg, dimmed columns) are reset, since reversed they would
    become cell backgrounds."""

    def render_line(self, y: int) -> Strip:
        """Render a line, showing the focused highlighted option in reverse video."""
        strip = super().render_line(y)
        if not self.has_focus or self.highlighted is None:
            return strip
        try:
            option_index, _line_offset = self._lines[self.scroll_offset.y + y]
        except IndexError:
            return strip
        if option_index != self.highlighted:
            return strip
        return Strip(
            Segment.apply_style(strip, post_style=self._HIGHLIGHTED_ROW),
            strip.cell_length,
        )
