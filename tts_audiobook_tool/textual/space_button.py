"""A `Button` that Space activates as well as Enter."""

from typing import ClassVar

from textual.binding import Binding, BindingType
from textual.widgets import Button


class SpaceButton(Button):
    """A `Button` focused by Space as well as Enter.

    Textual's `Button` binds only Enter; its other choice widgets (`Select`,
    `Switch`, `RadioSet`) bind Space too. Textual merges `BINDINGS` across the
    class MRO, so this adds Space without losing Enter, and `Button`'s CSS
    type selectors still style instances.
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("space", "press", "Press button", show=False),
    ]