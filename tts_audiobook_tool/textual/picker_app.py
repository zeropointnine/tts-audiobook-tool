from pathlib import Path
from typing import ClassVar

from textual.app import App
from textual.binding import Binding, BindingType

from tts_audiobook_tool import ask
from tts_audiobook_tool.app_support import path_norm
from tts_audiobook_tool.constants import COL_DEFAULT, COL_DIM_ITALICS
from tts_audiobook_tool.textual.fspicker import PickerScreen
from tts_audiobook_tool.util import printt


class PickerApp(App[str]):
    """Full-screen host for one picker screen. Exits with the chosen path, or "" if cancelled."""

    # Textual's default Ctrl+P command-palette overlay is not wanted here.
    ENABLE_COMMAND_PALETTE: ClassVar[bool] = False

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+q", "ignore_ctrl_q", show=False, priority=True),
    ]

    def __init__(self, picker: PickerScreen) -> None:
        super().__init__()
        self.theme = "ansi-dark"
        self._picker = picker

    def on_mount(self) -> None:
        self.push_screen(self._picker, callback=self._on_dismiss)

    def _on_dismiss(self, path: Path | None) -> None:
        self.exit(str(path) if path else "")

    def action_ignore_ctrl_q(self) -> None:
        """Override Textual's built-in Ctrl+Q quit binding."""


def run_picker(picker: PickerScreen) -> str:
    """
    Runs the picker full-screen, in the manner of `ask.ask_file_path()` / `ask.ask_dir_path()`:
    prints a line naming the picker beforehand and echoes the chosen path afterward,
    so the terminal history reads the same as with the other path prompts.
    Returns the normalized path, or "" on cancel or error.
    """
    kind = "Directory picker" if picker.spec.picks_directories else "File picker"
    printt(f"{COL_DIM_ITALICS}{kind}: {COL_DEFAULT}{picker.dialog_title.rstrip().rstrip(':')}")

    app = PickerApp(picker)
    try:
        path = app.run(inline=False)
    except Exception as exception:
        ask.ask_error(f"{type(exception).__name__}: {exception}")
        return ""
    if app._exception is not None:
        ask.ask_error(f"{type(app._exception).__name__}: {app._exception}")
        return ""

    if not path:
        return ""
    path = path_norm.normalize_native_path(path)
    printt(path)
    printt()
    return path
