import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tts_audiobook_tool import ask


@pytest.mark.parametrize(
    ("helper", "dialog_method", "fallback_kwargs"),
    [
        (ask.ask_file_path, "askopenfilename", {"prefill": ""}),
        (ask.ask_dir_path, "askdirectory", {}),
    ],
)
def test_unavailable_gui_preserves_console_prompt(
    monkeypatch, helper, dialog_method, fallback_kwargs
):
    # A failing GUI still routes the original console instructions to path input.
    dialog = Mock(side_effect=RuntimeError("GUI unavailable"))
    monkeypatch.setitem(
        sys.modules, "tkinter",
        SimpleNamespace(filedialog=SimpleNamespace(**{dialog_method: dialog})),
    )
    monkeypatch.setattr(ask, "printt", Mock())
    fallback = Mock(return_value="")
    monkeypatch.setattr(ask, "ask_path_input", fallback)

    assert helper("Enter a path:", "Choose a source") == ""

    fallback.assert_called_once_with("Enter a path:", **fallback_kwargs)
