import os

import pytest

from tts_audiobook_tool import ask_phrase_groups
from tts_audiobook_tool.app_types import SegmentationStrategy
from tts_audiobook_tool.prefs import Prefs


def test_get_from_std_in_segments_text_from_textual_app(monkeypatch) -> None:
    phrase_groups = [object()]
    calls: list[tuple[str, dict[str, object]]] = []

    monkeypatch.setattr(
        ask_phrase_groups, "run_text_input_app", lambda: "First\nSecond"
    )

    def text_to_groups(raw_text: str, **kwargs):
        calls.append((raw_text, kwargs))
        return phrase_groups

    monkeypatch.setattr(
        ask_phrase_groups.PhraseGrouper, "text_to_groups", text_to_groups
    )

    result = ask_phrase_groups.get_from_std_in(
        42,
        SegmentationStrategy.SENTENCE,
        pysbd_language="en",
        dialog_segmentation=True,
    )

    assert result == (phrase_groups, "First\nSecond")
    assert calls == [
        (
            "First\nSecond",
            {
                "pysbd_lang": "en",
                "max_words": 42,
                "strategy": SegmentationStrategy.SENTENCE,
                "dialog_segmentation": True,
            },
        )
    ]


def test_get_from_std_in_returns_empty_without_segmenting(monkeypatch) -> None:
    segmentation_calls: list[object] = []
    monkeypatch.setattr(ask_phrase_groups, "run_text_input_app", lambda: "")
    monkeypatch.setattr(
        ask_phrase_groups.PhraseGrouper,
        "text_to_groups",
        lambda *args, **kwargs: segmentation_calls.append((args, kwargs)),
    )

    assert ask_phrase_groups.get_from_std_in(
        42,
        SegmentationStrategy.SENTENCE,
        pysbd_language="en",
    ) == ([], "")
    assert segmentation_calls == []


@pytest.mark.parametrize("selection", ["", "missing.txt"])
def test_get_from_text_file_remembers_explicit_path_before_validation(tmp_path, monkeypatch, selection):
    # A missing file is rejected, but the directory is already remembered when the error is shown.
    previous = tmp_path / "old-directory"
    previous.mkdir()
    prefs = Prefs(last_text_dir=str(previous))

    def choose_path(*args, initialdir, **kwargs):
        assert initialdir == str(previous)
        return str(tmp_path / selection) if selection else ""

    errors: list[str] = []

    def show_error(message: str):
        assert prefs.last_text_dir == str(tmp_path)
        errors.append(message)

    monkeypatch.setattr("tts_audiobook_tool.menus.text_menu.TextMenu.ask_import_file_path", choose_path)
    monkeypatch.setattr(ask_phrase_groups.ask, "ask_error", show_error)

    assert ask_phrase_groups.get_from_text_file(42, SegmentationStrategy.SENTENCE, "en", prefs) == ([], "", "")
    assert prefs.last_text_dir == str(tmp_path if selection else previous)
    assert bool(errors) == bool(selection)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
def test_get_from_text_file_rejects_fifo_without_opening_it(tmp_path, monkeypatch) -> None:
    # A typed (or console-entered) FIFO exists but isn't a file; opening one
    # with no writer would block the import indefinitely
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    errors: list[str] = []
    monkeypatch.setattr(
        "tts_audiobook_tool.menus.text_menu.TextMenu.ask_import_file_path",
        staticmethod(lambda *args, **kwargs: str(fifo)),
    )
    monkeypatch.setattr(ask_phrase_groups.ask, "ask_error", errors.append)

    result = ask_phrase_groups.get_from_text_file(
        42, SegmentationStrategy.SENTENCE, pysbd_language="en", prefs=Prefs(),
    )

    assert result == ([], "", "")
    assert errors == ["Not a regular file"]
