import os
from pathlib import Path

from tts_audiobook_tool import ask, text_util
from tts_audiobook_tool.app_types import SegmentationStrategy
from tts_audiobook_tool.app_types.phrase import PhraseGroup
from tts_audiobook_tool.constants import *
from tts_audiobook_tool.prefs import Prefs
from tts_audiobook_tool.text_ops.phrase_grouper import PhraseGrouper
from tts_audiobook_tool.textual.text_input_app import run_text_input_app
from tts_audiobook_tool.util import *


def get_from_text_file(
        max_words: int,
        segmentation_strategy: SegmentationStrategy,
        pysbd_language: str,
        prefs: Prefs,
        dialog_segmentation: bool = False,
) -> tuple[list[PhraseGroup], str, str]:
    """
    Ask the user for a text file path and return phrase groups plus raw text.

    Side effects:
        Shows feedback if no text segments are returned.
        Remembers the selected path’s parent directory, even if import fails.
    """
    if prefs.last_text_dir and Path(prefs.last_text_dir).is_dir():
        initial_dir = prefs.last_text_dir
    else:
        initial_dir = ""

    # Import locally because TextMenu uses this helper.
    from tts_audiobook_tool.menus.text_menu import ImportFileType, TextMenu

    path = TextMenu.ask_import_file_path(
        ImportFileType.TEXT,
        "Enter text file path: ",
        "Select text file",
        initialdir=initial_dir,
        dialog_type=prefs.file_dialog_type,
    )
    if not path:
        return [], "", ""
    prefs.remember_picker_directory("last_text_dir", Path(path).parent)

    if not os.path.exists(path):
        ask.ask_error("No such file")
        return [], "", ""
    if not os.path.isfile(path):
        # Eg, a FIFO (opening it blocks until a writer appears) or /dev/zero (reading never ends)
        ask.ask_error("Not a regular file")
        return [], "", ""

    try:
        with open(path, "r", encoding="utf-8") as file:
            raw_text = file.read()
    except Exception as e:
        ask.ask_error(f"Error: {e}")
        return [], "", ""

    link = text_util.make_terminal_hyperlink(path, path, is_file=True)
    printt(f"{COL_DIM_ITALICS}Importing {link} ...")
    printt()
    phrase_groups = PhraseGrouper.text_to_groups(
        raw_text,
        pysbd_lang=pysbd_language,
        max_words=max_words,
        strategy=segmentation_strategy,
        dialog_segmentation=dialog_segmentation,
    )

    if not phrase_groups:
        ask.ask_enter_to_continue("No text segments.")
        return [], raw_text, ""

    title = os.path.splitext(os.path.basename(path))[0]
    return phrase_groups, raw_text, title


def get_from_std_in(
        max_words: int,
        segmentation_strategy: SegmentationStrategy,
        pysbd_language: str,
        dialog_segmentation: bool = False,
) -> tuple[list[PhraseGroup], str]:
    """
    Ask the user to input or paste text and return phrase groups plus raw text.
    """
    raw_text = run_text_input_app()
    if not raw_text:
        return [], ""

    phrase_groups = PhraseGrouper.text_to_groups(
        raw_text,
        pysbd_lang=pysbd_language,
        max_words=max_words,
        strategy=segmentation_strategy,
        dialog_segmentation=dialog_segmentation,
    )

    if not phrase_groups:
        ask.ask_enter_to_continue("No text segments.")
        return [], raw_text

    return phrase_groups, raw_text
