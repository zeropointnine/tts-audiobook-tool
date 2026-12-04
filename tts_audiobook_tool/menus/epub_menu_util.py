from dataclasses import dataclass
import os
from pathlib import Path

from tts_audiobook_tool import ask, text_util
from tts_audiobook_tool.app_types import SegmentationStrategy
from tts_audiobook_tool.prefs import Prefs
from tts_audiobook_tool.text_ops.epub_extractor import EpubExtractor, EpubImportResult
from tts_audiobook_tool.util import *


@dataclass
class EpubPromptMessages:
    console_message: str
    dialog_title: str


class EpubMenuUtil:

    DEFAULT_PROMPT_MESSAGES = EpubPromptMessages(
        console_message="Enter EPUB file path: ",
        dialog_title="Select EPUB file",
    )

    @staticmethod
    def ask_epub_path(
            prefs: Prefs,
            prompt_messages: EpubPromptMessages | None = None,
    ) -> str:
        prompt_messages = prompt_messages or EpubMenuUtil.DEFAULT_PROMPT_MESSAGES
        if prefs.last_text_dir and Path(prefs.last_text_dir).is_dir():
            initial_dir = prefs.last_text_dir
        else:
            initial_dir = ""
        # Import locally because TextMenu uses EpubMenuUtil.
        from tts_audiobook_tool.menus.text_menu import ImportFileType, TextMenu

        path = TextMenu.ask_import_file_path(
            ImportFileType.EPUB,
            prompt_messages.console_message,
            prompt_messages.dialog_title,
            initialdir=initial_dir,
            dialog_type=prefs.file_dialog_type,
        )
        if not path:
            return ""
        prefs.remember_picker_directory("last_text_dir", Path(path).parent)

        if not os.path.exists(path):
            ask.ask_error("No such file")
            return ""
        if not os.path.isfile(path):
            # Eg, a FIFO, whose open blocks until a writer appears
            ask.ask_error("Not a regular file")
            return ""
        if os.path.splitext(path)[1].lower() != ".epub":
            ask.ask_error("Must select an .epub file")
            return ""
        return path

    @staticmethod
    def import_epub(
            epub_path: str,
            max_words: int,
            segmentation_strategy: SegmentationStrategy,
            language_code: str,
            dialog_segmentation: bool = False,
    ) -> EpubImportResult | None:
        """
        Returns successful import result
        Else prints, prompts, and returns None
        """
        result = None
        try:
            print(f"{COL_DIM_ITALICS}Importing epub file... ", end="", flush=True)
            result = EpubExtractor.import_epub(
                epub_path=epub_path,
                max_words=max_words,
                segmentation_strategy=segmentation_strategy,
                language_code=language_code,
                dialog_segmentation=dialog_segmentation,
            )
            print(f"\r{Ansi.ERASE_REST_OF_LINE}", end="", flush=True)
        except ImportError as e:
            print(f"\r{Ansi.ERASE_REST_OF_LINE}", end="", flush=True)
            ask.ask_error(str(e))
        except Exception as e:
            print(f"\r{Ansi.ERASE_REST_OF_LINE}", end="", flush=True)
            ask.ask_error(f"Error importing EPUB: {e}")
        return result

    @staticmethod
    def print_import_info(epub_import_result: EpubImportResult) -> None:
        printt(f"{COL_ACCENT}EPUB import info:{COL_DEFAULT}")
        for warning in epub_import_result.significant_warnings:
            if warning.startswith(("Skipped EPUB section:", "Omitted empty EPUB navigation section")):
                # Replace the extractor's styling only in the import report.
                label, separator, detail = text_util.strip_ansi_codes(warning).partition(": ")
                if separator:
                    printt(make_label_value_string(f"- {label}", detail, is_accent=False))
                    continue
            printt(f"- {warning}")
        num_sections = len(epub_import_result.chapters)
        noun = make_noun("EPUB section", "EPUB sections", num_sections)
        printt(make_label_value_string("- Imported", f"{num_sections} {noun}", is_accent=False))
        printt()

    @staticmethod
    def make_text_file_path(epub_path: str) -> str:
        return make_unique_file_path(str(Path(epub_path).with_suffix(".txt")))

    @staticmethod
    def save_text_file(text: str, file_path: str) -> str:
        try:
            with open(file_path, "w", encoding="utf-8") as file:
                file.write(text)
        except Exception as e:
            return f"Error writing text file: {e}"
        return ""

    @staticmethod
    def print_text_file_created(file_path: str) -> None:
        link = text_util.make_terminal_hyperlink(file_path, file_path, is_file=True)
        printt(f"Text file created at {link}")
        printt()
