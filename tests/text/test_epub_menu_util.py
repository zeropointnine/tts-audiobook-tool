import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

from tts_audiobook_tool.app_types import SegmentationStrategy
from tts_audiobook_tool.app_types.phrase import Phrase, PhraseGroup, Reason
from tts_audiobook_tool.constants import COL_ACCENT, COL_DEFAULT, COL_DIM
from tts_audiobook_tool.menus.epub_menu_util import EpubMenuUtil
from tts_audiobook_tool.prefs import PREFS_FILE_NAME, Prefs
from tts_audiobook_tool.text_ops.epub_extractor import EpubImportResult, EpubTextChapter


class TestEpubMenuUtil(unittest.TestCase):

    def test_ask_epub_path_accepts_epub_and_updates_last_text_dir(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            epub_path = os.path.join(temp_dir, "book.epub")
            with open(epub_path, "w", encoding="utf-8") as file:
                file.write("stub")
            prefs = Prefs()

            with patch("tts_audiobook_tool.menus.text_menu.TextMenu.ask_import_file_path", return_value=epub_path):
                path = EpubMenuUtil.ask_epub_path(prefs)

            self.assertEqual(path, epub_path)
            self.assertEqual(prefs.last_text_dir, temp_dir)

    def test_ask_epub_path_rejects_missing_file(self):
        prefs = Prefs()

        with patch("tts_audiobook_tool.menus.text_menu.TextMenu.ask_import_file_path", return_value="/missing/book.epub"), \
                patch("tts_audiobook_tool.ask.ask_error") as ask_error:
            path = EpubMenuUtil.ask_epub_path(prefs)

        self.assertEqual(path, "")
        ask_error.assert_called_once_with("No such file")

    @unittest.skipUnless(hasattr(os, "mkfifo"), "needs FIFOs")
    def test_ask_epub_path_rejects_fifo(self):
        # Exists but isn't a file: reading a FIFO with no writer would block the import
        with tempfile.TemporaryDirectory() as temp_dir:
            fifo_path = os.path.join(temp_dir, "book.epub")
            os.mkfifo(fifo_path)
            prefs = Prefs()

            with patch("tts_audiobook_tool.menus.text_menu.TextMenu.ask_import_file_path", return_value=fifo_path), \
                    patch("tts_audiobook_tool.ask.ask_error") as ask_error:
                path = EpubMenuUtil.ask_epub_path(prefs)

        self.assertEqual(path, "")
        ask_error.assert_called_once_with("Not a regular file")

    def test_ask_epub_path_remembers_directory_of_rejected_non_epub_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            text_path = os.path.join(temp_dir, "book.txt")
            with open(text_path, "w", encoding="utf-8") as file:
                file.write("stub")
            prefs = Prefs()

            def show_error(_message):
                self.assertEqual(prefs.last_text_dir, temp_dir)

            with patch("tts_audiobook_tool.menus.text_menu.TextMenu.ask_import_file_path", return_value=text_path), \
                    patch("tts_audiobook_tool.ask.ask_error", side_effect=show_error) as ask_error:
                path = EpubMenuUtil.ask_epub_path(prefs)

        self.assertEqual(path, "")
        ask_error.assert_called_once_with("Must select an .epub file")

    def test_ask_epub_path_cancel_keeps_last_text_dir(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            prefs = Prefs(last_text_dir=temp_dir)
            with patch("tts_audiobook_tool.menus.text_menu.TextMenu.ask_import_file_path", return_value=""), \
                    patch.object(prefs, "save") as save:
                self.assertEqual(EpubMenuUtil.ask_epub_path(prefs), "")

            save.assert_not_called()
            self.assertEqual(prefs.last_text_dir, temp_dir)

    def test_import_epub_returns_result(self):
        expected = EpubImportResult(
            phrase_groups=[PhraseGroup([Phrase("Text.", Reason.SENTENCE)])],
            raw_text="Text.",
            section_start_indices=[],
            chapters=[EpubTextChapter("Chapter", "chapter.xhtml", "Text.")],
        )

        with patch("tts_audiobook_tool.text_ops.epub_extractor.EpubExtractor.import_epub", return_value=expected):
            result = EpubMenuUtil.import_epub(
                epub_path="book.epub",
                max_words=40,
                segmentation_strategy=SegmentationStrategy.SENTENCE_PLUS,
                language_code="en",
            )

        self.assertIs(result, expected)

    def test_print_import_info_styles_section_warnings_and_shortens_count(self):
        # The report replaces the extractor's dim details with dim labels instead.
        result = EpubImportResult(
            phrase_groups=[],
            raw_text="",
            section_start_indices=[],
            chapters=[EpubTextChapter("Chapter", "chapter.xhtml", "Text.")] * 8,
            significant_warnings=[
                f"Skipped EPUB section: {COL_DIM}Text/copyright.xhtml (metadata): Copyright…{COL_DEFAULT}",
                f"Omitted empty EPUB navigation section before {COL_DIM}Text/title.xhtml: Insert{COL_DEFAULT}",
                "Unrelated warning: kept as-is",
            ],
        )

        with patch("tts_audiobook_tool.menus.epub_menu_util.printt") as printt:
            EpubMenuUtil.print_import_info(result)

        self.assertEqual(printt.call_args_list, [
            call(f"{COL_ACCENT}EPUB import info:{COL_DEFAULT}"),
            call(f"{COL_DIM}- Skipped EPUB section:{COL_DEFAULT} Text/copyright.xhtml (metadata): Copyright…"),
            call(f"{COL_DIM}- Omitted empty EPUB navigation section before Text/title.xhtml:{COL_DEFAULT} Insert"),
            call("- Unrelated warning: kept as-is"),
            call(f"{COL_DIM}- Imported:{COL_DEFAULT} 8 EPUB sections"),
            call(),
        ])

    def test_import_epub_reports_import_error(self):
        with patch("tts_audiobook_tool.text_ops.epub_extractor.EpubExtractor.import_epub", side_effect=ImportError("missing dep")), \
                patch("tts_audiobook_tool.ask.ask_error") as ask_error:
            result = EpubMenuUtil.import_epub(
                epub_path="book.epub",
                max_words=40,
                segmentation_strategy=SegmentationStrategy.SENTENCE_PLUS,
                language_code="en",
            )

        self.assertIsNone(result)
        ask_error.assert_called_once_with("missing dep")

    def test_import_epub_reports_generic_error(self):
        with patch("tts_audiobook_tool.text_ops.epub_extractor.EpubExtractor.import_epub", side_effect=ValueError("bad epub")), \
                patch("tts_audiobook_tool.ask.ask_error") as ask_error:
            result = EpubMenuUtil.import_epub(
                epub_path="book.epub",
                max_words=40,
                segmentation_strategy=SegmentationStrategy.SENTENCE_PLUS,
                language_code="en",
            )

        self.assertIsNone(result)
        ask_error.assert_called_once_with("Error importing EPUB: bad epub")

    def test_ask_epub_path_save_never_touches_real_user_prefs_file(self):
        # Regression: ask_epub_path() used to save a default Prefs() to the real user
        # prefs file in the home directory, resetting user preferences. Verify that a
        # save from this flow never creates or modifies the real user prefs file and
        # that the prefs path is isolated to a test temp directory (conftest fixture).
        from tts_audiobook_tool.app_support import app_paths

        with tempfile.TemporaryDirectory() as temp_dir:
            epub_path = os.path.join(temp_dir, "book.epub")
            with open(epub_path, "w", encoding="utf-8") as file:
                file.write("stub")
            prefs = Prefs()

            # The prefs path must be isolated away from the home directory
            prefs_path = Path(Prefs.get_file_path())
            self.assertFalse(
                prefs_path.is_relative_to(Path.home()),
                "prefs path is not isolated from the home directory; "
                "the conftest app-user-dir fixture may not be in effect",
            )

            # Snapshot the real (home-directory) prefs file, if present
            real_prefs_file = Path.home() / app_paths.APP_USER_SUBDIR / PREFS_FILE_NAME
            real_existed = real_prefs_file.exists()
            real_content = real_prefs_file.read_text(encoding="utf-8") if real_existed else None

            with patch("tts_audiobook_tool.menus.text_menu.TextMenu.ask_import_file_path", return_value=epub_path):
                EpubMenuUtil.ask_epub_path(prefs)

            # Real user prefs file must be untouched
            self.assertEqual(real_prefs_file.exists(), real_existed)
            if real_existed:
                self.assertEqual(real_prefs_file.read_text(encoding="utf-8"), real_content)

            # The save must have landed in the isolated directory
            self.assertTrue(prefs_path.exists())
            payload = json.loads(prefs_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["last_text_dir"], temp_dir)

    def test_make_text_file_path_uses_unique_incrementing_path_next_to_epub(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            epub_path = os.path.join(temp_dir, "book.epub")
            text_path = os.path.join(temp_dir, "book.txt")
            first_increment_path = os.path.join(temp_dir, "book-1.txt")
            for path in [epub_path, text_path, first_increment_path]:
                with open(path, "w", encoding="utf-8") as file:
                    file.write("stub")

            unique_path = EpubMenuUtil.make_text_file_path(epub_path)

        self.assertEqual(unique_path, os.path.join(temp_dir, "book-2.txt"))

    def test_save_text_file_writes_text(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = os.path.join(temp_dir, "book.txt")

            err = EpubMenuUtil.save_text_file("Text.", file_path)

            self.assertEqual(err, "")
            with open(file_path, "r", encoding="utf-8") as file:
                self.assertEqual(file.read(), "Text.")


if __name__ == "__main__":
    unittest.main()
