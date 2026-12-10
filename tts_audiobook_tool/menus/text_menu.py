from enum import Enum

from tts_audiobook_tool.app_support import app_text, hints
from tts_audiobook_tool.app_types import FileDialogType, SegmentationStrategy
from tts_audiobook_tool.constants_config import PROJECT_DEFAULT_SEGMENTATION_STRATEGY
from tts_audiobook_tool import ask, text_util
from tts_audiobook_tool.constants_hints import *
from tts_audiobook_tool.text_ops.epub_extractor import EpubExtractor, EpubImportResult
from tts_audiobook_tool.text_ops.epub_format_reapply import reapply_epub_formatting
from tts_audiobook_tool.text_ops.epub_images import replace_project_images
from tts_audiobook_tool.text_ops.whitelist import Whitelist
from tts_audiobook_tool.menus.epub_menu_util import EpubMenuUtil
from tts_audiobook_tool.menus.menu_util import MenuItem, MenuUtil, MenuSubheader
from tts_audiobook_tool.project import Project
from tts_audiobook_tool.project_support.project_book_util import ProjectBookUtil
from tts_audiobook_tool.project_support.project_text_io_util import ProjectTextIOUtil
from tts_audiobook_tool.speaker_assign.speaker_assign_file_util import SpeakerAssignFileUtil
from tts_audiobook_tool import ask_phrase_groups
from tts_audiobook_tool.state import State
from tts_audiobook_tool.textual.content_textual_app import (
    ContentAppCompleted,
    EditorSaveFailed,
    EditorSaved,
    run_content_textual_app,
)
from tts_audiobook_tool.textual.fspicker import Filters, PickerScreen, PickSpec
from tts_audiobook_tool.textual.picker_app import run_picker
from tts_audiobook_tool.textual.text_editor import TextEditor
from tts_audiobook_tool.textual.word_substitutions_app import WordSubstitutionsApp
from tts_audiobook_tool.tts import Tts
from tts_audiobook_tool.tts_models.tts_model_type import TtsModelType
from tts_audiobook_tool.util import *
from tts_audiobook_tool.constants import *


class ImportFileType(Enum):
    """The kinds of source file the app imports text from."""
    EPUB = "epub"
    TEXT = "text"


def _filters(name: str, *suffixes: str) -> Filters:
    """`name` lists files with the given suffixes (case-insensitive) first; "All files" is the fallback."""
    return Filters(
        (name, lambda path: path.suffix.lower() in suffixes),
        (ALL_FILES_LABEL, lambda _path: True),
    )


_FILE_FORMATS = {
    ImportFileType.EPUB: ("EPUB files", ".epub"),
    ImportFileType.TEXT: ("Text files", ".txt"),
}
IMPORT_FILTERS: dict[ImportFileType, Filters] = {
    file_type: _filters(label, suffix) for file_type, (label, suffix) in _FILE_FORMATS.items()
}


class TextMenu:

    @staticmethod
    def menu(state: State) -> None:

        def make_heading(_) -> str:
            return "Text"

        def make_segmentation_settings_label(_) -> str:
            value = make_parameter_value_string(
                state.project.max_words, MAX_WORDS_PER_SEGMENT_DEFAULT
            )
            value = f"max words {value}; {state.project.segmentation_strategy.label.lower()}"
            if state.project.dialog_segmentation:
                value += "; dialog"
            return make_menu_label("Segmentation settings", value)

        def make_items(_: State) -> list[MenuItem]:

            items = []
            items.append(
                MenuItem("Import from EPUB file", on_select_import, data="epub"),
            )
            items.append(
                MenuItem("Import from text file", on_select_import, data="text"),
            )
            items.append(
                MenuItem("Import text manually", on_select_import, data="manual"),
            )
            items.append(
                MenuItem(
                    make_segmentation_settings_label,
                    lambda _, __: TextMenu.segmentation_settings_menu(state),
                    blank_line_before=True,
                )
            )

            if state.project.phrase_groups:

                items.append(
                    MenuItem(
                        "View/edit text lines", lambda _, __: TextMenu.edit_text(state),
                        blank_line_before=True,
                    ),
                )

                items.append(MenuSubheader("Other"))
                items.append(
                    MenuItem(
                        TextMenu.make_book_title_label,
                        lambda _, __: TextMenu.edit_book_title(state),
                    )
                )
                if TextMenu.is_epub_project(state.project):
                    items.append(
                        MenuItem(
                            "Re-apply formatting and images from EPUB",
                            lambda _, __: TextMenu.reapply_epub_formatting(state),
                        )
                    )
                items.append(
                    MenuItem(
                        make_subst_label, lambda _, __: TextMenu.edit_word_substitutions(state),
                    )
                )

            return items

        MenuUtil.menu(
            state, make_heading, make_items,
            hint=HINT_LINE_BREAKS, breadcrumb="Text"
        )

    @staticmethod
    def ask_import_file_path(
            file_type: ImportFileType,
            console_message: str,
            dialog_title: str,
            initialdir: str = "",
            *,
            dialog_type: FileDialogType,
    ) -> str:
        """Return a normalized path to a file to import (EPUB or text), or empty on cancel."""
        if dialog_type is FileDialogType.CONSOLE:
            return ask.ask_console_path(console_message)
        if dialog_type is FileDialogType.GUI:
            label, suffix = _FILE_FORMATS[file_type]
            return ask.ask_file_path(
                console_message, dialog_title, filetypes=[(label, f"*{suffix}"), (ALL_FILES_LABEL, "*")],
                initialdir=initialdir,
            )

        spec = PickSpec.choose_file(filters=IMPORT_FILTERS[file_type])
        return run_picker(PickerScreen(spec, initialdir, title=dialog_title))

    @staticmethod
    def make_book_title_label(state: State) -> str:
        title = state.project.book.title
        value = make_currently_string(
            title or "none", color_code=COL_ACCENT if title else COL_DIM
        )
        return f"Book title {value}"

    @staticmethod
    def edit_book_title(state: State) -> None:
        current = state.project.book.title
        prompt = "Enter book title"
        if current:
            prompt += f" {COL_DIM}(or /clear)"
        value = ask.ask_input(f"{prompt}: ", lower=False, prefill=current).strip()
        if not value:
            return
        title = "" if value == "/clear" else value
        if title == current:
            return
        state.project.book.title = title
        error = ProjectTextIOUtil.save_book(state.project)
        if error:
            state.project.book.title = current
            ask.ask_error(error)
            return
        print_feedback("Title set")

    @staticmethod
    def is_epub_project(project: Project) -> bool:
        return ProjectBookUtil.is_epub_project(project)

    @staticmethod
    def reapply_epub_formatting(state: State) -> None:
        """
        Sets the display formatting of the project text (for the browser player)
        from an EPUB, without changing text, audio or any other project data.
        See docs-dev/text-formatting-layer.md
        """
        MenuUtil.print_screen_heading(state, "Re-apply formatting and images from EPUB")
        printt(REAPPLY_FORMATTING_DESC)
        printt()

        project = state.project
        epub_path = os.path.join(project.dir_path, PROJECT_TEXT_EPUB_FILE_NAME) if project.dir_path else ""
        if epub_path and os.path.exists(epub_path):
            link = text_util.make_terminal_hyperlink(epub_path, epub_path, is_file=True)
            printt(f"Source: {link}")
            printt()
            if not ask.ask_confirm(f"Press {make_hotkey_string('Y')} to continue: ", echo_yes=True):
                return
        else:
            printt("The project's copy of the imported EPUB was not found.")
            printt("Select the EPUB file the project text was imported from.")
            printt()
            epub_path = EpubMenuUtil.ask_epub_path(state.prefs)
            if not epub_path:
                return

        phrases = [phrase for group in project.phrase_groups for phrase in group.phrases]
        previous_fmts = [phrase.fmt for phrase in phrases]
        groups = list(project.phrase_groups)
        previous_images = [
            (
                list(group.images_before), list(group.images_after),
                list(group.images_before_pages), list(group.images_after_pages),
            )
            for group in groups
        ]

        def revert() -> None:
            for phrase, fmt in zip(phrases, previous_fmts, strict=True):
                phrase.fmt = fmt
            for group, images in zip(groups, previous_images, strict=True):
                (
                    group.images_before, group.images_after,
                    group.images_before_pages, group.images_after_pages,
                ) = images

        print(f"{COL_DIM_ITALICS}Reading EPUB file... ", end="", flush=True)
        try:
            result = reapply_epub_formatting(project.book, epub_path)
        except Exception as e:
            print(f"\r{Ansi.ERASE_REST_OF_LINE}", end="", flush=True)
            revert()
            ask.ask_error(str(e) if isinstance(e, ImportError) else f"Error reading EPUB: {e}")
            return
        print(f"\r{Ansi.ERASE_REST_OF_LINE}", end="", flush=True)
        if isinstance(result, str):
            revert()
            ask.ask_error(result)
            return

        error = ProjectTextIOUtil.save_book(project)
        if error:
            revert()
            ask.ask_error(error)
            return
        images_error = replace_project_images(project.dir_path, result.images)
        if images_error:
            printt(f"{COL_ERROR}{images_error}")

        for warning in result.significant_warnings:
            printt(f"- {warning}")
        printt(
            f"Formatting applied to {COL_ACCENT}{result.num_paired_sections}{COL_DEFAULT} "
            f"of {result.num_sections} {make_noun('section', 'sections', result.num_sections)}; "
            f"{COL_ACCENT}{result.num_formatted_phrases}{COL_DEFAULT} formatted "
            f"{make_noun('phrase', 'phrases', result.num_formatted_phrases)}"
        )
        if result.unpaired_section_titles:
            titles = ", ".join(title or "(untitled)" for title in result.unpaired_section_titles)
            printt(f"{COL_DIM}Sections with no matching EPUB section (left unchanged): {titles}")
        if result.num_unmatched_words:
            printt(
                f"{COL_DIM}{result.num_unmatched_words} of {result.num_words} words no longer match "
                f"the EPUB text (eg, edited lines) and are unformatted"
            )
        printt(
            f"Images placed: {COL_ACCENT}{result.num_images}{COL_DEFAULT} "
            f"({result.num_image_files} {make_noun('file', 'files', result.num_image_files)})"
        )
        printt()
        printt("Re-export the audiobook to include the formatting and images in the browser player.")
        printt()
        ask.ask_enter_to_continue()

    @staticmethod
    def edit_text(state: State) -> None:
        """Run one text editor and present its result in the surrounding menu."""
        run_result = run_content_textual_app(
            TextEditor(state.project), state.editor_view_anchors
        )
        if not isinstance(run_result, ContentAppCompleted):
            ask.ask_error(run_result.message)
            return
        if isinstance(run_result.result, EditorSaveFailed):
            ask.ask_error(run_result.result.error)
        elif isinstance(run_result.result, EditorSaved):
            ... # No need to print feedback here

    @staticmethod
    def segmentation_settings_menu(state: State) -> None:

        def make_max_words_label(_state: State) -> str:
            value = make_parameter_value_string(
                state.project.max_words, MAX_WORDS_PER_SEGMENT_DEFAULT
            )
            return make_menu_label("Max words per segment", value)

        def make_dialog_segmentation_label(_state: State) -> str:
            if not state.project.dialog_segmentation:
                return f"Dialog segmentation {COL_DIM}(optional)"
            return make_menu_label(
                "Dialog segmentation", state.project.dialog_segmentation
            )

        def items_maker(_) -> list[MenuItem]:
            items = []
            items.append(
                MenuItem(make_max_words_label, on_ask_max_size)
            )
            items.append(
                MenuItem(
                    lambda _state: make_menu_label(
                        "Segmentation strategy",
                        state.project.segmentation_strategy.label.lower()
                    ),
                    lambda _, __: TextMenu.strategy_menu(state)
                )
            )
            items.append(
                MenuItem(
                    make_dialog_segmentation_label,
                    lambda _, __: TextMenu.dialog_segmentation_menu(state)
                )
            )
            return items

        MenuUtil.menu(
            state,
            heading="Segmentation settings",
            items=items_maker,
            subheading=SEG_SUBHEADING,
            breadcrumb="Segmentation settings",
        )

    @staticmethod
    def strategy_menu(state: State) -> None:

        def on_select(value: SegmentationStrategy) -> None:
            state.project.segmentation_strategy = value
            state.project.save()
            print_feedback("Segmentation strategy set to:", state.project.segmentation_strategy.label)

        MenuUtil.options_menu(
            state=state,
            heading_text="Segmentation strategy",
            labels=[item.label for item in list(SegmentationStrategy)],
            values=[item for item in list(SegmentationStrategy)],
            sublabels=[item.description for item in list(SegmentationStrategy)],
            current_value=state.project.segmentation_strategy,
            default_value=PROJECT_DEFAULT_SEGMENTATION_STRATEGY,
            on_select=on_select,
            breadcrumb="Segmentation strategy",
        )

    @staticmethod
    def dialog_segmentation_menu(state: State) -> None:

        def on_select(value: bool) -> None:
            state.project.dialog_segmentation = value
            state.project.save()
            print_feedback("Dialog segmentation set to:", str(value))

        MenuUtil.options_menu(
            state=state,
            heading_text="Dialog segmentation",
            subheading=DIALOG_SEGMENTATION_DESC,
            labels=["True", "False"],
            values=[True, False],
            current_value=state.project.dialog_segmentation,
            default_value=False,
            on_select=on_select,
            breadcrumb="Dialog segmentation",
        )

    @staticmethod
    def edit_word_substitutions(state: State) -> None:
        """Run the word-substitutions editor, reporting launch or save failures.

        Returns None so the Text menu stays open after the editor closes.
        """
        run_result = run_content_textual_app(WordSubstitutionsApp(state))
        if not isinstance(run_result, ContentAppCompleted):
            ask.ask_error(run_result.message)
            return
        editor_result = run_result.result
        if isinstance(editor_result, EditorSaveFailed):
            ask.ask_error(editor_result.error)



# ---

def make_text_replacement_confirm_message(project: Project) -> str:
    """
    Builds the confirmation prompt shown before replacing the project text,
    listing the text-dependent project data that would be invalidated.
    Returns an empty string when nothing would be invalidated (no prompt needed).

    Everything listed is known before the incoming text is chosen: text import
    discards all generated audio, markers and saved dialog assignments.
    """
    lines: list[str] = []

    num_files = project.sound_segments.num_generated()
    if num_files > 0:
        files_noun = make_noun("file", "files", num_files)
        lines.append(
            f"Generated sound segments "
            f"({COL_ERROR}{num_files}{COL_DEFAULT} {files_noun}, deleted from disk)"
        )

    num_markers = len(project.markers)
    if num_markers > 0:
        marker_label = app_text.get_section_marker_label(project, is_title_case=True)
        items_noun = make_noun("item", "items", num_markers)
        lines.append(f"{marker_label} ({COL_ERROR}{num_markers}{COL_DEFAULT} {items_noun})")

    has_assignments = False
    if project.dir_path:
        saved = SpeakerAssignFileUtil.load_attributions_file(project.dir_path)
        if isinstance(saved, str):
            # Unreadable, but it gets cleared regardless; just omit the count
            has_assignments = True
            lines.append("Saved dialog assignments")
        elif saved.ranges:
            has_assignments = True
            num_chunks = len(saved.ranges)
            chunks_noun = make_noun("chunk", "chunks", num_chunks)
            lines.append(f"Saved dialog assignments ({COL_ERROR}{num_chunks}{COL_DEFAULT} {chunks_noun})")

    if not lines:
        return ""

    s = "Replacing project text will invalidate the following:\n"
    s += "".join(f"- {line}\n" for line in lines)

    # Word substitutions are kept; mention them so a user importing different text can review them
    num_substitutions = len(project.word_substitutions)
    if num_substitutions > 0:
        items_noun = make_noun("item", "items", num_substitutions)
        s += f"{COL_DIM}Note: Word substitutions ({num_substitutions} {items_noun}) will be preserved{COL_DEFAULT}\n"
    if has_assignments:
        s += f"{COL_DIM}Note: Current character roster and voice mappings will be preserved{COL_DEFAULT}\n"

    s += "\nAre you sure? "
    return s

def on_select_import(state: State, item: MenuItem) -> bool:

    # Print pseudo-menu heading
    match item.data:
        case "text":
            heading = "Import from text file"
        case "epub":
            heading = "Import from EPUB file"
        case "manual":
            heading = "Import text manually"
        case _:
            raise Exception("Bad value")
    MenuUtil.print_screen_heading(state, heading)

    # Confirm before invalidating text-dependent project data. Manual entry opens a full-screen editor.
    confirm_message = make_text_replacement_confirm_message(state.project)
    if confirm_message and not ask.ask_confirm(confirm_message, echo_yes=item.data in ("text", "epub")):
        return False

    epub_path = ""
    epub_import_result: EpubImportResult | None = None

    match item.data:

        case "text":
            phrase_groups, raw_text, title = ask_phrase_groups.get_from_text_file(
                state.project.max_words,
                state.project.segmentation_strategy,
                pysbd_language=state.project.language_code,
                prefs=state.prefs,
                dialog_segmentation=state.project.dialog_segmentation
            )
            if not phrase_groups:
                return False

        case "manual":
            phrase_groups, raw_text = ask_phrase_groups.get_from_std_in(
                state.project.max_words, state.project.segmentation_strategy, pysbd_language=state.project.language_code,
                dialog_segmentation=state.project.dialog_segmentation
            )
            title = ""
            if not phrase_groups:
                print_feedback("Cancelled")
                return False

        case "epub":
            epub_path = EpubMenuUtil.ask_epub_path(state.prefs)
            if not epub_path:
                return False
            epub_import_result = EpubMenuUtil.import_epub(
                epub_path=epub_path,
                max_words=state.project.max_words,
                segmentation_strategy=state.project.segmentation_strategy,
                language_code=state.project.language_code,
                dialog_segmentation=state.project.dialog_segmentation,
            )
            if epub_import_result is None:
                return False

            phrase_groups = epub_import_result.phrase_groups
            raw_text = epub_import_result.raw_text
            title = epub_import_result.book_title
            if not phrase_groups:
                printt()
                ask.ask_enter_to_continue("No text segments.")
                return False

            # Print info/warnings
            EpubMenuUtil.print_import_info(epub_import_result)

        case _:
            raise ValueError(f"Bad value: {item.data!r}")

    # Commit
    if epub_import_result:
        err = EpubExtractor.copy_epub_to_project(epub_path, state.project.dir_path)
        if err:
            ask.ask_error(err)
            return False
        err = ProjectTextIOUtil.set_phrase_groups_chapters_and_save(
            state.project,
            phrase_groups=phrase_groups,
            section_start_indices=epub_import_result.section_start_indices,
            strategy=state.project.segmentation_strategy,
            max_words=state.project.max_words,
            language_code=state.project.language_code,
            dialog_segmentation=state.project.dialog_segmentation,
            raw_text=raw_text,
            title=title,
            section_titles=[chapter.title for chapter in epub_import_result.chapters],
        )

    else:
        text_source_kind = "manual" if item.data == "manual" else "plain_text"
        err = ProjectTextIOUtil.set_phrase_groups_and_save(
            state.project,
            phrase_groups=phrase_groups,
            strategy=state.project.segmentation_strategy,
            max_words=state.project.max_words,
            language_code=state.project.language_code,
            dialog_segmentation=state.project.dialog_segmentation,
            raw_text=raw_text,
            title=title,
            text_source_kind=text_source_kind,
        )

    if err:
        ask.ask_error(err)
        return False

    # Display images referenced by the new phrase groups (none for plain text),
    # replacing those of the previous text
    images_err = replace_project_images(
        state.project.dir_path, epub_import_result.images if epub_import_result else {}
    )
    if images_err:
        printt(f"{COL_ERROR}{images_err}")
        printt()

    # Delete outdated audio only after the import has succeeded.
    state.project.sound_segments.delete_all()

    num_text_lines = len(phrase_groups)
    if epub_import_result:
        raw_text_path = os.path.join(state.project.dir_path, PROJECT_TEXT_RAW_FILE_NAME)
        raw_text_link = text_util.make_terminal_hyperlink(raw_text_path, raw_text_path, is_file=True)
        printt(f"{COL_ACCENT}A plain-text conversion{COL_DEFAULT} of the EPUB file was also saved here:")
        printt(f"{raw_text_link}")
        printt()

    printt(f"{COL_ACCENT}Segmented {num_text_lines} text lines{COL_DEFAULT} using the following settings:")
    segmentation_settings = state.project.book.segmentation_settings
    printt(make_label_value_string("- Text segmenter language code", segmentation_settings.language_code or "none", is_accent=True))
    if segmentation_settings.max_words_per_segment:
        printt(make_label_value_string("- Text segmenter max_words_per_segment", segmentation_settings.max_words_per_segment, is_accent=True))
    printt(make_label_value_string("- Text segmenter strategy", segmentation_settings.strategy.label, is_accent=True))
    printt(make_label_value_string("- Dialog segmentation", segmentation_settings.dialog_segmentation, is_accent=True))
    dialog_line_count = 0
    if segmentation_settings.dialog_segmentation:
        dialog_line_count = sum(group.is_dialog for group in phrase_groups)
        printt(make_label_value_string("  Dialog lines detected", dialog_line_count, is_accent=True))
    printt()

    if dialog_line_count:
        ask_assign_dialog_voice(state, dialog_line_count)

    if Whitelist.supports_language(state.project.language_code):
        hints.show_hint_if_necessary(
            state.prefs,
            HINT_TOLERANCE_FIRST_CLASS
        )
    if dialog_line_count:
        hints.show_hint_if_necessary(
            state.prefs,
            HINT_DIALOG_VOICE,
        )

    ask.ask_enter_to_continue()

    return False

# Zero-based; voice sample 2 in the UI
DIALOG_VOICE_INDEX = 1

def ask_assign_dialog_voice(state: State, dialog_line_count: int) -> None:
    """
    Opt-in convenience at the end of text import: assigns every detected
    dialog line to voice sample 2.
    """
    lines_noun = make_noun("line", "lines", dialog_line_count)
    prompt = (
        f"Assign the {dialog_line_count} dialog {lines_noun} to voice sample 2?\n"
        f"Press {make_hotkey_string('Y')} to confirm: "
    )
    if not ask.ask_confirm(prompt, echo_yes=True):
        return

    dialog_groups = [group for group in state.project.phrase_groups if group.is_dialog]
    previous = [group.voice_index for group in dialog_groups]
    for group in dialog_groups:
        group.voice_index = DIALOG_VOICE_INDEX
    err = ProjectTextIOUtil.save_book(state.project)
    if err:
        for group, voice_index in zip(dialog_groups, previous, strict=True):
            group.voice_index = voice_index
        ask.ask_error(err)
        return
    printt(f"Assigned {len(dialog_groups)} dialog {lines_noun} to voice sample 2")
    printt()


def on_ask_max_size(state: State, _) -> None:

    MenuUtil.print_screen_heading(state, "Max words per segment")

    printt("On text import, this is the maximum number of words to be used for a single text segment.")

    reco = Tts.get_model_support(state.project).get_max_words_range_reco(state.project)
    printt(f"Recommended range: {COL_ACCENT}{TtsModelType.recommended_range_string(reco)}")
    printt()

    ask.ask_number_and_save(
        state.project,
        target="max_words",
        prompt="Enter max words per segment:",
        min_value=MAX_WORDS_PER_SEGMENT_MIN, max_value=MAX_WORDS_PER_SEGMENT_MAX,
        default_value=MAX_WORDS_PER_SEGMENT_DEFAULT,
        success_prefix="Max words per segment set to:",
        is_int=True
    )

def make_subst_label(state: State) -> str:
    num_subst = len(state.project.word_substitutions)
    if num_subst > 0:
        value = f"{num_subst} {make_noun('item', 'items', num_subst)}" if num_subst > 0 else "none"
        label = f"Word substitutions {make_currently_string(value)}"
    else:
        label = f"Word substitutions {COL_DIM}(optional)"
    return label


SEG_SUBHEADING = \
"""On import, text will be segmented into sentences and phrases using the settings
shown below. Project language code can also affect how the text is segmented."""

DIALOG_SEGMENTATION_DESC = \
f"""Detects and splits dialog from surrounding narration,
making it easier to assign different voices.
For example, {COL_DIM}He said, "Hello."{COL_DEFAULT} becomes {COL_DIM}He said,{COL_DEFAULT} and {COL_DIM}"Hello."{COL_DEFAULT}
Is required by the "Auto-identify characters" feature.

For single-voice narration, leave this off to preserve natural flow."""

REAPPLY_FORMATTING_DESC = \
"""Sets the text's display formatting (bold, italics, underline, headings)
and display images (cover, color inserts, illustrations) from the EPUB, for
use by the browser player. Project text, generated audio, markers and dialog
assignments are not changed. Lines whose text was edited since import lose
formatting where their words no longer match the EPUB."""

