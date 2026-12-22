from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

import tts_audiobook_tool.menus.epub_menu_util as epub_menu_util_module
import tts_audiobook_tool.menus.text_menu as text_menu_module
from tts_audiobook_tool.app_types import SegmentationStrategy
from tts_audiobook_tool.constants import COL_DIM, PROJECT_TEXT_EPUB_FILE_NAME, PROJECT_TEXT_RAW_FILE_NAME
from tts_audiobook_tool.constants_hints import HINT_DIALOG_VOICE
from tts_audiobook_tool.menus.menu_util import MenuItem, MenuSubheader
from tts_audiobook_tool.menus.text_menu import TextMenu, on_select_import
from tts_audiobook_tool.menus.voice.voice_menu_shared import VoiceMenuShared
from tts_audiobook_tool.project import Project
from tts_audiobook_tool.state import State
from tts_audiobook_tool.text_ops.epub_extractor import EpubImportResult
from tts_audiobook_tool.text_util import make_terminal_hyperlink, strip_ansi_codes
from tts_audiobook_tool.textual.content_textual_app import (
    ContentAppCompleted,
    ContentAppUnavailable,
    EditorSaveFailed,
    EditorSaved,
)


def make_state() -> State:
    return cast(State, SimpleNamespace(project=object(), editor_view_anchors={}))


def stub_editor_construction(monkeypatch) -> None:
    monkeypatch.setattr(text_menu_module, "TextEditor", lambda _: object())


@pytest.mark.parametrize("has_text", [False, True])
def test_text_menu_items_order(monkeypatch, has_text) -> None:
    # Import/replace stands alone above "Options", which lists view/edit first
    # and the rare, destructive "Clear text" last. Without text, only import shows.
    state = cast(State, SimpleNamespace(project=SimpleNamespace(
        phrase_groups=[object()] if has_text else [],
        book=SimpleNamespace(text_source_kind="plain_text"),
        dir_path="",
    )))
    captured_items: list[MenuItem] = []
    monkeypatch.setattr(
        text_menu_module.MenuUtil,
        "menu",
        lambda state, heading, items, **kwargs: captured_items.extend(items(state)),
    )

    TextMenu.menu(state)

    labels = [item.label for item in captured_items]
    assert strip_ansi_codes(str(labels[0])).startswith("Replace text" if has_text else "Import text")
    if has_text:
        assert isinstance(captured_items[1], MenuSubheader)
        assert labels[1:] == [
            "Options",
            "View/edit text lines",
            text_menu_module.make_subst_label,
            "Clear text",
        ]
    else:
        assert len(captured_items) == 1


def test_text_menu_offers_reapply_formatting_only_for_epub_text(monkeypatch) -> None:
    # The re-apply action needs an EPUB source; being rarely used, it sits
    # after word substitutions, just before "Clear text".
    def labels_for(text_source_kind: str) -> list:
        state = cast(State, SimpleNamespace(project=SimpleNamespace(
            phrase_groups=[object()],
            book=SimpleNamespace(text_source_kind=text_source_kind),
            dir_path="",
        )))
        captured_items: list[MenuItem] = []
        monkeypatch.setattr(
            text_menu_module.MenuUtil,
            "menu",
            lambda state, heading, items, **kwargs: captured_items.extend(items(state)),
        )
        TextMenu.menu(state)
        return [item.label for item in captured_items]

    epub_labels = labels_for("epub")
    assert epub_labels[-3] is text_menu_module.make_subst_label
    assert epub_labels[-2] == "Re-apply formatting and images from EPUB"
    assert "Re-apply formatting and images from EPUB" not in labels_for("plain_text")


def test_text_menu_saved_editor_result_does_not_report_error(monkeypatch) -> None:
    errors: list[str] = []
    stub_editor_construction(monkeypatch)
    monkeypatch.setattr(
        text_menu_module,
        "run_content_textual_app",
        lambda _app, _anchors: ContentAppCompleted(EditorSaved()),
    )
    monkeypatch.setattr(text_menu_module.ask, "ask_error", errors.append)

    TextMenu.edit_text(make_state())

    assert errors == []


def test_text_menu_reports_save_failure(monkeypatch) -> None:
    feedback_calls: list[str] = []
    stub_editor_construction(monkeypatch)
    monkeypatch.setattr(
        text_menu_module,
        "run_content_textual_app",
        lambda _app, _anchors: ContentAppCompleted(EditorSaveFailed("Save failed: disk full")),
    )
    monkeypatch.setattr(text_menu_module.ask, "ask_error", feedback_calls.append)

    TextMenu.edit_text(make_state())

    assert feedback_calls == ["Save failed: disk full"]


def test_text_menu_reports_technical_launch_failure(monkeypatch) -> None:
    feedback_calls: list[str] = []
    stub_editor_construction(monkeypatch)
    monkeypatch.setattr(
        text_menu_module,
        "run_content_textual_app",
        lambda _app, _anchors: ContentAppUnavailable("Unsupported terminal"),
    )
    monkeypatch.setattr(text_menu_module.ask, "ask_error", feedback_calls.append)

    TextMenu.edit_text(make_state())

    assert feedback_calls == ["Unsupported terminal"]


def stub_model_reco(monkeypatch, reco: tuple[int, int, str] = (20, 60, "")) -> None:
    """Stub the active model's recommended max-words range."""
    support = SimpleNamespace(get_max_words_range_reco=lambda project: reco)
    monkeypatch.setattr(text_menu_module.Tts, "get_model_support", lambda project: support)


def capture_menu(monkeypatch) -> dict:
    """Make MenuUtil.menu record its arguments (with items resolved) instead of running."""
    captured: dict = {}

    def fake_menu(state, heading, items, **kwargs):
        captured.update(kwargs, heading=heading, items=items(state) if callable(items) else items)

    monkeypatch.setattr(text_menu_module.MenuUtil, "menu", fake_menu)
    return captured


@pytest.mark.parametrize(
    ("has_text", "show_settings", "expected_label"),
    [(False, False, "Import text"), (True, True, "Replace text")],
)
def test_text_menu_has_single_import_item(
    monkeypatch, has_text: bool, show_settings: bool, expected_label: str
) -> None:
    # One submenu serves all sources; its label tells users whether text exists.
    monkeypatch.setattr(text_menu_module, "SHOW_SEGMENTATION_SETTINGS_IN_TEXT_MENU", show_settings)
    project = make_import_project()
    project.book.text_source_kind = "plain_text" if has_text else ""
    project.phrase_groups = [object()] if has_text else []
    state = cast(State, SimpleNamespace(project=project))
    captured = capture_menu(monkeypatch)

    TextMenu.menu(state)

    labels = [
        strip_ansi_codes(item.label(state) if callable(item.label) else item.label)
        for item in captured["items"]
    ]
    assert labels[0] == f"{expected_label} (EPUB, text file, or manual entry)"
    assert any(label.startswith("Segmentation settings") for label in labels) is show_settings


@pytest.mark.parametrize(
    ("has_text", "expected_heading"),
    [(False, "Import text"), (True, "Replace text")],
)
def test_import_menu_offers_sources_and_settings(
    monkeypatch, has_text: bool, expected_heading: str
) -> None:
    # Sources are 1-3 and select into on_select_import; S opens segmentation settings.
    # The subheading carries the settings and invalidation info.
    project = make_import_project()
    project.phrase_groups = [object()] if has_text else []
    state = cast(State, SimpleNamespace(project=project))
    captured = capture_menu(monkeypatch)
    opened: list[str] = []
    monkeypatch.setattr(
        TextMenu, "segmentation_settings_menu", staticmethod(lambda _state: opened.append("settings"))
    )

    TextMenu.import_menu(state)

    items = captured["items"]
    assert captured["heading"] == expected_heading
    assert captured["breadcrumb"] == expected_heading
    assert captured["subheading"] is text_menu_module.make_import_subheading
    assert [(item.hotkey, item.label) for item in items] == [
        ("1", "EPUB file"),
        ("2", "Text file"),
        ("3", "Manual text entry"),
        ("s", "Change segmentation settings"),
    ]
    assert [item.data for item in items[:3]] == ["epub", "text", "manual"]
    assert all(item.handler is on_select_import for item in items[:3])
    items[3].handler(state, items[3])
    assert opened == ["settings"]


@pytest.mark.parametrize(
    ("source_kind", "cleanup_fails"),
    [("manual", False), ("text", False), ("epub", False), ("manual", True)],
)
def test_import_source_gathers_text_and_closes_menu(monkeypatch, tmp_path, source_kind: str, cleanup_fails: bool) -> None:
    # Non-EPUB replacements remove the old copy without a confirmation prompt.
    # A cleanup error warns but does not prevent the import menu from closing.
    hint_calls: list[object] = []
    sources: list[str] = []
    printed: list[str] = []
    phrase_groups = [SimpleNamespace(is_dialog=False)]
    project = make_import_project()
    project.dir_path = str(tmp_path)
    stored_epub = tmp_path / PROJECT_TEXT_EPUB_FILE_NAME
    if cleanup_fails:
        stored_epub.mkdir()  # A directory cannot be removed with os.remove.
    else:
        stored_epub.touch()
    state = cast(State, SimpleNamespace(project=project, prefs=object()))

    monkeypatch.setattr(text_menu_module, "printt", lambda *args, **kwargs: printed.extend(args))
    monkeypatch.setattr(text_menu_module.ask, "ask_confirm", lambda *args, **kwargs: pytest.fail("Unexpected confirmation"))
    monkeypatch.setattr(text_menu_module.MenuUtil, "print_screen_heading", lambda *args, **kwargs: None)
    monkeypatch.setattr(text_menu_module.ask, "ask_enter_to_continue", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        text_menu_module.hints,
        "show_hint_if_necessary",
        lambda prefs, hint, **kwargs: hint_calls.append(hint),
    )
    monkeypatch.setattr(
        text_menu_module.ProjectTextIOUtil, "set_phrase_groups_and_save", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        text_menu_module.ProjectTextIOUtil,
        "set_phrase_groups_chapters_and_save",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(text_menu_module, "replace_project_images", lambda *args: "")

    def source(result):
        def get(*args, **kwargs):
            sources.append(source_kind)
            return result
        return get

    if source_kind == "manual":
        monkeypatch.setattr(
            text_menu_module.ask_phrase_groups, "get_from_std_in", source((phrase_groups, "Raw text"))
        )
    elif source_kind == "text":
        monkeypatch.setattr(
            text_menu_module.ask_phrase_groups,
            "get_from_text_file",
            source((phrase_groups, "Raw text", "Title")),
        )
    else:
        epub_result = EpubImportResult(
            phrase_groups=cast(list, phrase_groups),
            raw_text="Raw text",
            section_start_indices=[0],
            chapters=[],
            book_title="Title",
        )
        monkeypatch.setattr(text_menu_module.EpubMenuUtil, "ask_epub_path", source("/tmp/book.epub"))
        monkeypatch.setattr(text_menu_module.EpubMenuUtil, "import_epub", lambda **kwargs: epub_result)
        monkeypatch.setattr(text_menu_module.EpubMenuUtil, "print_import_info", lambda _: None)
        monkeypatch.setattr(
            text_menu_module.EpubExtractor, "copy_epub_to_project", lambda *args, **kwargs: ""
        )
        monkeypatch.setattr(
            text_menu_module.text_util, "make_terminal_hyperlink", lambda *args, **kwargs: "raw.txt"
        )

    result = on_select_import(state, MenuItem("Import", lambda *_: None, data=source_kind))

    assert result is True
    assert sources == [source_kind]
    assert hint_calls == []
    assert stored_epub.exists() == (source_kind == "epub" or cleanup_fails)
    assert any("Couldn't delete the previous EPUB copy" in line for line in printed) == cleanup_fails


def test_epub_import_reports_raw_text_copy_after_summary(monkeypatch) -> None:
    # The note about the plain-text conversion is secondary: it follows the
    # import summary, and is dim.
    printed: list[str] = []
    phrase_groups = [SimpleNamespace(is_dialog=False)]
    state = cast(State, SimpleNamespace(project=make_import_project(), prefs=object()))
    epub_result = EpubImportResult(
        phrase_groups=cast(list, phrase_groups),
        raw_text="Raw text",
        section_start_indices=[0],
        chapters=[],
        book_title="Title",
    )
    monkeypatch.setattr(text_menu_module, "printt", lambda *args, **kwargs: printed.extend(str(a) for a in args))
    monkeypatch.setattr(text_menu_module.MenuUtil, "print_screen_heading", lambda *args, **kwargs: None)
    monkeypatch.setattr(text_menu_module.ask, "ask_enter_to_continue", lambda *args, **kwargs: None)
    monkeypatch.setattr(text_menu_module.EpubMenuUtil, "ask_epub_path", lambda *args: "/tmp/book.epub")
    monkeypatch.setattr(text_menu_module.EpubMenuUtil, "import_epub", lambda **kwargs: epub_result)
    monkeypatch.setattr(text_menu_module.EpubMenuUtil, "print_import_info", lambda _: None)
    monkeypatch.setattr(text_menu_module.EpubExtractor, "copy_epub_to_project", lambda *args, **kwargs: "")
    monkeypatch.setattr(
        text_menu_module.ProjectTextIOUtil, "set_phrase_groups_chapters_and_save", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(text_menu_module, "replace_project_images", lambda *args: "")
    monkeypatch.setattr(text_menu_module.text_util, "make_terminal_hyperlink", lambda *args, **kwargs: "raw.txt")

    on_select_import(state, MenuItem("Import", lambda *_: None, data="epub"))

    plain = [strip_ansi_codes(line) for line in printed]
    summary_index = plain.index("Imported 1 text lines")
    note_index = plain.index("A plain-text conversion of the EPUB file was also saved here:")
    assert note_index > summary_index
    assert printed[note_index] == f"{COL_DIM}A plain-text conversion of the EPUB file was also saved here:"
    assert printed[note_index + 1] == f"{COL_DIM}raw.txt"


def test_epub_import_with_no_segments_shows_significant_warnings(monkeypatch) -> None:
    # A failed extraction must not hide its cause behind the generic
    # "No text segments." message: the import report is printed first.
    printed: list[str] = []
    prompts: list[str] = []
    state = cast(State, SimpleNamespace(project=make_import_project(), prefs=object()))
    epub_result = EpubImportResult(
        phrase_groups=[],
        raw_text="",
        section_start_indices=[],
        chapters=[],
        book_title="Title",
        significant_warnings=["Error reading EPUB: There is no item named 'js/kobo.js' in the archive"],
    )
    # print_import_info lives in epub_menu_util, so patch its printt too.
    monkeypatch.setattr(text_menu_module, "printt", lambda *args, **kwargs: printed.extend(str(a) for a in args))
    monkeypatch.setattr(epub_menu_util_module, "printt", lambda *args, **kwargs: printed.extend(str(a) for a in args))
    monkeypatch.setattr(text_menu_module.MenuUtil, "print_screen_heading", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        text_menu_module.ask, "ask_enter_to_continue",
        lambda *args, **kwargs: prompts.extend(str(a) for a in args),
    )
    monkeypatch.setattr(text_menu_module.EpubMenuUtil, "ask_epub_path", lambda *args: "/tmp/book.epub")
    monkeypatch.setattr(text_menu_module.EpubMenuUtil, "import_epub", lambda **kwargs: epub_result)

    result = on_select_import(state, MenuItem("Import", lambda *_: None, data="epub"))

    assert result is False
    assert prompts == ["No text segments."]
    assert any("js/kobo.js" in strip_ansi_codes(line) for line in printed)


@pytest.mark.parametrize("dialog_segmentation", [False, True])
def test_import_settings_text(monkeypatch, dialog_segmentation: bool) -> None:
    # Settings are listed without explanations (those live in the settings
    # submenu), except a nudge while dialog segmentation is off.
    project = make_import_project()
    project.segmentation_strategy = SegmentationStrategy.SENTENCE_PLUS
    project.dialog_segmentation = dialog_segmentation
    state = cast(State, SimpleNamespace(project=project))
    stub_model_reco(monkeypatch, (20, 60, ""))

    text = strip_ansi_codes(text_menu_module.make_import_settings_text(state))

    nudge = "" if dialog_segmentation else "    (Turn on if you plan to assign different voices to dialog)\n"
    assert text == (
        "Text will be segmented using the following settings:\n"
        "  - Segmentation strategy: Sentence+\n"
        "  - Max words per segment: 40\n"
        f"  - Dialog segmentation: {dialog_segmentation}\n"
        f"{nudge}"
    ).rstrip("\n")


def test_import_settings_text_accents_values(monkeypatch) -> None:
    # The intro is dim (informational) but the values themselves stand out.
    # The block prints as one string and color carries across newlines, so each
    # setting line must reset to the default color; only its value is accented.
    from tts_audiobook_tool.constants import COL_ACCENT, COL_DEFAULT

    state = cast(State, SimpleNamespace(project=make_import_project()))
    stub_model_reco(monkeypatch)

    text = text_menu_module.make_import_settings_text(state)

    assert text.startswith(f"{COL_DIM}Text will be segmented")
    lines = text.splitlines()
    assert f"  {COL_DEFAULT}- Segmentation strategy: {COL_ACCENT}Sentence" in lines
    assert f"  {COL_DEFAULT}- Max words per segment: {COL_ACCENT}40" in lines
    assert f"  {COL_DEFAULT}- Dialog segmentation: {COL_ACCENT}False" in lines


def test_segmentation_settings_menu_matches_import_settings_order(monkeypatch) -> None:
    # The submenu lists settings in the same order as the import menu's summary:
    # strategy first, since the meaning of max words depends on it.
    state = cast(State, SimpleNamespace(project=make_import_project()))
    captured = capture_menu(monkeypatch)
    stub_model_reco(monkeypatch)

    TextMenu.segmentation_settings_menu(state)
    names = [
        strip_ansi_codes(item.label(state) if callable(item.label) else item.label).split(" (")[0]
        for item in captured["items"]
    ]
    summary_names = [
        line[4:].split(":")[0]
        for line in strip_ansi_codes(text_menu_module.make_import_settings_text(state)).splitlines()
        if line.startswith("  - ")
    ]

    assert names == summary_names


def test_import_settings_text_flags_max_words_over_recommended(monkeypatch) -> None:
    # Max words above the model's recommended maximum is shown in the error color,
    # with a dim note beneath it.
    from tts_audiobook_tool.constants import COL_DIM_ITALICS, COL_ERROR

    project = make_import_project()
    project.max_words = 80
    state = cast(State, SimpleNamespace(project=project))
    stub_model_reco(monkeypatch, (20, 60, "Some Model"))

    text = text_menu_module.make_import_settings_text(state)

    assert f"Max words per segment: {COL_ERROR}80" in text
    assert f"    {COL_DIM_ITALICS}(Exceeds recommended range for this model)" in text.splitlines()
    lines = strip_ansi_codes(text).splitlines()
    index = lines.index("  - Max words per segment: 80")
    assert lines[index + 1] == "    (Exceeds recommended range for this model)"


@pytest.mark.parametrize("num_files", [0, 2])
def test_import_subheading_appends_replacement_warning(monkeypatch, num_files: int) -> None:
    # The invalidation warning follows the settings, only when something would be lost.
    state = cast(State, SimpleNamespace(project=make_import_project(num_files=num_files)))
    stub_model_reco(monkeypatch)

    subheading = strip_ansi_codes(text_menu_module.make_import_subheading(state))

    settings = strip_ansi_codes(text_menu_module.make_import_settings_text(state))
    if num_files:
        assert subheading.startswith(settings + "\n\nReplacing project text will invalidate")
        assert not subheading.endswith("\n")
    else:
        assert subheading == settings


def make_dialog_import_state(
    dialog_segmentation: bool,
    dialog_line_count: int,
) -> tuple[State, SimpleNamespace]:
    """A fake project whose imported text has the given number of dialog lines."""
    phrase_groups = [
        SimpleNamespace(voice_index=0, is_dialog=False),
        *[SimpleNamespace(voice_index=0, is_dialog=True) for _ in range(dialog_line_count)],
    ]
    project = SimpleNamespace(
        sound_segments=SimpleNamespace(num_generated=lambda: 0, delete_all=lambda: None),
        max_words=80,
        segmentation_strategy=SegmentationStrategy.MULTI_SENTENCE,
        language_code="fr",
        dialog_segmentation=dialog_segmentation,
        dir_path="",
        markers=set(),
        word_substitutions={},
        has_multiple_book_sections=lambda: False,
        phrase_groups=phrase_groups,
        save_calls=[],
        book=SimpleNamespace(segmentation_settings=SimpleNamespace(
            language_code="fr",
            max_words_per_segment=80,
            strategy=SegmentationStrategy.MULTI_SENTENCE,
            dialog_segmentation=dialog_segmentation,
        )),
    )
    project.save = lambda: project.save_calls.append("project") or ""
    state = cast(State, SimpleNamespace(project=project, prefs=object()))
    return state, project


def run_dialog_import(monkeypatch, state: State) -> dict[str, list]:
    """Run the manual import; records output."""
    record: dict[str, list] = {"printed": [], "hints": [], "book_saves": []}
    project = cast(SimpleNamespace, state.project)

    monkeypatch.setattr(text_menu_module, "printt", lambda *args: record["printed"].extend(str(a) for a in args))
    monkeypatch.setattr(text_menu_module.MenuUtil, "print_screen_heading", lambda *args, **kwargs: None)
    monkeypatch.setattr(text_menu_module.ask, "ask_enter_to_continue", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        text_menu_module.hints, "show_hint_if_necessary", lambda *args, **kwargs: record["hints"].append(args[1]))
    monkeypatch.setattr(text_menu_module.ProjectTextIOUtil, "set_phrase_groups_and_save", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        text_menu_module.ProjectTextIOUtil, "save_book", lambda project: record["book_saves"].append(project) or "")
    monkeypatch.setattr(
        text_menu_module.ask_phrase_groups, "get_from_std_in", lambda *args, **kwargs: (project.phrase_groups, "Raw text"))

    on_select_import(state, MenuItem("Import", lambda *_: None, data="manual"))
    return record


@pytest.mark.parametrize(
    ("dialog_segmentation", "dialog_line_count"),
    [(False, 0), (True, 0), (True, 2)],
)
def test_import_summary_reports_dialog_lines(monkeypatch, dialog_segmentation: bool, dialog_line_count: int) -> None:
    # The one-line import summary reports the dialog line count only when
    # dialog segmentation is on; voice assignment is left to the Voices menu.
    from tts_audiobook_tool.constants import COL_ACCENT, COL_DEFAULT

    state, project = make_dialog_import_state(dialog_segmentation, dialog_line_count)
    record = run_dialog_import(monkeypatch, state)

    num_lines = 1 + dialog_line_count
    expected = f"Imported {COL_ACCENT}{num_lines}{COL_DEFAULT} text lines"
    if dialog_segmentation:
        expected += f" ({COL_ACCENT}{dialog_line_count}{COL_DEFAULT} dialog lines)"
    summaries = [line for line in record["printed"] if strip_ansi_codes(line).startswith("Imported ")]
    assert summaries == [expected]
    assert [group.voice_index for group in project.phrase_groups] == [0] * (1 + dialog_line_count)
    assert record["book_saves"] == [] and project.save_calls == []
    assert record["hints"] == ([HINT_DIALOG_VOICE] if dialog_line_count else [])


def make_import_project(
    *,
    num_files: int = 0,
    markers: set[int] | None = None,
    substitutions: dict[str, str] | None = None,
    multi_section: bool = False,
) -> SimpleNamespace:
    """Build a fake project for exercising the text-import menu."""
    return SimpleNamespace(
        sound_segments=SimpleNamespace(
            num_generated=lambda: num_files, delete_all=lambda: None
        ),
        max_words=40,
        segmentation_strategy=SegmentationStrategy.SENTENCE,
        language_code="en",
        dialog_segmentation=False,
        dir_path="",
        markers=markers if markers is not None else set(),
        word_substitutions=substitutions if substitutions is not None else {},
        has_multiple_book_sections=lambda: multi_section,
        book=SimpleNamespace(
            segmentation_settings=SimpleNamespace(
                language_code="en",
                max_words_per_segment=40,
                strategy=SegmentationStrategy.SENTENCE,
                dialog_segmentation=False,
            )
        ),
    )


def test_text_replacement_warning_notes_kept_substitutions() -> None:
    # Substitutions are not invalidated, but get a dim note when the warning shows anyway
    project = make_import_project(
        num_files=0,
        markers={1, 2},
        substitutions={"Ariekei": "AriaKay"},
    )

    raw_message = text_menu_module.make_text_replacement_warning(cast(Project, project))

    assert f"{COL_DIM}Note: Word substitutions (1 item) will be preserved" in raw_message
    assert strip_ansi_codes(raw_message) == (
        "Replacing project text will invalidate the following:\n"
        "- Section markers (2 items)\n"
        "Note: Word substitutions (1 item) will be preserved\n"
    )


def test_text_replacement_warning_lists_all_invalidated_categories() -> None:
    project = make_import_project(num_files=3, markers={1})

    message = strip_ansi_codes(text_menu_module.make_text_replacement_warning(cast(Project, project)))

    assert message == (
        "Replacing project text will invalidate the following:\n"
        "- Generated sound segments (3 files, deleted from disk)\n"
        "- Section markers (1 item)\n"
    )


def test_text_replacement_warning_empty_when_only_substitutions_exist() -> None:
    # Substitutions alone don't warrant a warning since nothing would be invalidated
    project = make_import_project(substitutions={"a": "b", "c": "d"})

    assert text_menu_module.make_text_replacement_warning(cast(Project, project)) == ""


def test_text_replacement_warning_uses_split_points_label_for_multi_section() -> None:
    project = make_import_project(num_files=0, markers={1, 2}, multi_section=True)

    message = strip_ansi_codes(text_menu_module.make_text_replacement_warning(cast(Project, project)))

    assert "- Split points (2 items)" in message


@pytest.mark.parametrize("cancelled", [False, True])
def test_unsuccessful_import_keeps_menu_open_and_existing_files(monkeypatch, tmp_path, cancelled: bool) -> None:
    # Cancellation or a failed save must leave the old source and its audio alone.
    project = make_import_project(num_files=2)
    project.dir_path = str(tmp_path)
    stored_epub = tmp_path / PROJECT_TEXT_EPUB_FILE_NAME
    stored_epub.write_bytes(b"old EPUB")
    delete_calls: list[bool] = []
    errors: list[str] = []
    project.sound_segments.delete_all = lambda: delete_calls.append(True)
    monkeypatch.setattr(text_menu_module.MenuUtil, "print_screen_heading", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        text_menu_module.ask_phrase_groups,
        "get_from_std_in",
        lambda *args, **kwargs: ([], "") if cancelled else ([SimpleNamespace(voice_index=0)], "Raw text"),
    )
    monkeypatch.setattr(
        text_menu_module.ProjectTextIOUtil, "set_phrase_groups_and_save", lambda *args, **kwargs: "Disk full"
    )
    monkeypatch.setattr(text_menu_module.ask, "ask_error", errors.append)

    state = cast(State, SimpleNamespace(project=project, prefs=object()))
    result = on_select_import(state, MenuItem("Import", lambda *_: None, data="manual"))

    assert result is False
    assert errors == ([] if cancelled else ["Disk full"])
    assert delete_calls == []
    assert stored_epub.read_bytes() == b"old EPUB"


def run_clear_text(
    monkeypatch, *, confirm: bool, clear_error: str = "", clears: bool = True,
    project_dir: Path | None = None,
) -> dict[str, list]:
    """
    Run the Clear text handler against a fake project with 2 lines and 3 generated
    files. `clears` says whether the (stubbed) clear gets as far as removing the text.
    """
    record: dict[str, list] = {"prompts": [], "clears": [], "deletes": [], "errors": [], "feedback": []}
    project = make_import_project(num_files=3)
    project.phrase_groups = [object(), object()]
    project.dir_path = str(project_dir) if project_dir is not None else ""
    audio_paths = [Path(f"{i}.flac") for i in range(3)]
    project.sound_segments.snapshot_paths_from_index = lambda _: audio_paths
    project.sound_segments.delete_path_snapshot = record["deletes"].append
    state = cast(State, SimpleNamespace(project=project))

    def fake_confirm(message: str, *, echo_yes: bool) -> bool:
        record["prompts"].append(message)
        return confirm

    def fake_clear(project) -> str:
        record["clears"].append(True)
        if clears:
            project.phrase_groups = []
        return clear_error

    monkeypatch.setattr(text_menu_module.MenuUtil, "print_screen_heading", lambda *args, **kwargs: None)
    monkeypatch.setattr(text_menu_module.ask, "ask_confirm", fake_confirm)
    monkeypatch.setattr(text_menu_module.ask, "ask_error", record["errors"].append)
    monkeypatch.setattr(text_menu_module, "print_feedback", lambda *args, **kwargs: record["feedback"].append(args[0]))
    monkeypatch.setattr(text_menu_module.ProjectTextIOUtil, "clear_text", fake_clear)

    TextMenu.clear_text(state)
    return record


@pytest.mark.parametrize("has_epub", [False, True])
def test_clear_text_confirmation_lists_text_and_invalidated_data(monkeypatch, tmp_path, has_epub) -> None:
    # The confirmation names the stored sources that will actually be deleted.
    (tmp_path / PROJECT_TEXT_RAW_FILE_NAME).touch()
    if has_epub:
        (tmp_path / PROJECT_TEXT_EPUB_FILE_NAME).touch()
    record = run_clear_text(monkeypatch, confirm=False, project_dir=tmp_path)

    [raw_prompt] = record["prompts"]
    plain_text_link = make_terminal_hyperlink(
        str(tmp_path / PROJECT_TEXT_RAW_FILE_NAME), PROJECT_TEXT_RAW_FILE_NAME, is_file=True
    )
    plain_text_entry = f"Stored plain text copy ({plain_text_link})"
    assert plain_text_entry in raw_prompt
    if has_epub:
        epub_link = make_terminal_hyperlink(
            str(tmp_path / PROJECT_TEXT_EPUB_FILE_NAME), PROJECT_TEXT_EPUB_FILE_NAME, is_file=True
        )
        epub_entry = f"Stored EPUB copy ({epub_link})"
        assert raw_prompt.index(epub_entry) < raw_prompt.index(plain_text_entry)
    else:
        assert PROJECT_TEXT_EPUB_FILE_NAME not in raw_prompt

    prompt = strip_ansi_codes(raw_prompt)
    assert "Project text (2 lines)" in prompt
    assert "Generated sound segments (3 files, deleted from disk)" in prompt
    assert "Press [Y] to confirm" in prompt
    assert record["clears"] == [] and record["deletes"] == []


def test_clear_text_failure_before_removal_keeps_audio(monkeypatch) -> None:
    # If the text couldn't be removed, nothing changed, so the audio stays.
    record = run_clear_text(monkeypatch, confirm=True, clear_error="Disk error", clears=False)

    assert record["deletes"] == []
    assert record["errors"] == ["Disk error"]


def test_clear_text_cleanup_failure_still_deletes_audio(monkeypatch) -> None:
    # Once the text is gone its audio is outdated, even if later cleanup failed.
    record = run_clear_text(monkeypatch, confirm=True, clear_error="Couldn't delete images")

    assert record["deletes"] == [[Path(f"{i}.flac") for i in range(3)]]
    assert record["errors"] == ["Couldn't delete images"]
    assert record["feedback"] == []


def test_text_menu_word_substitutions_item_launches_editor_directly(monkeypatch) -> None:
    # Selecting "Word substitutions" runs the editor with no intermediate
    # submenu, and the Text menu stays open afterward (handler is falsy).
    state = cast(State, SimpleNamespace(project=SimpleNamespace(
        phrase_groups=[object()],
        book=SimpleNamespace(text_source_kind="plain_text"),
        dir_path="",
        word_substitutions={},
    )))
    captured_items: list[MenuItem] = []
    monkeypatch.setattr(
        text_menu_module.MenuUtil,
        "menu",
        lambda state, heading, items, **kwargs: captured_items.extend(items(state)),
    )
    launched: list[object] = []
    monkeypatch.setattr(text_menu_module, "WordSubstitutionsApp", lambda s: s)
    monkeypatch.setattr(
        text_menu_module,
        "run_content_textual_app",
        lambda app: launched.append(app) or ContentAppCompleted(EditorSaved()),
    )

    TextMenu.menu(state)
    item = captured_items[-2]
    assert item.label is text_menu_module.make_subst_label

    assert not item.handler(state, item)
    assert launched == [state]


def test_edit_word_substitutions_reports_nothing_on_saved(monkeypatch) -> None:
    errors: list[str] = []
    monkeypatch.setattr(
        text_menu_module, "WordSubstitutionsApp", lambda *_args, **_kwargs: object()
    )
    monkeypatch.setattr(
        text_menu_module,
        "run_content_textual_app",
        lambda _: ContentAppCompleted(EditorSaved()),
    )
    monkeypatch.setattr(text_menu_module.ask, "ask_error", errors.append)

    TextMenu.edit_word_substitutions(make_state())
    assert errors == []


def test_edit_word_substitutions_reports_save_failure(monkeypatch) -> None:
    errors: list[str] = []
    monkeypatch.setattr(
        text_menu_module, "WordSubstitutionsApp", lambda *_args, **_kwargs: object()
    )
    monkeypatch.setattr(
        text_menu_module,
        "run_content_textual_app",
        lambda _: ContentAppCompleted(EditorSaveFailed("Save failed: disk full")),
    )
    monkeypatch.setattr(text_menu_module.ask, "ask_error", errors.append)

    TextMenu.edit_word_substitutions(make_state())

    assert errors == ["Save failed: disk full"]


def test_edit_word_substitutions_reports_launch_failure(monkeypatch) -> None:
    errors: list[str] = []
    monkeypatch.setattr(
        text_menu_module, "WordSubstitutionsApp", lambda *_args, **_kwargs: object()
    )
    monkeypatch.setattr(
        text_menu_module,
        "run_content_textual_app",
        lambda _: ContentAppUnavailable("Unsupported terminal"),
    )
    monkeypatch.setattr(text_menu_module.ask, "ask_error", errors.append)

    TextMenu.edit_word_substitutions(make_state())

    assert errors == ["Unsupported terminal"]
