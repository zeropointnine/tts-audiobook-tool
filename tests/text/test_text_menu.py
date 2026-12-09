from types import SimpleNamespace
from typing import cast

import pytest

import tts_audiobook_tool.menus.text_menu as text_menu_module
from tts_audiobook_tool.app_types import SegmentationStrategy
from tts_audiobook_tool.constants import COL_DIM
from tts_audiobook_tool.constants_hints import HINT_DIALOG_VOICE, HINT_TOLERANCE_FIRST_CLASS
from tts_audiobook_tool.menus.menu_util import MenuItem, MenuSubheader
from tts_audiobook_tool.menus.text_menu import TextMenu, on_select_import
from tts_audiobook_tool.menus.voice.voice_menu_shared import VoiceMenuShared
from tts_audiobook_tool.state import State
from tts_audiobook_tool.text_ops.epub_extractor import EpubImportResult
from tts_audiobook_tool.text_util import strip_ansi_codes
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
def test_text_menu_word_substitutions_last_under_other(monkeypatch, has_text) -> None:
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

    if has_text:
        assert captured_items[-4].label == "View/edit text lines"
        assert isinstance(captured_items[-3], MenuSubheader)
        assert captured_items[-3].label == "Other"
        assert captured_items[-2].label is TextMenu.make_book_title_label
        assert captured_items[-1].label is text_menu_module.make_subst_label
    else:
        assert all(item.label is not text_menu_module.make_subst_label for item in captured_items)


def test_text_menu_offers_reapply_formatting_only_for_epub_text(monkeypatch) -> None:
    # The re-apply action needs an EPUB source; it sits under "Other", before
    # word substitutions (which stay last).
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
    assert epub_labels[-2] == "Re-apply formatting and images from EPUB"
    assert epub_labels[-1] is text_menu_module.make_subst_label
    assert "Re-apply formatting and images from EPUB" not in labels_for("plain_text")


@pytest.mark.parametrize("title", ["", "My Book"])
def test_book_title_label(title) -> None:
    state = cast(State, SimpleNamespace(project=SimpleNamespace(book=SimpleNamespace(title=title))))

    label = TextMenu.make_book_title_label(state)

    assert strip_ansi_codes(label) == f"Book title (currently: {title or 'none'})"
    if not title:
        assert f"{COL_DIM}none" in label


@pytest.mark.parametrize(
    "current, response, expected, saved",
    [
        ("", "My Book", "My Book", True),
        ("Old Title", "New Title", "New Title", True),
        ("Old Title", "/clear", "", True),
        ("Old Title", "", "Old Title", False),
        ("Old Title", "Old Title", "Old Title", False),
        ("", "/clear", "", False),
    ],
)
def test_edit_book_title(monkeypatch, current, response, expected, saved) -> None:
    # Editing preserves case, prefills the title, and only persists actual changes.
    state = cast(State, SimpleNamespace(project=SimpleNamespace(book=SimpleNamespace(title=current))))
    saves = []
    feedback = []

    def ask_input(message, *, lower, prefill):
        assert message == "Enter book title" + (f" {COL_DIM}(or /clear)" if current else "") + ": "
        assert lower is False
        assert prefill == current
        return response

    monkeypatch.setattr(text_menu_module.ask, "ask_input", ask_input)
    monkeypatch.setattr(
        text_menu_module.ProjectTextIOUtil, "save_book",
        lambda project: saves.append(project.book.title) or "",
    )
    monkeypatch.setattr(text_menu_module, "print_feedback", feedback.append)

    TextMenu.edit_book_title(state)

    assert state.project.book.title == expected
    assert saves == ([expected] if saved else [])
    assert feedback == (["Title set"] if saved else [])


def test_edit_book_title_save_failure_restores_title(monkeypatch) -> None:
    state = cast(State, SimpleNamespace(project=SimpleNamespace(book=SimpleNamespace(title="Old Title"))))
    errors = []
    feedback = []
    monkeypatch.setattr(text_menu_module.ask, "ask_input", lambda *args, **kwargs: "New Title")
    monkeypatch.setattr(text_menu_module.ProjectTextIOUtil, "save_book", lambda _: "Disk full")
    monkeypatch.setattr(text_menu_module.ask, "ask_error", errors.append)
    monkeypatch.setattr(text_menu_module, "print_feedback", feedback.append)

    TextMenu.edit_book_title(state)

    assert state.project.book.title == "Old Title"
    assert errors == ["Disk full"]
    assert feedback == []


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


@pytest.mark.parametrize("source_kind", ["manual", "text", "epub"])
def test_text_import_shows_tolerance_hint_for_first_class_language(
    monkeypatch, source_kind: str
) -> None:
    hint_calls: list[tuple[object, object, bool]] = []
    phrase_groups = [object()]
    segmentation_settings = SimpleNamespace(
        language_code="en",
        max_words_per_segment=40,
        strategy=SegmentationStrategy.SENTENCE,
        dialog_segmentation=False,
    )
    project = SimpleNamespace(
        sound_segments=SimpleNamespace(num_generated=lambda: 0, delete_all=lambda: None),
        max_words=40,
        segmentation_strategy=SegmentationStrategy.SENTENCE,
        language_code="en",
        dialog_segmentation=False,
        dir_path="/tmp/project",
        markers=set(),
        word_substitutions={},
        has_multiple_book_sections=lambda: False,
        book=SimpleNamespace(segmentation_settings=segmentation_settings),
    )
    prefs = object()
    state = cast(
        State,
        SimpleNamespace(
            project=project,
            prefs=prefs,
        ),
    )

    monkeypatch.setattr(text_menu_module, "printt", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        text_menu_module.MenuUtil, "print_screen_heading", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(text_menu_module.ask, "ask_enter_to_continue", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        text_menu_module.hints,
        "show_hint_if_necessary",
        lambda actual_prefs, hint, and_prompt=False: hint_calls.append(
            (actual_prefs, hint, and_prompt)
        ),
    )
    monkeypatch.setattr(
        text_menu_module.ProjectTextIOUtil,
        "set_phrase_groups_and_save",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        text_menu_module.ProjectTextIOUtil,
        "set_phrase_groups_chapters_and_save",
        lambda *args, **kwargs: None,
    )

    if source_kind == "manual":
        monkeypatch.setattr(
            text_menu_module.ask_phrase_groups,
            "get_from_std_in",
            lambda *args, **kwargs: (phrase_groups, "Raw text"),
        )
    elif source_kind == "text":
        monkeypatch.setattr(
            text_menu_module.ask_phrase_groups,
            "get_from_text_file",
            lambda *args, **kwargs: (phrase_groups, "Raw text", "Title"),
        )
    else:
        epub_result = EpubImportResult(
            phrase_groups=cast(list, phrase_groups),
            raw_text="Raw text",
            section_start_indices=[0],
            chapters=[],
            book_title="Title",
        )
        monkeypatch.setattr(text_menu_module.EpubMenuUtil, "ask_epub_path", lambda _: "/tmp/book.epub")
        monkeypatch.setattr(
            text_menu_module.EpubMenuUtil,
            "import_epub",
            lambda **kwargs: epub_result,
        )
        monkeypatch.setattr(text_menu_module.EpubMenuUtil, "print_import_info", lambda _: None)
        monkeypatch.setattr(
            text_menu_module.EpubExtractor,
            "copy_epub_to_project",
            lambda *args, **kwargs: "",
        )
        monkeypatch.setattr(text_menu_module.text_util, "make_terminal_hyperlink", lambda *args, **kwargs: "raw.txt")

    on_select_import(state, MenuItem("Import", lambda *_: None, data=source_kind))

    assert hint_calls == [(prefs, HINT_TOLERANCE_FIRST_CLASS, False)]


def test_text_import_does_not_show_tolerance_hint_for_other_language(monkeypatch) -> None:
    hint_calls: list[object] = []
    project = SimpleNamespace(
        sound_segments=SimpleNamespace(num_generated=lambda: 0, delete_all=lambda: None),
        max_words=40,
        segmentation_strategy=SegmentationStrategy.SENTENCE,
        language_code="fr",
        dialog_segmentation=False,
        dir_path="/tmp/project",
        markers=set(),
        word_substitutions={},
        has_multiple_book_sections=lambda: False,
        book=SimpleNamespace(
            segmentation_settings=SimpleNamespace(
                language_code="fr",
                max_words_per_segment=40,
                strategy=SegmentationStrategy.SENTENCE,
                dialog_segmentation=False,
            )
        ),
    )
    state = cast(
        State,
        SimpleNamespace(
            project=project,
            prefs=object(),
        ),
    )
    monkeypatch.setattr(
        text_menu_module.ask_phrase_groups,
        "get_from_std_in",
        lambda *args, **kwargs: ([object()], "Raw text"),
    )
    monkeypatch.setattr(
        text_menu_module.ProjectTextIOUtil,
        "set_phrase_groups_and_save",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(text_menu_module, "printt", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        text_menu_module.MenuUtil, "print_screen_heading", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(text_menu_module.ask, "ask_enter_to_continue", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        text_menu_module.hints,
        "show_hint_if_necessary",
        lambda *args, **kwargs: hint_calls.append(args),
    )

    on_select_import(state, MenuItem("Import", lambda *_: None, data="manual"))

    assert hint_calls == []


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
        dir_path="/tmp/project",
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


def run_dialog_import(
    monkeypatch, state: State, answers: list[bool],
) -> dict[str, list]:
    """Run the manual import, answering yes/no prompts in order; records output."""
    record: dict[str, list] = {"printed": [], "prompts": [], "hints": [], "book_saves": []}
    project = cast(SimpleNamespace, state.project)
    remaining = list(answers)

    def fake_confirm(message: str, *, echo_yes: bool) -> bool:
        record["prompts"].append(strip_ansi_codes(message))
        return remaining.pop(0)

    monkeypatch.setattr(text_menu_module.ask, "ask_confirm", fake_confirm)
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
    assert not remaining
    return record


@pytest.mark.parametrize(
    ("dialog_segmentation", "dialog_line_count"),
    [(False, 0), (True, 0), (True, 2)],
)
def test_import_summary_reports_dialog_lines_and_prompts_only_when_found(
    monkeypatch, dialog_segmentation: bool, dialog_line_count: int,
) -> None:
    # Dialog is no longer assigned a voice on import: the summary reports the
    # detected lines, and the voice-2 assignment is an opt-in prompt (declined
    # here, which leaves voices as they were).
    from tts_audiobook_tool.constants import COL_ACCENT, COL_DEFAULT

    state, project = make_dialog_import_state(dialog_segmentation, dialog_line_count)
    record = run_dialog_import(monkeypatch, state, [False] if dialog_line_count else [])

    assert f"{COL_DEFAULT}- Dialog segmentation:{COL_ACCENT} {dialog_segmentation}" in record["printed"]
    detected = [line for line in record["printed"] if strip_ansi_codes(line).startswith("  Dialog lines detected:")]
    assert detected == (
        [f"{COL_DEFAULT}  Dialog lines detected:{COL_ACCENT} {dialog_line_count}"] if dialog_segmentation else []
    )
    if dialog_line_count:
        assert record["prompts"][0].startswith(f"Assign the {dialog_line_count} dialog lines to voice sample 2?")
    assert [group.voice_index for group in project.phrase_groups] == [0] * (1 + dialog_line_count)
    assert record["book_saves"] == [] and project.save_calls == []
    assert (HINT_DIALOG_VOICE in record["hints"]) is bool(dialog_line_count)


def test_accepting_dialog_voice_prompt_assigns_voice_2(monkeypatch) -> None:
    # Accepting assigns only the dialog lines to voice sample 2 (index 1) and
    # saves the text; no further prompt follows.
    state, project = make_dialog_import_state(True, 2)
    record = run_dialog_import(monkeypatch, state, [True])

    assert [group.voice_index for group in project.phrase_groups] == [0, 1, 1]
    assert record["book_saves"] == [project]
    assert len(record["prompts"]) == 1
    assert project.save_calls == []


def test_dialog_voice_prompt_rolls_back_when_saving_fails(monkeypatch) -> None:
    # In-memory voices must match the file on disk after a failed save.
    state, project = make_dialog_import_state(True, 1)
    errors: list[str] = []
    monkeypatch.setattr(text_menu_module.ask, "ask_error", errors.append)
    monkeypatch.setattr(text_menu_module.ProjectTextIOUtil, "save_book", lambda project: "disk full")
    monkeypatch.setattr(text_menu_module.ask, "ask_confirm", lambda message, *, echo_yes: True)
    monkeypatch.setattr(text_menu_module, "printt", lambda *args, **kwargs: None)

    text_menu_module.ask_assign_dialog_voice(state, 1)

    assert [group.voice_index for group in project.phrase_groups] == [0, 0]
    assert errors == ["disk full"]


def make_import_project(
    *,
    num_files: int = 0,
    markers: set[int] | None = None,
    substitutions: dict[str, str] | None = None,
    multi_section: bool = False,
) -> SimpleNamespace:
    """Build a fake project for exercising the text-import confirmation."""
    return SimpleNamespace(
        sound_segments=SimpleNamespace(
            num_generated=lambda: num_files, delete_all=lambda: None
        ),
        max_words=40,
        segmentation_strategy=SegmentationStrategy.SENTENCE,
        language_code="en",
        dialog_segmentation=False,
        dir_path="/tmp/project",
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


def run_manual_import(
    monkeypatch, project: SimpleNamespace, *, confirm_answer: bool
) -> dict:
    """Run the manual-import route, recording confirmation and commit calls."""
    confirm_calls: list[str] = []
    delete_calls: list[bool] = []
    commit_calls: list[dict] = []

    def fake_confirm(message: str, *, echo_yes: bool) -> bool:
        confirm_calls.append(message)
        return confirm_answer

    project.sound_segments.delete_all = lambda: delete_calls.append(True)
    monkeypatch.setattr(text_menu_module.ask, "ask_confirm", fake_confirm)
    monkeypatch.setattr(
        text_menu_module.ask_phrase_groups,
        "get_from_std_in",
        lambda *args, **kwargs: ([SimpleNamespace(voice_index=0)], "Raw text"),
    )
    monkeypatch.setattr(
        text_menu_module.ProjectTextIOUtil,
        "set_phrase_groups_and_save",
        lambda project, **kwargs: commit_calls.append(kwargs),
    )
    monkeypatch.setattr(text_menu_module, "printt", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        text_menu_module.MenuUtil, "print_screen_heading", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        text_menu_module.ask, "ask_enter_to_continue", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        text_menu_module.hints, "show_hint_if_necessary", lambda *args, **kwargs: None
    )

    state = cast(
        State,
        SimpleNamespace(
            project=project,
            prefs=object(),
        ),
    )
    on_select_import(state, MenuItem("Import", lambda *_: None, data="manual"))

    return {
        "confirm_calls": confirm_calls,
        "delete_calls": delete_calls,
        "commit_calls": commit_calls,
    }


def test_text_import_confirmation_notes_kept_substitutions(monkeypatch) -> None:
    # Substitutions are not invalidated, but get a dim note when the prompt shows anyway
    project = make_import_project(
        num_files=0,
        markers={1, 2},
        substitutions={"Ariekei": "AriaKay"},
    )

    captured = run_manual_import(monkeypatch, project, confirm_answer=True)

    assert len(captured["confirm_calls"]) == 1
    raw_message = captured["confirm_calls"][0]
    assert f"{COL_DIM}Note: Word substitutions (1 item) will be preserved" in raw_message
    assert strip_ansi_codes(raw_message) == (
        "Replacing project text will invalidate the following:\n"
        "- Section markers (2 items)\n"
        "Note: Word substitutions (1 item) will be preserved\n"
        "\n"
        "Are you sure? "
    )
    assert captured["delete_calls"] == [True]
    assert len(captured["commit_calls"]) == 1


def test_text_import_confirmation_lists_all_invalidated_categories(monkeypatch) -> None:
    project = make_import_project(num_files=3, markers={1})

    captured = run_manual_import(monkeypatch, project, confirm_answer=True)

    message = strip_ansi_codes(captured["confirm_calls"][0])
    assert message == (
        "Replacing project text will invalidate the following:\n"
        "- Generated sound segments (3 files, deleted from disk)\n"
        "- Section markers (1 item)\n"
        "\n"
        "Are you sure? "
    )
    assert captured["delete_calls"] == [True]


def test_text_import_does_not_confirm_when_only_substitutions_exist(monkeypatch) -> None:
    # Substitutions alone don't warrant a prompt since nothing would be invalidated
    project = make_import_project(substitutions={"a": "b", "c": "d"})

    captured = run_manual_import(monkeypatch, project, confirm_answer=True)

    assert captured["confirm_calls"] == []
    assert len(captured["commit_calls"]) == 1


def test_text_import_confirmation_uses_split_points_label_for_multi_section(
    monkeypatch,
) -> None:
    project = make_import_project(num_files=0, markers={1, 2}, multi_section=True)

    captured = run_manual_import(monkeypatch, project, confirm_answer=True)

    assert "- Split points (2 items)" in strip_ansi_codes(captured["confirm_calls"][0])


def test_text_import_declined_confirmation_skips_import(monkeypatch) -> None:
    project = make_import_project(num_files=2)

    captured = run_manual_import(monkeypatch, project, confirm_answer=False)

    assert len(captured["confirm_calls"]) == 1
    assert captured["delete_calls"] == []
    assert captured["commit_calls"] == []


def test_text_import_does_not_confirm_when_nothing_to_invalidate(monkeypatch) -> None:
    project = make_import_project()

    captured = run_manual_import(monkeypatch, project, confirm_answer=True)

    assert captured["confirm_calls"] == []
    assert len(captured["commit_calls"]) == 1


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
    item = captured_items[-1]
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
