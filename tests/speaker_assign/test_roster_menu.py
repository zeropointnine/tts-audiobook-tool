import os
from types import SimpleNamespace
from typing import cast

import pytest

from tts_audiobook_tool import app_support
from tts_audiobook_tool.app_types.phrase import Reason
from tts_audiobook_tool.constants import COL_DEFAULT, COL_DIM, COL_ERROR
from tts_audiobook_tool.menus.speaker_assign import speaker_assign_menu
from tts_audiobook_tool.menus.speaker_assign import roster_menu as roster_menu_module
from tts_audiobook_tool.menus.speaker_assign.roster_menu import create_roster, roster_menu
from tts_audiobook_tool.menus.speaker_assign.speaker_assign_menu import SpeakerAssignMenu
from tts_audiobook_tool.menus.menu_util import MenuSubheader, MenuUtil
from tts_audiobook_tool.speaker_assign.llm_request_util import LlmRequestResult, LlmRequestUtil
from tts_audiobook_tool.speaker_assign.roster import Roster, RosterFile
from tts_audiobook_tool.speaker_assign.roster_util import NormalizedRoster, RosterUtil
from tts_audiobook_tool.speaker_assign.speaker_assign_file_util import SpeakerAssignFileUtil
from tts_audiobook_tool.speaker_assign.utterance_util import UtteranceUtil
from tts_audiobook_tool.state import State
from tts_audiobook_tool.text_util import strip_ansi_codes
from tests.speaker_assign.speaker_assign_test_support import DIALOG, make_book


@pytest.mark.parametrize("status", ["current", "stale", "unreadable", "missing"])
def test_roster_menu_labels_mark_only_known_stale_data(monkeypatch, status):
    # Step 1 and the results subheader are marked; the step 1 submenu explains
    # the asterisk before the user selects an action. Missing or unreadable
    # rosters aren't marked.
    book = make_book([('"Hello."', Reason.PHRASE_QUOTE_END, DIALOG)])
    book.segmentation_settings = book.segmentation_settings._replace(dialog_segmentation=True)
    hashes = ("old text",) if status == "stale" else UtteranceUtil.section_text_hashes(book)
    roster = RosterFile(Roster(()), section_text_hashes=hashes)
    state = cast(State, SimpleNamespace(project=SimpleNamespace(
        book=book, dir_path="unused", phrase_groups=book.flat_phrase_groups,
    )))
    monkeypatch.setattr(SpeakerAssignFileUtil, "has_roster", lambda _: status != "missing")
    monkeypatch.setattr(SpeakerAssignFileUtil, "load_roster_file", lambda _: (
        "Cannot load roster" if status in ("unreadable", "missing") else roster
    ))
    menus = {}

    def capture_menu(state, *, heading, items, subheading=None, **kwargs):
        assert kwargs["breadcrumb"] == heading
        menus[heading] = (items(state) if callable(items) else items, subheading)

    def check_notice(heading):
        _, subheading = menus[heading]
        text = subheading(state) if callable(subheading) else subheading
        notice = "* This roster was generated from a different version of the text."
        assert (notice in strip_ansi_codes(text or "")) == (status == "stale")

    monkeypatch.setattr(MenuUtil, "menu", capture_menu)
    SpeakerAssignMenu.menu(state)

    items, _ = menus["Auto-identify characters"]
    marker = f"{COL_ERROR}*" if status == "stale" else ""
    expected_step = (
        "Step 1: Character roster" if status == "missing" else
        f"Step 1: Character roster {COL_DIM}(completed{marker}{COL_DIM})"
    )
    assert items[0].label(state) == expected_step
    assert len(items) == (3 if status == "missing" else 6)
    items[0].handler(state, items[0])
    check_notice("Character roster")
    # An existing roster (even an unreadable one) can be replaced or cleared
    roster_items, _ = menus["Character roster"]
    assert [item.label for item in roster_items] == (["Start"] if status == "missing" else ["Start over", "Clear"])
    if status != "missing":
        # The results views sit directly in this menu, under a marked subheader
        subheader, *views = items[3:]
        assert isinstance(subheader, MenuSubheader)
        assert subheader.label(state) == "Character/dialog results" + marker
        assert [strip_ansi_codes(item.label) for item in views] == ["Summary", "Expanded (possible spoilers)"]


@pytest.mark.parametrize("dialog_segmentation", [False, True])
@pytest.mark.parametrize("has_dialog", [False, True])
def test_step_one_checks_dialog_segmentation_on_selection(monkeypatch, dialog_segmentation, has_dialog):
    # The import setting controls the gate; the warning appears only after selection.
    book = make_book([('"Hello."', Reason.PHRASE_QUOTE_END, has_dialog)])
    book.segmentation_settings = book.segmentation_settings._replace(dialog_segmentation=dialog_segmentation)
    state = cast(State, SimpleNamespace(project=SimpleNamespace(
        book=book, dir_path="unused", phrase_groups=book.flat_phrase_groups,
    )))
    monkeypatch.setattr(SpeakerAssignFileUtil, "has_roster", lambda _: False)
    captured = []
    warnings = []
    opened = []
    monkeypatch.setattr(MenuUtil, "menu", lambda *args, **kwargs: captured.append(kwargs))
    monkeypatch.setattr(speaker_assign_menu.ask, "ask_enter_to_continue", warnings.append)
    monkeypatch.setattr(speaker_assign_menu, "roster_menu", opened.append)

    SpeakerAssignMenu.menu(state)

    menu = captured[0]
    assert "imported without dialog segmentation" not in menu["subheading"]
    assert "Re-import it" not in menu["subheading"]
    assert "Requires text imported with dialog segmentation enabled." not in menu["subheading"]
    assert not warnings
    step_one = menu["items"](state)[0]
    expected_label = "Step 1: Character roster"
    if not dialog_segmentation:
        expected_label += f" {COL_DIM}(requires dialog segmentation)"
    assert step_one.label(state) == expected_label

    step_one.handler(state, step_one)

    if dialog_segmentation:
        assert opened == [state]
        assert not warnings
        if not has_dialog:
            assert f"{COL_ERROR}No dialog found in the project text." in menu["subheading"]
    else:
        assert not opened
        assert warnings == [
            f"{COL_ERROR}The text was imported without dialog segmentation.\n"
            "Re-import it with dialog segmentation enabled (Text > Replace text).\n"
        ]
        if not has_dialog:
            assert menu["subheading"] == speaker_assign_menu.SPEAKER_ASSIGN_DESC


@pytest.mark.parametrize("has_assignments", [False, True])
def test_roster_menu_omits_discard_notice(monkeypatch, tmp_path, has_assignments):
    # The description omits the discard warning regardless of saved step-2 data.
    book = make_book([('"Hello."', Reason.PHRASE_QUOTE_END, DIALOG)])
    state = cast(State, SimpleNamespace(project=SimpleNamespace(book=book, dir_path=str(tmp_path))))
    if has_assignments:
        path = tmp_path / "attributions.json"
        path.write_text("{}", encoding="utf-8")
    else:
        path = tmp_path / "missing.json"
    monkeypatch.setattr(SpeakerAssignFileUtil, "attributions_path", lambda _: str(path))
    captured = []
    monkeypatch.setattr(MenuUtil, "menu", lambda *args, **kwargs: captured.append(kwargs["subheading"]))

    roster_menu(state)

    subheading = captured[0](state) if callable(captured[0]) else captured[0]
    notice = "Re-creating the roster discards any dialog assignments from step 2."
    assert notice not in subheading


def test_stale_notice_disappears_after_clearing_roster(monkeypatch, tmp_path):
    # Clear leaves the user in Step 1; its next redraw must reflect the deletion.
    book = make_book([('"Hello."', Reason.PHRASE_QUOTE_END, DIALOG)])
    project_dir = str(tmp_path)
    state = cast(State, SimpleNamespace(project=SimpleNamespace(book=book, dir_path=project_dir)))
    roster = RosterFile(Roster(()), section_text_hashes=("old text",))
    assert not SpeakerAssignFileUtil.save_roster_file(project_dir, roster)
    monkeypatch.setattr(roster_menu_module.ask, "ask_confirm", lambda *, echo_yes: True)

    def clear_and_redraw(state, *, items, subheading, **kwargs):
        notice = "* This roster was generated from a different version of the text."
        assert notice in strip_ansi_codes(subheading(state))
        clear = next(item for item in items(state) if item.label == "Clear")
        assert clear.handler(state, clear) is None
        assert notice not in strip_ansi_codes(subheading(state))

    monkeypatch.setattr(MenuUtil, "menu", clear_and_redraw)
    roster_menu(state)


@pytest.mark.parametrize("outcome, expected", [
    ("success", ["done"]),
    ("error", []),
    ("bad_reply", []),
    ("cancelled", []),
])
def test_create_roster_outcome_sound(monkeypatch, tmp_path, outcome, expected):
    # Only a saved roster plays a sound (done); request/reply errors and a user cancel play nothing.
    book = make_book([('"Hello."', Reason.PHRASE_QUOTE_END, DIALOG)])
    state = cast(State, SimpleNamespace(
        prefs=None, project=SimpleNamespace(book=book, dir_path=str(tmp_path)),
    ))
    printed: list[str] = []
    monkeypatch.setattr(roster_menu_module, "printt", lambda s="": printed.append(s))
    played: list[str] = []
    monkeypatch.setattr(app_support, "play_done_sound", lambda: played.append("done"))
    monkeypatch.setattr(app_support, "play_fatal_gen_sound", lambda: played.append("error"))
    monkeypatch.setattr(roster_menu_module, "print_llm_info", lambda _: None)
    monkeypatch.setattr(roster_menu_module, "print_characters_info", lambda _: False)
    monkeypatch.setattr(roster_menu_module.ask, "ask_error", lambda *_: None)
    monkeypatch.setattr(roster_menu_module.ask, "ask_enter_to_continue", lambda *_: None)
    monkeypatch.setattr(LlmRequestUtil, "make_session", lambda *_: None)
    monkeypatch.setattr(LlmRequestUtil, "describe_llm", lambda _: {})
    monkeypatch.setattr(LlmRequestUtil, "describe_error", lambda *_: "error")
    monkeypatch.setattr(SpeakerAssignFileUtil, "save_roster_file", lambda *_: "")
    monkeypatch.setattr(RosterUtil, "normalize_roster", lambda _: NormalizedRoster(Roster(())))
    reply = "not json" if outcome == "bad_reply" else '{"characters": []}'
    result = LlmRequestResult(
        reply=reply, reasoning="", elapsed=1.0,
        cancelled=outcome == "cancelled",
        error=RuntimeError("boom") if outcome == "error" else None,
        finish_reason="stop", output_tokens=12_345,
    )
    monkeypatch.setattr(LlmRequestUtil, "send_cancellable", lambda *_, **__: result)

    saved = create_roster(state)

    assert played == expected
    # Only a saved roster reports success (which exits the step's menu)
    assert saved == (outcome == "success")
    summary = f"{COL_DEFAULT}Done: {COL_DIM}12K output tokens, 12345 t/s, elapsed: 1s"
    assert (summary in printed) == (outcome in ("success", "bad_reply"))


@pytest.mark.parametrize("reasoning, output_tokens, reasoning_tokens, expected", [
    ("r" * 1_234, 12_345, 9_135, "12K output tokens (9.1K reasoning)"),
    ("r" * 1_234, 12_345, None,
     "12K output tokens (~0.3K reasoning)"),
    ("", 12_345, None, "12K output tokens"),
    ("", 12_345, 9_135, "12K output tokens (9.1K reasoning)"),
    ("", 12_345, 0, "12K output tokens"),
    ("r" * 1_234, 12_345, 0, "12K output tokens (0.0K reasoning)"),
    ("", 0, None, "0.0K output tokens"),
    ("", None, None, "~0.2K output tokens"),
    ("r" * 1_234, None, None, "~0.5K output tokens (~0.3K reasoning)"),
    ("", None, 9_135, "~9.3K output tokens (9.1K reasoning)"),
    ("r" * 1_234, None, 9_135, "~9.3K output tokens (9.1K reasoning)"),
    ("", None, 0, "~0.2K output tokens"),
])
def test_format_output_usage(reasoning, output_tokens, reasoning_tokens, expected):
    # Reported usage wins; missing counts use explicit estimates from visible text.
    result = LlmRequestResult(
        reply="a" * 766, reasoning=reasoning, elapsed=94,
        output_tokens=output_tokens, reasoning_tokens=reasoning_tokens,
    )
    assert roster_menu_module.format_output_usage(result) == expected


def test_format_output_usage_appends_rate_when_elapsed_given():
    # The Done line shows generation rate next to the token counts; without
    # elapsed the output is unchanged (the rate needs a positive duration).
    result = LlmRequestResult(reply="", reasoning="", elapsed=49, output_tokens=12_345)
    assert roster_menu_module.format_output_usage(result, elapsed=49) == "12K output tokens, 252 t/s"
    assert roster_menu_module.format_output_usage(result) == "12K output tokens"


@pytest.mark.parametrize("confirmed", [False, True])
def test_clear_roster_deletes_roster_and_dependents_after_confirmation(monkeypatch, tmp_path, confirmed):
    # Clearing step 1 also discards step 2's results and step 3's voice
    # mappings (both keyed by the roster's character ids), only once confirmed.
    state = cast(State, SimpleNamespace(project=SimpleNamespace(dir_path=str(tmp_path))))
    paths = [SpeakerAssignFileUtil.roster_path(str(tmp_path)), *write_dependents(tmp_path)]
    with open(paths[0], "w", encoding="utf-8") as file:
        file.write("{}")
    printed: list[str] = []
    feedback: list[str] = []
    monkeypatch.setattr(roster_menu_module, "printt", lambda s="": printed.append(s))
    monkeypatch.setattr(roster_menu_module.ask, "ask_confirm", lambda *, echo_yes: confirmed)
    monkeypatch.setattr(roster_menu_module, "print_feedback", lambda s, **_: feedback.append(s))

    roster_menu_module.clear_roster(state)

    assert any("Dialog assignments from step 2" in line for line in printed)
    assert any("Voice mappings from step 3" in line for line in printed)
    assert [os.path.exists(path) for path in paths] == [not confirmed] * 3
    assert feedback == (["Roster cleared"] if confirmed else [])


def write_dependents(tmp_path) -> list[str]:
    """Writes placeholder step 2 and 3 files; returns their paths."""
    paths = [SpeakerAssignFileUtil.attributions_path(str(tmp_path)), SpeakerAssignFileUtil.voices_path(str(tmp_path))]
    os.makedirs(SpeakerAssignFileUtil.dir_path(str(tmp_path)), exist_ok=True)
    for path in paths:
        with open(path, "w", encoding="utf-8") as file:
            file.write("{}")
    return paths


def test_regenerated_roster_discards_dialog_assignments_and_voice_mappings(monkeypatch, tmp_path):
    # A new roster may use different character ids, so step 2 and step 3 data
    # are both discarded once it's saved.
    book = make_book([('"Hello."', Reason.PHRASE_QUOTE_END, DIALOG)])
    state = cast(State, SimpleNamespace(prefs=None, project=SimpleNamespace(book=book, dir_path=str(tmp_path))))
    paths = write_dependents(tmp_path)
    printed: list[str] = []
    monkeypatch.setattr(roster_menu_module, "printt", lambda s="": printed.append(s))
    monkeypatch.setattr(roster_menu_module, "print_llm_info", lambda _: None)
    monkeypatch.setattr(roster_menu_module, "print_characters_info", lambda _: False)
    monkeypatch.setattr(app_support, "play_done_sound", lambda: None)
    monkeypatch.setattr(LlmRequestUtil, "make_session", lambda *_: None)
    monkeypatch.setattr(LlmRequestUtil, "describe_llm", lambda _: {})
    monkeypatch.setattr(SpeakerAssignFileUtil, "save_roster_file", lambda *_: "")
    monkeypatch.setattr(RosterUtil, "normalize_roster", lambda _: NormalizedRoster(Roster(())))
    result = LlmRequestResult(reply='{"characters": []}', reasoning="", elapsed=1.0, finish_reason="stop")
    monkeypatch.setattr(LlmRequestUtil, "send_cancellable", lambda *_, **__: result)

    create_roster(state)

    assert not any(os.path.exists(path) for path in paths)
    assert not any("Discarded" in line for line in printed)


@pytest.mark.parametrize("existing", ["nothing", "roster", "dependents"])
def test_roster_replacement_is_confirmed_only_when_data_would_be_lost(monkeypatch, tmp_path, existing):
    # Starting step 1 asks first (in place, under the menu) only when it would
    # replace a roster or discard step 2/3 data, listing what would be lost.
    state = cast(State, SimpleNamespace(project=SimpleNamespace(dir_path=str(tmp_path))))
    if existing == "dependents":
        write_dependents(tmp_path)
    monkeypatch.setattr(SpeakerAssignFileUtil, "has_roster", lambda _: existing == "roster")
    printed: list[str] = []
    echoed: list[bool] = []
    monkeypatch.setattr(roster_menu_module, "printt", lambda s="": printed.append(s))
    monkeypatch.setattr(roster_menu_module.ask, "ask_confirm", lambda *, echo_yes: echoed.append(echo_yes) or False)

    confirmed = roster_menu_module.confirm_roster_replacement(state)

    assert confirmed == (existing == "nothing")
    assert echoed == ([] if existing == "nothing" else [True])
    assert any("already exists" in line for line in printed) == (existing == "roster")
    assert any("Voice mappings from step 3" in line for line in printed) == (existing == "dependents")
