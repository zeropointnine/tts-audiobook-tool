import json
from types import SimpleNamespace
from typing import cast

import pytest

import tts_audiobook_tool.ask as ask_module
import tts_audiobook_tool.menus.project_menu as project_menu_module
from tts_audiobook_tool.app_types import Strictness
from tts_audiobook_tool.constants_hints import HINT_TOLERANCE_FIRST_CLASS
from tts_audiobook_tool.menus.menu_util import MenuItem
from tts_audiobook_tool.menus.project_menu import ProjectMenu, on_close_project, on_language
from tts_audiobook_tool.prefs import Prefs
from tts_audiobook_tool.project import Project
from tts_audiobook_tool.state import State
from tts_audiobook_tool.tts_models.tts_model_type import TtsModelType


class SaveableProject(SimpleNamespace):
    save_count: int = 0

    def get_tts_model_type(self) -> TtsModelType:
        return TtsModelType.require_by_id("none")

    def save(self) -> None:
        self.save_count += 1


@pytest.mark.parametrize(("entered_code", "expected_code"), [(" EN ", "en"), ("Es", "es")])
def test_language_change_normalizes_and_shows_tolerance_hint(
    monkeypatch, entered_code: str, expected_code: str
) -> None:
    project = SaveableProject(language_code="fr", strictness=Strictness.LOW)
    prefs = object()
    state = cast(State, SimpleNamespace(project=project, prefs=prefs))
    hint_calls: list[tuple[object, object, bool]] = []

    stub_language_prompt(monkeypatch, entered_code, hint_calls)

    on_language(state, MenuItem("Language", lambda *_: None))

    assert project.language_code == expected_code
    assert project.save_count == 1
    assert hint_calls == [(prefs, HINT_TOLERANCE_FIRST_CLASS, True)]


@pytest.mark.parametrize("entered_code", ["en-US", "EN", "eng", "es-MX", "spa"])
def test_language_change_shows_tolerance_hint_for_first_class_aliases(
    monkeypatch, entered_code: str
) -> None:
    project = SaveableProject(language_code="fr", strictness=Strictness.LOW)
    prefs = object()
    state = cast(State, SimpleNamespace(project=project, prefs=prefs))
    hint_calls: list[tuple[object, object, bool]] = []

    stub_language_prompt(monkeypatch, entered_code, hint_calls)

    on_language(state, MenuItem("Language", lambda *_: None))

    assert hint_calls == [(prefs, HINT_TOLERANCE_FIRST_CLASS, True)]


@pytest.mark.parametrize("entered_code", ["", "123", "fr"])
def test_language_change_does_not_show_tolerance_hint_when_not_saved_to_en_or_es(
    monkeypatch, entered_code: str
) -> None:
    project = SaveableProject(language_code="de", strictness=Strictness.LOW)
    state = cast(State, SimpleNamespace(project=project, prefs=object()))
    hint_calls: list[tuple[object, object, bool]] = []

    stub_language_prompt(monkeypatch, entered_code, hint_calls)

    on_language(state, MenuItem("Language", lambda *_: None))

    assert hint_calls == []
    if entered_code == "fr":
        assert project.language_code == "fr"
        assert project.save_count == 1
    else:
        assert project.language_code == "de"
        assert project.save_count == 0


def test_close_project_confirmed_resets_state(monkeypatch, tmp_path):
    # A confirmed close forgets the remembered project dir and unloads the
    # project, while leaving the project's files on disk untouched.
    monkeypatch.setattr(Project, "kill", lambda _: None)
    monkeypatch.setattr(Prefs, "save", lambda _: "")
    monkeypatch.setattr(ask_module, "ask_confirm", lambda *_args, **_kwargs: True)
    feedback: list[str] = []
    monkeypatch.setattr(
        project_menu_module, "print_feedback",
        lambda message, *args, **kwargs: feedback.append(message),
    )
    project_dir = tmp_path / "proj"
    project_dir.mkdir()
    state = State.for_worker(Prefs())
    state.prefs.project_dir = str(project_dir)
    state.project = Project(dir_path=str(project_dir))

    on_close_project(state, MenuItem("Close project", lambda *_: None))

    assert state.prefs.project_dir == ""
    assert state.project.dir_path == ""
    assert feedback == ["Project closed"]
    assert project_dir.is_dir()


def test_close_project_cancelled_keeps_project(monkeypatch, tmp_path):
    # Declining the confirmation leaves the loaded project and prefs untouched.
    monkeypatch.setattr(ask_module, "ask_confirm", lambda *_args, **_kwargs: False)
    feedback: list[str] = []
    monkeypatch.setattr(
        project_menu_module, "print_feedback",
        lambda message, *args, **kwargs: feedback.append(message),
    )
    project_dir = tmp_path / "proj"
    project_dir.mkdir()
    state = State.for_worker(Prefs())
    state.prefs.project_dir = str(project_dir)
    state.project = Project(dir_path=str(project_dir))

    on_close_project(state, MenuItem("Close project", lambda *_: None))

    assert state.prefs.project_dir == str(project_dir)
    assert state.project.dir_path == str(project_dir)
    assert feedback == []


def stub_language_prompt(
    monkeypatch,
    entered_code: str,
    hint_calls: list[tuple[object, object, bool]],
) -> None:
    monkeypatch.setattr(project_menu_module.MenuUtil, "print_screen_heading", lambda *args, **kwargs: None)
    monkeypatch.setattr(project_menu_module, "printt", lambda *args, **kwargs: None)
    monkeypatch.setattr(ask_module, "printt", lambda *args, **kwargs: None)
    monkeypatch.setattr(ask_module, "print_feedback", lambda *args, **kwargs: None)
    monkeypatch.setattr(ask_module, "ask_input", lambda *args, **kwargs: entered_code)
    monkeypatch.setattr(
        project_menu_module.Whitelist,
        "set_language_code",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        project_menu_module.hints,
        "show_hint_if_necessary",
        lambda prefs, hint, and_prompt=False: hint_calls.append(
            (prefs, hint, and_prompt)
        ),
    )


@pytest.mark.parametrize("did_open", [False, True])
def test_open_existing_project_keeps_project_menu_open(monkeypatch, did_open):
    state = cast(State, SimpleNamespace(project=SimpleNamespace(dir_path="")))
    captured = []
    feedback = []
    continues = []

    def open_project(current):
        assert current is state
        if did_open:
            current.project.dir_path = "opened-project"
        return did_open

    monkeypatch.setattr(
        project_menu_module.ProjectMenu, "ask_and_set_existing_project", open_project,
    )
    monkeypatch.setattr(
        project_menu_module.MenuUtil, "menu",
        lambda current, heading, items, **kwargs: captured.extend(items(current)),
    )
    monkeypatch.setattr(
        project_menu_module, "print_feedback", lambda *args: feedback.append(args),
    )
    # Like the New project flows, opening a project ends with a press-enter wait
    monkeypatch.setattr(
        project_menu_module.ask, "ask_enter_to_continue", lambda *_args, **_kwargs: continues.append(1),
    )

    project_menu_module.ProjectMenu.menu(state)
    item = next(item for item in captured if item.label == "Open existing project")

    # MenuUtil exits only when a handler returns True.
    assert item.handler(state, item) is None
    assert feedback == ([("Project directory set:", "opened-project")] if did_open else [])
    assert len(continues) == (1 if did_open else 0)


def test_open_project_remembers_rejected_selection_before_validation(monkeypatch, tmp_path, prefs_path):
    # The picker starts in the remembered folder, and even a rejected choice updates it on disk.
    remembered = tmp_path / "remembered"
    remembered.mkdir()
    selected = tmp_path / "not a project"
    selected.mkdir()
    prefs = Prefs(last_project_dir=str(remembered))
    state = cast(State, SimpleNamespace(project=SimpleNamespace(dir_path=""), prefs=prefs))
    errors = []

    def choose(*_args, initialdir, **_kwargs):
        assert initialdir == str(remembered)
        return str(selected)

    def validate(path):
        assert path == str(selected)
        assert json.loads(prefs_path.read_text(encoding="utf-8"))["last_project_dir"] == str(tmp_path)
        return "Not a project"

    monkeypatch.setattr(ProjectMenu, "ask_project_dir_path", choose)
    monkeypatch.setattr(project_menu_module.ProjectLoadUtil, "is_valid_project_dir", validate)
    monkeypatch.setattr(ask_module, "ask_error", errors.append)

    assert ProjectMenu.ask_and_set_existing_project(state) is False
    assert prefs.last_project_dir == str(tmp_path)
    assert errors == ["Not a project"]


def test_open_project_cancel_keeps_history_and_uses_fallback(monkeypatch, tmp_path, prefs_path):
    # A stale remembered path falls back to the active project but cancel leaves history untouched.
    remembered = str(tmp_path / "gone")
    prefs = Prefs(last_project_dir=remembered)
    state = cast(State, SimpleNamespace(project=SimpleNamespace(dir_path=str(tmp_path)), prefs=prefs))

    def cancel(*_args, initialdir, **_kwargs):
        assert initialdir == str(tmp_path)
        return ""

    monkeypatch.setattr(ProjectMenu, "ask_project_dir_path", cancel)

    assert ProjectMenu.ask_and_set_existing_project(state) is False
    assert prefs.last_project_dir == remembered
    assert not prefs_path.exists()


def test_open_project_continues_if_picker_history_cannot_be_saved(monkeypatch, tmp_path):
    # A failed history write cannot prevent a valid project from being opened.
    selected = str(tmp_path / "project")
    prefs = Prefs()
    opened = []
    state = cast(State, SimpleNamespace(
        project=SimpleNamespace(dir_path=""), prefs=prefs, set_existing_project=opened.append,
    ))

    def fail_save():
        assert prefs.last_project_dir == str(tmp_path)
        return "disk full"

    monkeypatch.setattr(prefs, "save", fail_save)
    monkeypatch.setattr(ProjectMenu, "ask_project_dir_path", lambda *_args, **_kwargs: selected)
    monkeypatch.setattr(project_menu_module.ProjectLoadUtil, "is_valid_project_dir", lambda _path: "")

    assert ProjectMenu.ask_and_set_existing_project(state) is True
    assert opened == [selected]
    assert prefs.last_project_dir == str(tmp_path)
