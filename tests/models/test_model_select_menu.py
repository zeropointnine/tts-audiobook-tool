from types import SimpleNamespace
from typing import cast

import pytest

import tts_audiobook_tool.menus.model.model_select_menu as select_menu_module
from tts_audiobook_tool.menus.model.model_select_menu import ModelSelectMenu
from tts_audiobook_tool.state import State
from tts_audiobook_tool.tts_models.tts_model_type import TtsModelType


@pytest.fixture(autouse=True)
def empty_discovery(monkeypatch):
    from tts_audiobook_tool.app_support.remote_tts_discovery import RemoteTtsSnapshot

    monkeypatch.setattr(select_menu_module.RemoteTtsDiscovery, "get_snapshot", lambda: RemoteTtsSnapshot())


@pytest.mark.parametrize("available_count", [0, 1, 2, 3])
def test_unselected_project_model_label_requires_selection_with_multiple_types(monkeypatch, available_count):
    from tts_audiobook_tool.project import Project
    from tts_audiobook_tool.text_util import strip_ansi_codes
    from tts_audiobook_tool.util import COL_DIM, COL_ERROR, make_menu_label

    state = cast(State, SimpleNamespace(project=Project()))
    models = [TtsModelType.require_by_id("chatterbox_audiocpp"), TtsModelType.require_by_id("higgs_v3_audiocpp"),
              TtsModelType.require_by_id("echo_tts_audiocpp")]
    monkeypatch.setattr(select_menu_module.Tts, "get_available_tts_models", lambda: models[:available_count])

    value = ModelSelectMenu.make_model_label(state)
    label = make_menu_label("Select TTS model", value)
    if available_count >= 2:
        assert value == f"{COL_ERROR}requires selection"
        assert strip_ansi_codes(label) == "Select TTS model (currently: requires selection)"
        assert f"{COL_ERROR}requires selection{COL_DIM})" in label
    else:
        assert value == "None (unselected)"
        assert strip_ansi_codes(label) == "Select TTS model (currently: None (unselected))"


@pytest.mark.parametrize(
    ("available_count", "expected"),
    [
        (0, "Select TTS model (currently: None (unselected))"),
        (1, "Select TTS model (currently: None (unselected))"),
        (2, "Select TTS model (2 available) (currently: requires selection)"),
        (3, "Select TTS model (3 available) (currently: requires selection)"),
    ],
)
def test_tts_model_menu_label_shows_available_count_only_when_choosing(
    monkeypatch, available_count, expected
):
    from tts_audiobook_tool.project import Project
    from tts_audiobook_tool.text_util import strip_ansi_codes
    from tts_audiobook_tool.util import COL_DIM

    state = cast(State, SimpleNamespace(project=Project()))
    models = [TtsModelType.require_by_id("chatterbox_audiocpp"), TtsModelType.require_by_id("higgs_v3_audiocpp"),
              TtsModelType.require_by_id("echo_tts_audiocpp")]
    monkeypatch.setattr(select_menu_module.Tts, "get_available_tts_models", lambda: models[:available_count])

    label = ModelSelectMenu.make_menu_label(state)

    assert strip_ansi_codes(label) == expected
    assert ModelSelectMenu.has_multiple_choices() is (available_count > 1)
    if available_count > 1:
        assert f"{COL_DIM}({available_count} available)" in label
    else:
        assert "available" not in strip_ansi_codes(label)


@pytest.mark.parametrize("raw", ["higgs_v3_audiocpp", "future-model"])
def test_project_model_label_preserves_selected_and_unknown_labels_without_discovery(monkeypatch, raw):
    from tts_audiobook_tool.project import Project

    state = cast(State, SimpleNamespace(project=Project(tts_model_type=raw)))
    monkeypatch.setattr(select_menu_module.Tts, "get_available_tts_models",
                        lambda: pytest.fail("Only explicit None needs the selection hint"))
    expected = (TtsModelType.require_by_id("higgs_v3_audiocpp").value.ui["proper_name"]
                if raw == "higgs_v3_audiocpp" else "Unknown model: future-model")

    assert ModelSelectMenu.make_model_label(state) == expected


@pytest.mark.parametrize("selected", [TtsModelType.require_by_id("vibevoice_local"), TtsModelType.require_by_id("auk_sglomni"), TtsModelType.require_by_id("higgs_v3_audiocpp")])
def test_project_model_picker_saves_only_project_selection(monkeypatch, selected):
    from tts_audiobook_tool.project import Project
    from tts_audiobook_tool.state import PendingTtsModelChange

    project = Project(tts_model_type="mira_local")
    state = cast(State, SimpleNamespace(
        project=project, prefs=object(),
        pending_tts_model_change=PendingTtsModelChange("chatterbox_local", "mira_local"),
        pending_project_load_checks=False,
    ))
    captured = {}
    saves = []
    bindings = []
    monkeypatch.setattr(select_menu_module.Tts, "get_available_tts_models", lambda **kwargs: [selected, selected])
    monkeypatch.setattr(select_menu_module.MenuUtil, "options_menu", lambda **kwargs: captured.update(kwargs))
    monkeypatch.setattr(Project, "save", lambda current: saves.append(current.tts_model_type) or "")
    monkeypatch.setattr(select_menu_module.Tts, "bind_project", lambda current: bindings.append(current.tts_model_type))
    monkeypatch.setattr(select_menu_module, "print_feedback", lambda *args: None)

    ModelSelectMenu.menu(state)

    assert captured["values"] == [(selected, "")]
    assert captured["current_value"] == (TtsModelType.require_by_id("mira_local"), "")
    assert captured["default_value"] is None
    assert all("Auto" not in label for label in captured["labels"])
    assert project.tts_model_type == "mira_local"
    captured["on_select"]((selected, ""))
    assert state.pending_tts_model_change is None
    assert state.pending_project_load_checks is True
    assert saves == bindings == [selected.id]


def test_project_model_picker_sorts_labels_and_keeps_values_aligned(monkeypatch):
    from tts_audiobook_tool.project import Project

    # Discovery order and duplicate entries must not affect the alphabetical picker.
    models = [TtsModelType.require_by_id(model_id) for model_id in
              ("higgs_v3_audiocpp", "echo_tts_audiocpp", "chatterbox_audiocpp")]
    captured = {}
    monkeypatch.setattr(select_menu_module.Tts, "get_available_tts_models",
                        lambda **kwargs: models + [models[0]])
    monkeypatch.setattr(select_menu_module.MenuUtil, "options_menu", lambda **kwargs: captured.update(kwargs))

    ModelSelectMenu.menu(cast(State, SimpleNamespace(project=Project())))

    expected = [models[2], models[1], models[0]]
    assert captured["values"] == [(model, "") for model in expected]
    assert captured["labels"] == [model.value.ui["proper_name"] for model in expected]


def test_project_model_picker_preserves_unknown_selection_until_explicit_choice(monkeypatch):
    from tts_audiobook_tool.project import Project

    project = Project(tts_model_type="future-model")
    state = cast(State, SimpleNamespace(project=project))
    captured = {}
    model = TtsModelType.require_by_id("chatterbox_audiocpp")
    monkeypatch.setattr(select_menu_module.Tts, "get_available_tts_models", lambda **kwargs: [model])
    monkeypatch.setattr(select_menu_module.MenuUtil, "options_menu", lambda **kwargs: captured.update(kwargs))

    ModelSelectMenu.menu(state)

    assert project.tts_model_type == "future-model"
    assert captured["current_value"] is None
    assert ModelSelectMenu.make_model_label(state) == "Unknown model: future-model"


@pytest.mark.parametrize("issue_message", [None, "Could not connect to the remote TTS server: refused"])
def test_project_model_picker_without_choices_reports_error_and_keeps_selection(monkeypatch, issue_message):
    from tts_audiobook_tool.app_support.remote_tts_discovery import RemoteTtsIssue, RemoteTtsSnapshot
    from tts_audiobook_tool.project import Project

    # With no choices (and no "None" item), the picker reports why instead of
    # showing an empty menu, and the saved selection survives.
    issue = RemoteTtsIssue("unavailable", issue_message) if issue_message else None
    monkeypatch.setattr(select_menu_module.RemoteTtsDiscovery, "get_snapshot", lambda: RemoteTtsSnapshot(issue=issue))
    monkeypatch.setattr(select_menu_module.Tts, "get_available_tts_models", lambda **kwargs: [])
    monkeypatch.setattr(select_menu_module.MenuUtil, "options_menu",
                        lambda **kwargs: pytest.fail("No menu should be shown without choices"))
    errors = []
    monkeypatch.setattr(select_menu_module.ask, "ask_error", errors.append)
    project = Project(tts_model_type="chatterbox_audiocpp", audio_cpp_model_id="entry-a")

    ModelSelectMenu.menu(cast(State, SimpleNamespace(project=project)))

    assert errors == [issue_message or "The remote TTS server has no supported models."]
    assert (project.tts_model_type, project.audio_cpp_model_id) == ("chatterbox_audiocpp", "entry-a")


@pytest.mark.parametrize(
    ("path", "filename"),
    [
        ("/srv/models/chatterbox-q8_0.gguf", "chatterbox-q8_0.gguf"),
        (r"C:\models\chatterbox-q8_0.gguf", "chatterbox-q8_0.gguf"),
        ("chatterbox-q8_0.gguf", "chatterbox-q8_0.gguf"),
        (None, None),
        (123, None),
        ("", None),
        ("   ", None),
        ("/srv/models/", None),
        (".", None),
        ("..", None),
    ],
)
def test_audio_cpp_model_picker_filename(monkeypatch, path, filename):
    from tts_audiobook_tool.app_support.remote_tts_discovery import RemoteTtsSnapshot
    from tts_audiobook_tool.project import Project
    from tts_audiobook_tool.tts_models.model_spec import TtsBackendKind
    from tts_audiobook_tool.util import COL_DEFAULT, COL_DIM

    model = TtsModelType.require_by_id("chatterbox_audiocpp")
    other = TtsModelType.require_by_id("higgs_v3_audiocpp")
    state = cast(State, SimpleNamespace(project=Project()))
    captured = {}
    refreshes = []
    snapshot = RemoteTtsSnapshot(
        backend_kind=TtsBackendKind.AUDIO_CPP,
        # Order and operator-defined server IDs need not match catalog IDs.
        models=({"id": "operator-higgs", "path": "/srv/higgs.gguf"},
                {"id": "operator-chatterbox", "path": path}),
        candidates=((model, "operator-chatterbox"), (other, "operator-higgs")),
    )
    monkeypatch.setattr(select_menu_module.RemoteTtsDiscovery, "get_snapshot", lambda: snapshot)
    monkeypatch.setattr(select_menu_module.Tts, "get_available_tts_models",
                        lambda **kwargs: refreshes.append(kwargs) or [model, other])
    monkeypatch.setattr(select_menu_module.MenuUtil, "options_menu", lambda **kwargs: captured.update(kwargs))

    ModelSelectMenu.menu(state)

    details = "operator-chatterbox" + (f"; {filename}" if filename else "")
    expected = f"{model.value.ui['proper_name']} {COL_DIM}({details}){COL_DEFAULT}"
    assert captured["labels"] == [expected,
                                   f"{other.value.ui['proper_name']} {COL_DIM}(operator-higgs; higgs.gguf){COL_DEFAULT}"]
    assert captured["default_value"] is None
    assert refreshes == [{"refresh": True}]


@pytest.mark.parametrize("metadata_case", ["missing_entry", "missing_path", "duplicate_metadata", "sgl_omni"])
def test_model_picker_omits_unavailable_or_non_audio_cpp_filename(monkeypatch, metadata_case):
    from tts_audiobook_tool.app_support.remote_tts_discovery import RemoteTtsSnapshot
    from tts_audiobook_tool.project import Project
    from tts_audiobook_tool.tts_models.model_spec import TtsBackendKind

    model = TtsModelType.require_by_id("auk_sglomni" if metadata_case == "sgl_omni" else "chatterbox_audiocpp")
    entries = ({"id": "server-id", "path": "/srv/model.gguf"},)
    if metadata_case == "missing_entry":
        entries = ()
    elif metadata_case == "missing_path":
        entries = ({"id": "server-id"},)
    elif metadata_case == "duplicate_metadata":
        entries += ({"id": "server-id", "path": "/srv/other.gguf"},)
    candidates = ((model, "server-id"),)
    snapshot = RemoteTtsSnapshot(
        backend_kind=TtsBackendKind.SGL_OMNI if metadata_case == "sgl_omni" else TtsBackendKind.AUDIO_CPP,
        models=entries, candidates=candidates,
    )
    captured = {}
    monkeypatch.setattr(select_menu_module.RemoteTtsDiscovery, "get_snapshot", lambda: snapshot)
    monkeypatch.setattr(select_menu_module.Tts, "get_available_tts_models", lambda **kwargs: [model])
    monkeypatch.setattr(select_menu_module.MenuUtil, "options_menu", lambda **kwargs: captured.update(kwargs))

    ModelSelectMenu.menu(cast(State, SimpleNamespace(project=Project())))

    from tts_audiobook_tool.text_util import strip_ansi_codes

    suffix = "" if metadata_case == "sgl_omni" else " (server-id)"
    assert [strip_ansi_codes(label) for label in captured["labels"]] == [
        model.value.ui["proper_name"] + suffix,
    ]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("missing_first_path", [False, True])
def test_audio_cpp_picker_exposes_each_matching_entry(monkeypatch, reverse, missing_first_path):
    from tts_audiobook_tool.app_support.remote_tts_discovery import RemoteTtsSnapshot
    from tts_audiobook_tool.project import Project
    from tts_audiobook_tool.tts_models.model_spec import TtsBackendKind
    from tts_audiobook_tool.util import COL_DEFAULT, COL_DIM

    model = TtsModelType.require_by_id("chatterbox_audiocpp")
    other = TtsModelType.require_by_id("higgs_v3_audiocpp")
    matching_ids = ("z-model", "a-model") if not reverse else ("a-model", "z-model")
    first, second = matching_ids
    first_entry = {"id": first}
    if not missing_first_path:
        first_entry["path"] = f"/srv/{first}.gguf"
    snapshot = RemoteTtsSnapshot(
        backend_kind=TtsBackendKind.AUDIO_CPP,
        models=({"id": "unrelated", "path": "/srv/unrelated.gguf"}, first_entry,
                {"id": second, "path": f"/srv/{second}.gguf"}),
        candidates=((other, "unrelated"), (model, first), (model, second)),
    )
    captured = {}
    monkeypatch.setattr(select_menu_module.RemoteTtsDiscovery, "get_snapshot", lambda: snapshot)
    monkeypatch.setattr(select_menu_module.Tts, "get_available_tts_models", lambda **kwargs: [model])
    monkeypatch.setattr(select_menu_module.MenuUtil, "options_menu", lambda **kwargs: captured.update(kwargs))

    ModelSelectMenu.menu(cast(State, SimpleNamespace(project=Project())))

    # Same-type entries remain separate, sorted choices regardless of response order.
    expected_labels = []
    for server_id in sorted(matching_ids):
        details = server_id
        if server_id != first or not missing_first_path:
            details += f"; {server_id}.gguf"
        expected_labels.append(f"{model.value.ui['proper_name']} {COL_DIM}({details}){COL_DEFAULT}")
    assert captured["labels"] == expected_labels
    assert captured["values"] == [(model, server_id) for server_id in sorted(matching_ids)]


@pytest.mark.parametrize("saved_id", ["", "entry-b", "unavailable-entry"])
def test_audio_cpp_picker_persists_exact_entry_and_clears_for_other_backends(monkeypatch, saved_id):
    from tts_audiobook_tool.app_support.remote_tts_discovery import RemoteTtsSnapshot
    from tts_audiobook_tool.project import Project
    from tts_audiobook_tool.text_util import strip_ansi_codes
    from tts_audiobook_tool.tts_models.model_spec import TtsBackendKind

    # The catalog type alone must not highlight either of two legacy matches.
    model = TtsModelType.require_by_id("chatterbox_audiocpp")
    sgl = TtsModelType.require_by_id("auk_sglomni")
    snapshot = RemoteTtsSnapshot(
        backend_kind=TtsBackendKind.AUDIO_CPP,
        models=({"id": "entry-a", "path": "/srv/shared.gguf"},
                {"id": "entry-b", "path": "/srv/shared.gguf"}),
        candidates=((model, "entry-b"), (model, "entry-a"), (model, "entry-a")),
    )
    project = Project(tts_model_type=model.id, audio_cpp_model_id=saved_id)
    state = cast(State, SimpleNamespace(project=project, pending_tts_model_change=object(),
                                       pending_project_load_checks=False))
    captured = {}
    saved = []
    bound = []
    monkeypatch.setattr(select_menu_module.RemoteTtsDiscovery, "get_snapshot", lambda: snapshot)
    monkeypatch.setattr(select_menu_module.Tts, "get_available_tts_models", lambda **kwargs: [model, sgl, model])
    monkeypatch.setattr(select_menu_module.MenuUtil, "options_menu", lambda **kwargs: captured.update(kwargs))
    monkeypatch.setattr(Project, "save", lambda current: saved.append((current.tts_model_type, current.audio_cpp_model_id)) or "")
    monkeypatch.setattr(select_menu_module.Tts, "bind_project", lambda current: bound.append((current.tts_model_type, current.audio_cpp_model_id)))
    monkeypatch.setattr(select_menu_module, "print_feedback", lambda *args: None)

    ModelSelectMenu.menu(state)

    assert captured["current_value"] == (model, saved_id)
    assert ((model, saved_id) in captured["values"]) is (saved_id == "entry-b")
    assert (project.tts_model_type, project.audio_cpp_model_id) == (model.id, saved_id)
    label = strip_ansi_codes(ModelSelectMenu.make_menu_label(state))
    assert "(3 available)" in label
    if saved_id:
        assert saved_id in label
    for server_id in ("entry-a", "entry-b"):
        index = captured["values"].index((model, server_id))
        assert server_id in captured["labels"][index]
        assert "shared.gguf" in captured["labels"][index]
        captured["on_select"]((model, server_id))
        assert saved[-1] == bound[-1] == (model.id, server_id)
    captured["on_select"]((sgl, ""))
    assert saved[-1] == bound[-1] == (sgl.id, "")
    assert all(choice[0].id != "none" for choice in captured["values"])
    assert state.pending_tts_model_change is None
    assert state.pending_project_load_checks is True


def test_picker_uses_shared_selection_required_policy(monkeypatch):
    from tts_audiobook_tool.project import Project

    # Exact-entry ambiguity is resolved centrally rather than by distinct type count.
    project = Project(tts_model_type="chatterbox_audiocpp")
    seen = []
    monkeypatch.setattr(select_menu_module.Tts, "is_project_model_selection_required",
                        lambda current: seen.append(current) or True)
    assert ModelSelectMenu.is_selection_required(cast(State, SimpleNamespace(project=project)))
    assert seen == [project]


@pytest.mark.parametrize("selected_id", ["none", "chatterbox_audiocpp"])
def test_same_type_audio_entries_count_as_multiple_picker_choices(monkeypatch, selected_id):
    from tts_audiobook_tool.app_support.remote_tts_discovery import RemoteTtsSnapshot
    from tts_audiobook_tool.project import Project
    from tts_audiobook_tool.text_util import strip_ansi_codes
    from tts_audiobook_tool.tts_models.model_spec import TtsBackendKind

    # A legacy type-only selection needs a picker even with one distinct type.
    model = TtsModelType.require_by_id("chatterbox_audiocpp")
    snapshot = RemoteTtsSnapshot(backend_kind=TtsBackendKind.AUDIO_CPP,
                                 candidates=((model, "one"), (model, "two")))
    monkeypatch.setattr(select_menu_module.RemoteTtsDiscovery, "get_snapshot", lambda: snapshot)
    monkeypatch.setattr(select_menu_module.Tts, "get_available_tts_models", lambda: [model])
    monkeypatch.setattr(select_menu_module.Tts, "is_remote_mode", lambda: True)
    state = cast(State, SimpleNamespace(project=Project(tts_model_type=selected_id)))

    assert ModelSelectMenu.is_selection_required(state)
    assert ModelSelectMenu.has_multiple_choices()
    label = strip_ansi_codes(ModelSelectMenu.make_menu_label(state))
    assert "Select TTS model (2 available)" in label
    if selected_id == "none":
        assert "currently: requires selection" in label
