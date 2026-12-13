from types import SimpleNamespace
from typing import cast

import pytest

from tts_audiobook_tool.app_types import FileDialogType
from tts_audiobook_tool.app_types.model_target import ModelTarget
from tts_audiobook_tool.menus.menu_util import get_string_from
from tts_audiobook_tool.menus.model import model_menu_shared
from tts_audiobook_tool.menus.model.model_menu_shared import ModelMenuShared
from tts_audiobook_tool.project import Project
from tts_audiobook_tool.state import State
from tts_audiobook_tool.tts_models.tts_model_type import TtsModelType


@pytest.mark.parametrize("model_id", ["chatterbox_audiocpp", "echo_tts_audiocpp", "mira_local"])
@pytest.mark.parametrize("subheading", [None, "Existing guidance", lambda current: current.project.language_code])
def test_menu_wrapper_displays_model_note_and_preserves_subheading(monkeypatch, model_id, subheading):
    state = cast(State, SimpleNamespace(project=Project(tts_model_type=model_id, language_code="fr")))
    captured = {}
    monkeypatch.setattr(model_menu_shared.MenuUtil, "menu", lambda **kwargs: captured.update(kwargs))

    ModelMenuShared.menu_wrapper(state, [], subheading=subheading)

    note = state.project.get_tts_model_type().value.ui.get("settings_note", "").strip()
    existing = get_string_from(state, subheading) if subheading else ""
    assert get_string_from(state, captured["subheading"]) == "\n\n".join(part for part in (note, existing) if part)
    assert captured["heading"] == "Model settings"
    assert captured["breadcrumb"] == "Model"


def test_menu_wrapper_note_tracks_selected_model_and_remains_visible(monkeypatch):
    state = cast(State, SimpleNamespace(project=Project(tts_model_type="chatterbox_audiocpp")))
    captured = {}
    monkeypatch.setattr(model_menu_shared.MenuUtil, "menu", lambda **kwargs: captured.update(kwargs))
    ModelMenuShared.menu_wrapper(state, [])

    subheading = captured["subheading"]
    note = get_string_from(state, subheading)
    assert "English always uses dedicated English-only weights." in note
    assert "Other languages use\nMultilingual V2 by default." in note
    assert "To select Multilingual V3, use audio.cpp setting:" in note
    assert 'chatterbox.multilingual_t3 = "v3"' in note
    assert get_string_from(state, subheading) == note  # informational, not dismiss-once
    state.project.tts_model_type = "echo_tts_audiocpp"
    assert get_string_from(state, subheading) == ""


@pytest.mark.parametrize("initial_id, next_id, parameter, label, value", [
    ("omnivoice_audiocpp", "breeze_tts_2_audiocpp", "temperature", "Temperature", 0.6),
    ("omnivoice_audiocpp", "higgs_v3_sglomni", "temperature", "Temperature", 0.6),
    ("higgs_v3_sglomni", "omnivoice_audiocpp", "num_inference_steps", "Steps", 12),
])
def test_remote_model_menu_redraw_resolves_reconciled_model_and_setting_owner(
        monkeypatch, initial_id, next_id, parameter, label, value):
    from tts_audiobook_tool.menus.menu_status import MenuStatus
    from tts_audiobook_tool.tts import Tts, TtsRuntimeMode

    state = cast(State, SimpleNamespace(project=Project(tts_model_type=initial_id)))
    captured = {}
    monkeypatch.setattr(model_menu_shared.MenuUtil, "menu", lambda **kwargs: captured.update(kwargs))
    monkeypatch.setattr(Tts, "_backend_mode", TtsRuntimeMode.REMOTE_CLIENT)
    monkeypatch.setattr(Tts, "bind_project", lambda project: None)
    monkeypatch.setattr(Project, "save", lambda self: "")
    monkeypatch.setattr(model_menu_shared.ask, "ask_input", lambda **kwargs: str(value))
    monkeypatch.setattr(model_menu_shared.ask, "print_feedback",
                        lambda *args, **kwargs: None)
    monkeypatch.setattr("tts_audiobook_tool.menus.model.model_catalog_menu.print_feedback",
                        lambda *args, **kwargs: None)
    ModelMenuShared.menu(state)
    factory = captured["items"]
    assert factory is ModelMenuShared.make_remote_items
    assert factory(state)

    initial_type = state.project.get_tts_model_type()
    initial_definition = Tts.get_audio_cpp_definition(initial_type) or Tts.get_configured_definition(initial_type)
    assert initial_definition is not None
    original_values = {name: state.project.get_model_setting(initial_id, name)
                       for name in initial_definition.parameters}
    monkeypatch.setattr(Tts, "get_available_tts_models", lambda: [TtsModelType.require_by_id(next_id)])
    MenuStatus.prepare_tts(state)
    assert state.project.tts_model_type == next_id
    items = factory(state)
    control = next(item for item in items if get_string_from(state, item.label).startswith(label + " "))
    control.handler(state, control)
    assert state.project.get_model_setting(next_id, parameter) == value
    assert {name: state.project.get_model_setting(initial_id, name)
            for name in initial_definition.parameters} == original_values
    if next_id != "omnivoice_audiocpp":
        assert not any(get_string_from(state, item.label).startswith("Steps ") for item in items)


@pytest.mark.parametrize("model_id", ["none", "unknown-model"])
def test_remote_model_menu_removes_controls_when_selection_is_unresolved(monkeypatch, model_id):
    state = cast(State, SimpleNamespace(project=Project(tts_model_type="omnivoice_audiocpp")))
    captured = {}
    monkeypatch.setattr(model_menu_shared.MenuUtil, "menu", lambda **kwargs: captured.update(kwargs))
    ModelMenuShared.menu(state)
    assert captured["items"](state)
    state.project.tts_model_type = model_id
    assert captured["items"](state) == []


@pytest.mark.parametrize("model_id", ["none", "omnivoice_audiocpp", "higgs_v3_sglomni"])
def test_remote_model_menu_leads_with_model_picker(monkeypatch, model_id):
    # Multiple available entries put the picker first, even without a selection;
    # the settings follow it under the "Advanced" menu subheader.
    from tts_audiobook_tool.menus.menu_util import MenuSubheader
    from tts_audiobook_tool.menus.model.model_menu_shared import MODEL_ADVANCED_SUBHEADER
    from tts_audiobook_tool.tts import Tts, TtsRuntimeMode

    state = cast(State, SimpleNamespace(project=Project(tts_model_type=model_id)))
    captured = {}
    monkeypatch.setattr(model_menu_shared.MenuUtil, "menu", lambda **kwargs: captured.update(kwargs))
    monkeypatch.setattr(Tts, "_backend_mode", TtsRuntimeMode.REMOTE_CLIENT)
    models = [TtsModelType.require_by_id("omnivoice_audiocpp"), TtsModelType.require_by_id("higgs_v3_audiocpp")]
    monkeypatch.setattr(Tts, "get_available_tts_models", lambda **kwargs: models)
    ModelMenuShared.menu(state)
    items = captured["items"](state)
    assert get_string_from(state, items[0].label).startswith("Select TTS model")
    assert not items[0].blank_line_before
    if model_id == "none":
        assert len(items) == 1
    else:
        # Neither model tags a high-level control, so the settings are led by the
        # "Advanced" header; the renderer supplies the one separating blank line.
        assert len(items) > 1
        assert isinstance(items[1], MenuSubheader)
        assert items[1].label == MODEL_ADVANCED_SUBHEADER


@pytest.mark.parametrize("model_id, available_count", [
    ("none", 0),
    ("higgs_v3_sglomni", 0),
    ("zonos3_mini_sglomni", 1),
    ("omnivoice_audiocpp", 1),
])
def test_remote_model_menu_omits_picker_without_multiple_choices(monkeypatch, model_id, available_count):
    # Single-model servers and failed/empty discovery offer no meaningful choice.
    from tts_audiobook_tool.tts import Tts, TtsRuntimeMode

    state = cast(State, SimpleNamespace(project=Project(tts_model_type=model_id)))
    captured = {}
    model = state.project.get_tts_model_type()
    monkeypatch.setattr(model_menu_shared.MenuUtil, "menu", lambda **kwargs: captured.update(kwargs))
    monkeypatch.setattr(Tts, "_backend_mode", TtsRuntimeMode.REMOTE_CLIENT)
    monkeypatch.setattr(Tts, "get_available_tts_models", lambda **kwargs: [model] * available_count)
    # A stale missing-entry condition must not activate the first setting as a picker.
    monkeypatch.setattr(Tts, "is_project_model_selection_required", lambda project: True)

    ModelMenuShared.menu(state)
    items = captured["items"](state)

    assert captured["initial_hotkey"] == ""
    labels = [get_string_from(state, item.label) for item in items]
    assert not any(label.startswith("Select TTS model") for label in labels)
    if model_id == "none":
        assert items == []
    else:
        assert items and not items[0].blank_line_before


def test_remote_model_menu_picker_tracks_same_type_entry_choices_on_redraw(monkeypatch):
    # Two audio.cpp entries of one catalog type still require an exact choice;
    # dropping to one entry removes the picker and its separating blank line.
    from tts_audiobook_tool.app_support.remote_tts_discovery import RemoteTtsDiscovery, RemoteTtsSnapshot
    from tts_audiobook_tool.tts import Tts, TtsRuntimeMode
    from tts_audiobook_tool.tts_models.model_spec import TtsBackendKind

    model = TtsModelType.require_by_id("omnivoice_audiocpp")
    state = cast(State, SimpleNamespace(project=Project(tts_model_type=model.id)))
    snapshot = RemoteTtsSnapshot(backend_kind=TtsBackendKind.AUDIO_CPP,
                                 candidates=((model, "one"), (model, "two")))
    captured = {}
    monkeypatch.setattr(model_menu_shared.MenuUtil, "menu", lambda **kwargs: captured.update(kwargs))
    monkeypatch.setattr(Tts, "_backend_mode", TtsRuntimeMode.REMOTE_CLIENT)
    monkeypatch.setattr(Tts, "get_available_tts_models", lambda **kwargs: [model])
    monkeypatch.setattr(RemoteTtsDiscovery, "get_snapshot", lambda: snapshot)

    ModelMenuShared.menu(state)
    factory = captured["items"]
    items = factory(state)
    assert captured["initial_hotkey"] == "1"
    assert get_string_from(state, items[0].label).startswith("Select TTS model")
    # The settings follow the picker (led by the "Advanced" menu subheader, which
    # the renderer separates from the picker with a blank line above it).
    assert len(items) > 1

    snapshot = RemoteTtsSnapshot(backend_kind=TtsBackendKind.AUDIO_CPP, candidates=((model, "one"),))
    settings = factory(state)
    # Dropping to one entry removes the picker; the settings lead the menu, unseparated.
    assert len(settings) == len(items) - 1
    assert not settings[0].blank_line_before
    assert get_string_from(state, settings[0].label) == get_string_from(state, items[1].label)


@pytest.mark.parametrize(("remote", "model_id", "available_count", "expected"), [
    (True, "none", 2, "1"),
    (True, "none", 1, ""),
    (True, "omnivoice_audiocpp", 2, ""),
    (False, "omnivoice_audiocpp", 2, ""),
])
def test_remote_model_menu_opens_picker_immediately_when_selection_required(
        monkeypatch, remote, model_id, available_count, expected):
    from tts_audiobook_tool.tts import Tts, TtsRuntimeMode

    state = cast(State, SimpleNamespace(project=Project(tts_model_type=model_id)))
    captured = {}
    models = [TtsModelType.require_by_id("chatterbox_audiocpp"), TtsModelType.require_by_id("higgs_v3_audiocpp")]
    monkeypatch.setattr(model_menu_shared.MenuUtil, "menu", lambda **kwargs: captured.update(kwargs))
    if remote:
        monkeypatch.setattr(Tts, "_backend_mode", TtsRuntimeMode.REMOTE_CLIENT)
    monkeypatch.setattr(Tts, "get_available_tts_models", lambda **kwargs: models[:available_count])

    ModelMenuShared.menu(state)

    assert captured["initial_hotkey"] == expected
    if expected:
        picker = captured["items"](state)[0]
        assert get_string_from(state, picker.label).startswith("Select TTS model")


@pytest.mark.parametrize("available_count", [0, 2])
def test_remote_saved_local_model_keeps_settings_shell_without_local_controls(monkeypatch, available_count):
    # An offline saved Breeze selection is metadata, not a usable local runtime;
    # a multi-model server can still expose its existing remote picker.
    from tts_audiobook_tool.tts import Tts, TtsRuntimeMode

    project = Project(tts_model_type="breeze_tts_2_local",
                      last_audio_cpp_model_type="fireredtts3_audiocpp",
                      last_audio_cpp_model_id="fireredtts3-base")
    state = cast(State, SimpleNamespace(project=project))
    before = project.model_dump(exclude={"reason_pauses"})
    captured = {}
    models = [TtsModelType.require_by_id("omnivoice_audiocpp"),
              TtsModelType.require_by_id("higgs_v3_audiocpp")]
    monkeypatch.setattr(Tts, "_backend_mode", TtsRuntimeMode.REMOTE_CLIENT)
    monkeypatch.setattr(Tts, "get_available_tts_models", lambda **kwargs: models[:available_count])
    monkeypatch.setattr(model_menu_shared.MenuUtil, "menu", lambda **kwargs: captured.update(kwargs))
    monkeypatch.setattr(model_menu_shared, "get_local_definition",
                        lambda *_: pytest.fail("Remote menu must not construct local controls"))

    ModelMenuShared.menu(state)
    items = captured["items"](state)

    assert captured["heading"] == "Model settings"
    assert captured["initial_hotkey"] == ""
    assert len(items) == (1 if available_count > 1 else 0)
    if items:
        assert get_string_from(state, items[0].label).startswith("Select TTS model")
    assert ModelMenuShared.make_local_items(state) == []
    assert project.model_dump(exclude={"reason_pauses"}) == before


def test_remote_saved_local_model_suppresses_local_settings_guidance(monkeypatch):
    # A stale local wrapper/factory must not suggest loading a local checkpoint
    # or editing its parameters in a remote process, including on redraw.
    from tts_audiobook_tool.tts import Tts, TtsRuntimeMode

    state = cast(State, SimpleNamespace(project=Project(tts_model_type="mira_local")))
    captured = {}
    monkeypatch.setattr(Tts, "_backend_mode", TtsRuntimeMode.LOCAL)
    monkeypatch.setattr(model_menu_shared.MenuUtil, "menu", lambda **kwargs: captured.update(kwargs))
    ModelMenuShared.menu_wrapper(state, ModelMenuShared.make_local_items, subheading="Local checkpoint guidance")
    assert get_string_from(state, captured["subheading"])

    monkeypatch.setattr(Tts, "_backend_mode", TtsRuntimeMode.REMOTE_CLIENT)
    assert captured["items"](state) == []
    assert get_string_from(state, captured["subheading"]) == ""


@pytest.mark.parametrize("qualifier", ["", "Requires batch size 1."])
def test_rolling_continuation_subheading_preserves_paragraph_spacing(monkeypatch, qualifier):
    state = cast(State, SimpleNamespace(project=Project()))
    captured = {}
    monkeypatch.setattr(model_menu_shared.MenuUtil, "print_screen_heading", lambda *args, **kwargs: captured.update(kwargs))
    monkeypatch.setattr(model_menu_shared.ask, "ask_number_and_save", lambda *args, **kwargs: None)

    ModelMenuShared.ask_rolling_continuation(state, "rolling_cont", 10, qualifier_line=qualifier)

    text = captured["subheading"]
    assert not text.endswith("\n")
    expected = model_menu_shared.ROLLING_CONTINUATION_DESC
    if qualifier:
        expected += "\n\n" + qualifier
    assert text == expected


@pytest.mark.parametrize("current", [ModelTarget.hf("repo/current"), None])
def test_target_submenu_only_applies_changed_preset(monkeypatch, current) -> None:
    # With no stored target the default is already what runs, so choosing it is no change
    state = cast(State, SimpleNamespace())
    captured_items = []
    applied_targets: list[ModelTarget] = []

    def capture_menu(**kwargs) -> None:
        captured_items.extend(kwargs["items"])

    monkeypatch.setattr(model_menu_shared.MenuUtil, "menu", capture_menu)

    ModelMenuShared.target_submenu(
        state=state,
        heading="Model",
        preset_targets=[ModelTarget.hf("repo/current"), ModelTarget.hf("repo/other")],
        current_target=current,
        default_target=ModelTarget.hf("repo/current"),
        ask_custom_target=lambda: None,
        apply_target=applied_targets.append,
    )

    captured_items[0].handler(state, captured_items[0])
    captured_items[1].handler(state, captured_items[1])

    assert applied_targets == [ModelTarget.hf("repo/other")]


@pytest.mark.parametrize("current, expected_selected", [
    (None, "repo/default"),
    (ModelTarget.hf("repo/other"), "repo/other"),
    (ModelTarget.hf("owner/custom"), None),
])
def test_target_submenu_marks_effective_preset_selected(monkeypatch, current, expected_selected) -> None:
    # With no stored target the default is what runs, so it is marked selected;
    # a custom target marks no preset.
    from tts_audiobook_tool.text_util import strip_ansi_codes

    state = cast(State, SimpleNamespace())
    captured_items = []
    monkeypatch.setattr(model_menu_shared.MenuUtil, "menu",
                        lambda **kwargs: captured_items.extend(kwargs["items"]))

    ModelMenuShared.target_submenu(
        state=state,
        heading="Model",
        preset_targets=[ModelTarget.hf("repo/default"), ModelTarget.hf("repo/other")],
        current_target=current,
        default_target=ModelTarget.hf("repo/default"),
        ask_custom_target=lambda: None,
        apply_target=lambda _target: None,
    )

    labels = [strip_ansi_codes(str(item.label)) for item in captured_items[:-1]]
    selected = [label.split(" ")[0] for label in labels if "(selected)" in label]
    assert selected == ([expected_selected] if expected_selected else [])
    # The custom item's entry hint gives way to the current value once a custom target is set
    custom_label = strip_ansi_codes(str(captured_items[-1].label))
    if expected_selected is None:
        assert custom_label == "Enter custom model (currently: owner/custom)"
    else:
        assert custom_label == "Enter custom model (local directory or Hugging Face repo)"


@pytest.mark.parametrize("high_labels, advanced_labels", [
    ([], []),
    ([], ["a", "b"]),
    (["a", "b"], []),
    (["h1", "h2"], ["a1", "a2"]),
])
def test_make_grouped_items_has_a_single_advanced_section_header(high_labels, advanced_labels):
    # High-level items sort above one "Advanced" menu subheader, present whenever any
    # advanced item exists (even with no high-level ones); each group keeps order.
    from tts_audiobook_tool.menus.menu_util import MenuItem, MenuSubheader
    from tts_audiobook_tool.menus.model.model_menu_shared import MODEL_ADVANCED_SUBHEADER

    high_level = [MenuItem(label, lambda *_: None) for label in high_labels]
    advanced = [MenuItem(label, lambda *_: None) for label in advanced_labels]
    items = ModelMenuShared.make_grouped_items(high_level, advanced)

    expected = high_labels + ([MODEL_ADVANCED_SUBHEADER] if advanced_labels else []) + advanced_labels
    assert [item.label for item in items] == expected
    # Exactly one menu subheader, leading the advanced block; none when there are no knobs
    headers = [item.label for item in items if isinstance(item, MenuSubheader)]
    assert headers == ([MODEL_ADVANCED_SUBHEADER] if advanced_labels else [])


# --- ask_target: the L/H kind step, then a directory or a repo id ---

def run_ask_target(monkeypatch, *, hotkey, current=None, dir_path="", entered="", exist_error="",
                   spec=None, on_clear=None, prompts=None, presets=None, prefills=None,
                   show_subject=True, dialog_type=FileDialogType.GUI):
    """Runs `ask_target` with stubbed input; returns callbacks, errors, feedback, and dialog calls."""
    from tts_audiobook_tool.app_types.model_target import ModelTarget
    from tts_audiobook_tool.menus.model.model_menu_shared import TargetPromptSpec

    callbacks, errors, feedback, dialogs = [], [], [], []
    def ask_hotkey(prompt):
        if prompts is not None:
            prompts.append(prompt)
        return hotkey

    monkeypatch.setattr(model_menu_shared.ask, "ask_hotkey", ask_hotkey)
    monkeypatch.setattr(model_menu_shared.ask, "ask_dir_path",
                        lambda **kwargs: dialogs.append((FileDialogType.GUI, kwargs)) or dir_path)
    monkeypatch.setattr(model_menu_shared.ask, "ask_console_path",
                        lambda message: dialogs.append((FileDialogType.CONSOLE, message)) or dir_path)
    monkeypatch.setattr(model_menu_shared, "run_picker",
                        lambda picker: dialogs.append((FileDialogType.TUI, picker)) or dir_path)
    monkeypatch.setattr(model_menu_shared.ask, "ask_input",
                        lambda **kwargs: (prefills.append(kwargs["prefill"]) if prefills is not None else None)
                        or entered)
    monkeypatch.setattr(model_menu_shared.ask, "ask_error", errors.append)
    monkeypatch.setattr(model_menu_shared, "print_feedback", lambda *args, **_k: feedback.append(args))
    monkeypatch.setattr(ModelTarget, "exist_test", lambda self, markers=None: ("", exist_error))
    ModelMenuShared.ask_target(
        project=cast(Project, None),
        dialog_type=dialog_type,
        spec=spec or TargetPromptSpec(subject="Test model", hf_example="owner/repo"),
        current_target=current,
        callback=lambda _project, target: callbacks.append(target),
        on_clear=on_clear,
        preset_targets=presets,
        show_subject=show_subject,
    )
    return callbacks, errors, feedback, dialogs


@pytest.mark.parametrize("current", [
    None,
    ModelTarget.local("/d/w/voice/_.breeze_loras/shamir/checkpoint-step-000500"),
    ModelTarget.hf("owner/repo/sub/dir"),
])
def test_ask_target_shows_full_current_value_on_its_own_dim_line(monkeypatch, current):
    # The shared model/LoRA picker keeps the heading separate and never truncates its current value.
    lines = []
    monkeypatch.setattr(model_menu_shared, "printt", lambda text="": lines.append(text))

    run_ask_target(monkeypatch, hotkey="x", current=current)

    expected = ["Test model"]
    if current is not None:
        expected.append(
            f"{model_menu_shared.COL_DIM}Currently: {current.value} "
            f"({current.kind.label}){model_menu_shared.COL_DEFAULT}"
        )
    assert lines == expected + [""]


def test_ask_target_can_omit_subject_heading_named_by_the_callers_menu(monkeypatch):
    # Preset-list callers already head the screen with the model's name
    lines = []
    monkeypatch.setattr(model_menu_shared, "printt", lambda text="": lines.append(text))

    run_ask_target(monkeypatch, hotkey="x", show_subject=False)

    assert lines == [""]


def test_ask_target_show_hints_upfront_prints_plain_hint_lines_before_the_choice(monkeypatch):
    # The LoRA prompt offers L and H together, so both hints and the note show
    # between the current value and the choice, and the local step prints
    # nothing (the picker would otherwise leave the note stray on screen).
    from tts_audiobook_tool.menus.model.model_menu_shared import TargetPromptSpec
    lines = []
    monkeypatch.setattr(model_menu_shared, "printt", lambda text="": lines.append(text))
    spec = TargetPromptSpec(
        subject="Test LoRA", hf_hint="- hf rule", local_hint="- local rule\n  continued",
        note="train note", show_hints_upfront=True,
    )

    run_ask_target(monkeypatch, hotkey="l", current=ModelTarget.local("/tmp/checkpoint-500"), spec=spec)

    dim = model_menu_shared.COL_DIM
    assert lines == [
        "Test LoRA",
        f"{dim}Currently: /tmp/checkpoint-500 "
        f"(local directory){model_menu_shared.COL_DEFAULT}",
        "",
        "- hf rule",
        "- local rule\n  continued",
        f"{dim}train note",
        "",
        "",
    ]


@pytest.mark.parametrize("current, supports_clear, hotkey, should_clear", [
    (ModelTarget.local("/missing/checkpoint"), True, "c", True),
    (ModelTarget.hf("owner/repo"), True, "c", True),
    (None, True, "c", False),
    (ModelTarget.hf("owner/repo"), False, "c", False),
    (ModelTarget.hf("owner/repo"), True, "x", False),
])
def test_ask_target_clear_is_explicit_and_only_available_for_existing_targets(
        monkeypatch, current, supports_clear, hotkey, should_clear):
    # Clearing bypasses selection and existence validation, even for a missing target.
    cleared, prompts = [], []
    callbacks, errors, feedback, dialogs = run_ask_target(
        monkeypatch, hotkey=hotkey, current=current, exist_error="target missing",
        on_clear=(lambda: cleared.append(True)) if supports_clear else None, prompts=prompts,
    )
    assert cleared == ([True] if should_clear else [])
    assert callbacks == errors == feedback == dialogs == []
    assert (model_menu_shared.make_hotkey_string("C") in prompts[0]) == (
        current is not None and supports_clear
    )


@pytest.mark.parametrize("is_preset", [True, False])
def test_ask_target_treats_a_preset_current_target_as_no_custom_target(monkeypatch, is_preset):
    # A selected preset isn't a custom model: no current line, no clear, no prefill.
    # Re-entering its id is still caught as unchanged.
    current = ModelTarget.hf("owner/preset")
    presets = [current] if is_preset else [ModelTarget.hf("owner/other")]
    lines, prompts, prefills = [], [], []
    monkeypatch.setattr(model_menu_shared, "printt", lambda text="": lines.append(text))

    callbacks, _, feedback, _ = run_ask_target(
        monkeypatch, hotkey="h", current=current, entered="owner/preset", on_clear=lambda: None,
        presets=presets, prompts=prompts, prefills=prefills,
    )

    assert any("Currently:" in line for line in lines) == (not is_preset)
    assert (model_menu_shared.make_hotkey_string("C") in prompts[0]) == (not is_preset)
    assert prefills == (["" if is_preset else "owner/preset"])
    assert callbacks == []
    assert feedback == [("Already set",)]


@pytest.mark.parametrize("dialog_type", list(FileDialogType))
def test_ask_target_local_follows_the_file_dialog_preference(monkeypatch, tmp_path, dialog_type):
    # L uses only the selected backend and starts either browser beside the current target.
    current = ModelTarget.local(str(tmp_path / "checkpoint-500"))
    destination = tmp_path / "checkpoint-900"
    destination.mkdir()
    callbacks, errors, _, dialogs = run_ask_target(
        monkeypatch, hotkey="l", current=current, dir_path=str(destination), dialog_type=dialog_type,
    )
    assert callbacks == [ModelTarget.local(str(destination))] and not errors
    [(used_type, prompt)] = dialogs
    assert used_type is dialog_type
    if used_type is FileDialogType.TUI:
        assert prompt._location == tmp_path.resolve()  # Initial location, before the screen mounts.
        assert prompt.spec == model_menu_shared.PickSpec.choose_directory()
    elif used_type is FileDialogType.GUI:
        assert prompt["initialdir"] == str(tmp_path)


def test_ask_target_local_tui_cancel_does_not_validate_or_apply(monkeypatch):
    # If validation runs after cancellation, the stub will report an error.
    callbacks, errors, feedback, dialogs = run_ask_target(
        monkeypatch, hotkey="l", dialog_type=FileDialogType.TUI, exist_error="unexpected validation",
    )
    assert callbacks == errors == feedback == []
    [(used_type, _)] = dialogs
    assert used_type is FileDialogType.TUI


def test_ask_target_hf_accepts_repo_ids_subfolders_and_pasted_urls(monkeypatch):
    from tts_audiobook_tool.app_types.model_target import ModelTarget
    entered = "https://huggingface.co/owner/repo/tree/main/sub/dir"
    callbacks, errors, _, dialogs = run_ask_target(monkeypatch, hotkey="h", entered=entered)
    assert callbacks == [ModelTarget.hf("owner/repo/sub/dir")] and not errors and not dialogs


@pytest.mark.parametrize("hotkey,dir_path,entered", [
    ("\r", "", ""),  # neither L nor H
    ("x", "", ""),
    ("\x03", "", ""),  # Ctrl-C
    ("l", "", ""),  # cancelled dialog
    ("h", "", ""),  # empty entry
])
def test_ask_target_aborts_quietly(monkeypatch, hotkey, dir_path, entered):
    callbacks, errors, feedback, _ = run_ask_target(monkeypatch, hotkey=hotkey, dir_path=dir_path, entered=entered)
    assert callbacks == [] and errors == [] and feedback == []


def test_ask_target_hf_rejects_a_local_path_and_points_to_l(monkeypatch):
    callbacks, errors, _, _ = run_ask_target(monkeypatch, hotkey="h", entered="/home/lee/models/x")
    assert callbacks == []
    assert len(errors) == 1 and "Not a valid Hugging Face repo id" in errors[0] and "local directory" in errors[0]


def test_ask_target_same_kind_and_value_is_already_set(monkeypatch):
    from tts_audiobook_tool.app_types.model_target import ModelTarget
    callbacks, _, feedback, _ = run_ask_target(
        monkeypatch, hotkey="h", current=ModelTarget.hf("owner/repo"), entered="owner/repo")
    assert callbacks == [] and feedback == [("Already set",)]


def test_ask_target_switching_kind_with_the_same_value_is_a_change(monkeypatch, tmp_path):
    # A repo-shaped string chosen as a local directory is a different target
    from tts_audiobook_tool.app_types.model_target import ModelTarget
    callbacks, _, _, _ = run_ask_target(
        monkeypatch, hotkey="l", current=ModelTarget.hf("owner/repo"), dir_path="owner/repo")
    assert callbacks == [ModelTarget.local("owner/repo")]


def test_ask_target_reports_a_failed_existence_check(monkeypatch):
    callbacks, errors, _, _ = run_ask_target(monkeypatch, hotkey="h", entered="owner/repo",
                                             exist_error="Hugging Face repo not found or gated: owner/repo")
    assert callbacks == [] and errors == ["Hugging Face repo not found or gated: owner/repo"]
