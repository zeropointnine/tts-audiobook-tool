from types import SimpleNamespace
from typing import Any, cast

import pytest

import tts_audiobook_tool.menus.real_time_playback_menu as menu_module
from tts_audiobook_tool.menus.menu_util import MenuItem, MenuUtil, MenuSubheader
from tts_audiobook_tool.menus.real_time_playback_menu import RealTimePlaybackMenu, do_start
from tts_audiobook_tool.state import State
from tts_audiobook_tool.text_util import strip_ansi_codes
from tts_audiobook_tool.tts_models.tts_model_type import TtsModelType


def _make_state(
    *,
    phrase_groups: list[object] | None = None,
    realtime_line_range: tuple[int, int] | None = None,
) -> State:
    project = SimpleNamespace(
        phrase_groups=phrase_groups if phrase_groups is not None else [object(), object(), object()],
        realtime_line_range=realtime_line_range,
        realtime_save=True,
        get_tts_model_type=lambda: TtsModelType.require_by_id("none"),
        save=lambda: None,
    )
    return cast(State, SimpleNamespace(project=project, prefs=object()))


def test_menu_omits_text_source_and_keeps_project_options(monkeypatch) -> None:
    state = _make_state()
    captured: dict[str, Any] = {}

    def capture_menu(_state: State, _heading: str, items: list[MenuItem], **_kwargs: Any) -> None:
        captured["items"] = items

    monkeypatch.setattr(MenuUtil, "menu", capture_menu)
    monkeypatch.setattr(
        menu_module.readiness,
        "get_generate_blocker_text",
        lambda _state, verbose: "",
    )

    RealTimePlaybackMenu.menu(state)

    items = captured["items"]
    labels = [
        strip_ansi_codes(item.label(state) if callable(item.label) else item.label)
        for item in items
    ]
    assert labels == [
        "Start",
        "Options",
        "Line range (currently: all)",
        "Save output (currently: True)",
    ]
    # "Options" is now a non-selectable section-header entry above the two options
    assert isinstance(items[1], MenuSubheader) and items[1].label == "Options"


@pytest.mark.parametrize(
    ("line_range", "expected"),
    [
        ((2, 3), "2-3 end"),
        ((1, 3), "1-3 end"),
        ((2, 2), "2-2"),
        (None, "all"),
        ((0, 0), "all"),
    ],
)
def test_menu_line_range_marks_source_end(monkeypatch, line_range, expected) -> None:
    # Only explicit ranges reaching the final source line get the end marker.
    state = _make_state(realtime_line_range=line_range)
    labels: list[str] = []

    def capture_menu(_state, _heading, items, **_kwargs):
        # Index 1 is the "Options" menu subheader; the Line range item follows it
        labels.append(strip_ansi_codes(items[2].label(state)))

    monkeypatch.setattr(MenuUtil, "menu", capture_menu)

    RealTimePlaybackMenu.menu(state)

    assert labels == [f"Line range (currently: {expected})"]


def test_line_range_uses_project_text_and_persists_selection(monkeypatch) -> None:
    save_calls: list[None] = []
    state = _make_state(phrase_groups=[object()] * 5, realtime_line_range=(2, 3))
    state.project.save = lambda: save_calls.append(None)  # type: ignore[method-assign]
    feedback: list[tuple[object, ...]] = []

    monkeypatch.setattr(menu_module, "printt", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(menu_module.ask, "ask_input", lambda **_kwargs: "3-5")
    monkeypatch.setattr(
        menu_module,
        "print_feedback",
        lambda *args, **_kwargs: feedback.append(args),
    )

    RealTimePlaybackMenu.ask_line_range(state)

    assert state.project.realtime_line_range == (3, 5)
    assert save_calls == [None]
    assert feedback == [("Line range set:", "3-5 (end)")]


def test_start_always_passes_project_text_and_range(monkeypatch) -> None:
    from tts_audiobook_tool.menus.voice.voice_menu_shared import VoiceMenuShared
    monkeypatch.setattr(VoiceMenuShared, "validate_voices", staticmethod(lambda _state, **_kwargs: True))
    phrase_groups = [object(), object()]
    state = _make_state(phrase_groups=phrase_groups, realtime_line_range=(2, 2))
    calls: list[tuple[State, list[object], tuple[int, int] | None]] = []

    # `do_start` gates on the run-readiness report, not the menu-label report.
    monkeypatch.setattr(menu_module, "get_sound_output_error", lambda: "")
    monkeypatch.setattr(
        menu_module.readiness,
        "get_run_blocker_text",
        lambda _state, verbose: "",
    )
    monkeypatch.setattr(
        menu_module.app_hint_util,
        "show_pre_inference_hints",
        lambda _prefs, _project, **_kwargs: True,
    )
    monkeypatch.setattr(menu_module.ask, "can_hotkey", False)
    monkeypatch.setattr(
        menu_module,
        "run_real_time_playback_modal",
        lambda *, state, phrase_groups, line_range: calls.append(
            (state, phrase_groups, line_range)
        ),
    )

    do_start(state)

    assert calls == [(state, phrase_groups, (2, 2))]


def test_start_rejects_missing_project_text(monkeypatch) -> None:
    state = _make_state(phrase_groups=[])
    errors: list[str] = []
    launches: list[None] = []

    monkeypatch.setattr(menu_module.ask, "ask_error", errors.append)
    monkeypatch.setattr(
        menu_module,
        "run_real_time_playback_modal",
        lambda **_kwargs: launches.append(None),
    )

    do_start(state)

    assert errors == ["No text segments specified"]
    assert launches == []


def test_start_waits_for_enter_after_reporting_unavailable_sound_output(monkeypatch, capsys) -> None:
    # No model refresh, confirmation prompt, or playback launch without a speaker.
    error = "No default audio output device is available."
    output_before_prompt: list[str] = []
    monkeypatch.setattr(menu_module, "get_sound_output_error", lambda: error)
    monkeypatch.setattr(
        menu_module.ask, "ask_enter_to_continue",
        lambda: output_before_prompt.append(capsys.readouterr().out),
    )
    monkeypatch.setattr(
        menu_module.readiness, "get_run_blocker_text",
        lambda *_args, **_kwargs: pytest.fail("unexpected remote/model readiness check"),
    )
    monkeypatch.setattr(
        menu_module.app_hint_util, "show_pre_inference_hints",
        lambda *_args, **_kwargs: pytest.fail("unexpected confirmation prompt"),
    )
    monkeypatch.setattr(
        menu_module, "run_real_time_playback_modal",
        lambda **_kwargs: pytest.fail("unexpected launch"),
    )

    do_start(_make_state())

    assert len(output_before_prompt) == 1
    assert error in output_before_prompt[0]


@pytest.mark.parametrize(
    ("line_range", "expected_indices"),
    [(None, [0, 1, 2]), ((0, 0), [0, 1, 2]), ((2, 3), [1, 2]),
     ((0, 2), [0, 1]), ((3, 2), [])],
)
@pytest.mark.parametrize("valid", [True, False])
def test_start_preflight_matches_runtime_range(monkeypatch, line_range, expected_indices, valid) -> None:
    from tts_audiobook_tool.menus.voice.voice_menu_shared import VoiceMenuShared

    state = _make_state(realtime_line_range=line_range)
    resolved: list[list[int]] = []
    scopes: list[list[int]] = []
    launches: list[dict] = []

    def resolve(project, phrase_indices):
        assert project is state.project
        resolved.append(list(phrase_indices))
        return [1] if expected_indices else []

    def validate(_state, *, voice_indices):
        assert _state is state
        scopes.append(list(voice_indices))
        return valid

    monkeypatch.setattr(menu_module.ProjectVoiceUtil, "get_job_voice_indices", staticmethod(resolve))
    monkeypatch.setattr(VoiceMenuShared, "validate_voices", staticmethod(validate))
    monkeypatch.setattr(menu_module, "get_sound_output_error", lambda: "")
    monkeypatch.setattr(menu_module.readiness, "get_run_blocker_text", lambda *_args, **_kwargs: "")
    monkeypatch.setattr(menu_module.app_hint_util, "show_pre_inference_hints", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(menu_module.ask, "can_hotkey", False)
    monkeypatch.setattr(menu_module, "run_real_time_playback_modal", lambda **kwargs: launches.append(kwargs))

    do_start(state)

    assert resolved == [expected_indices]
    assert scopes == ([[1]] if expected_indices else [[]])
    assert len(launches) == int(valid)
    if valid:
        assert launches[0]["line_range"] == (None if line_range == (0, 0) else line_range)
