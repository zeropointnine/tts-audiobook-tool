from types import SimpleNamespace
from typing import cast

import pytest

from tts_audiobook_tool.app_types import FileDialogType, SttConfig, SttVariant
from tts_audiobook_tool.app_support.remote_tts_discovery import (
    RemoteTtsDiscovery, RemoteTtsIssue, RemoteTtsSnapshot,
)
from tts_audiobook_tool.menus import options_menu
from tts_audiobook_tool.menus.menu_util import MenuItem, MenuUtil, MenuSubheader, get_string_from
from tts_audiobook_tool.menus.options_menu import OptionsMenu
from tts_audiobook_tool.prefs import Prefs
from tts_audiobook_tool.state import State
from tts_audiobook_tool.stt import Stt
from tts_audiobook_tool.text_util import strip_ansi_codes
from tts_audiobook_tool.tts import Tts
from tts_audiobook_tool.tts_models.model_spec import TtsBackendKind
from tts_audiobook_tool.tts_models.tts_model_type import TtsModelType
from tts_audiobook_tool.util import make_menu_label


@pytest.fixture(autouse=True)
def isolate_remote_discovery(monkeypatch):
    monkeypatch.setattr(RemoteTtsDiscovery, "get_snapshot", lambda: RemoteTtsSnapshot())
    monkeypatch.setattr(RemoteTtsDiscovery, "refresh", lambda *, force=False: RemoteTtsDiscovery.get_snapshot())


@pytest.mark.parametrize("count", [0, 1, 5])
def test_refresh_label_counts_compatible_audio_cpp_models(monkeypatch, count):
    model = TtsModelType.require_by_id("chatterbox_audiocpp")
    snapshot = RemoteTtsSnapshot(
        backend_kind=TtsBackendKind.AUDIO_CPP,
        models=tuple({"id": f"server-{i}"} for i in range(count + 2)),
        candidates=tuple((model, f"server-{i}") for i in range(count)),
        issue=RemoteTtsIssue("no_supported_models", "No supported models") if count == 0 else None,
    )
    monkeypatch.setattr(RemoteTtsDiscovery, "get_snapshot", lambda: snapshot)
    monkeypatch.setattr(RemoteTtsDiscovery, "refresh", lambda *a, **kw: pytest.fail("Label must not probe"))
    noun = "model" if count == 1 else "models"
    value = f"{count} supported {noun} available"

    label = OptionsMenu.make_refresh_remote_tts_label()

    assert label == make_menu_label("Refresh server info", value)
    assert strip_ansi_codes(label) == f"Refresh server info (currently: {value})"


@pytest.mark.parametrize(("count", "noun"), [(0, "models"), (1, "model"), (5, "models")])
def test_refresh_feedback_pluralizes_compatible_models(monkeypatch, count, noun):
    model = TtsModelType.require_by_id("chatterbox_audiocpp")
    snapshot = RemoteTtsSnapshot(
        backend_kind=TtsBackendKind.AUDIO_CPP,
        candidates=tuple((model, f"server-{i}") for i in range(count)),
    )
    state = cast(State, SimpleNamespace(project=object()))
    monkeypatch.setattr(RemoteTtsDiscovery, "refresh", lambda *, force: snapshot)
    monkeypatch.setattr(Tts, "bind_project", lambda project: None)
    feedback = []
    monkeypatch.setattr(options_menu, "print_feedback", lambda *args, **kwargs: feedback.append((args, kwargs)))

    OptionsMenu.refresh_remote_tts(state)

    assert feedback == [(
        ("Remote TTS server refreshed:", f"audio_cpp, {count} supported {noun}"),
        {"long_pause": True},
    )]


@pytest.mark.parametrize("backend", [None, TtsBackendKind.SGL_OMNI])
def test_refresh_label_unchanged_for_other_or_unknown_backends(monkeypatch, backend):
    monkeypatch.setattr(RemoteTtsDiscovery, "get_snapshot", lambda: RemoteTtsSnapshot(backend_kind=backend))

    assert OptionsMenu.make_refresh_remote_tts_label() == "Refresh server info"


@pytest.mark.parametrize("remote_mode", [False, True])
def test_options_refresh_item_is_remote_only_and_uses_latest_snapshot(monkeypatch, remote_mode):
    state = cast(State, SimpleNamespace(
        project=SimpleNamespace(get_tts_model_type=lambda: TtsModelType.require_by_id("none")),
        prefs=SimpleNamespace(
            aac_bitrate="128k", save_gen_log=False, save_debug_files=False, import_limit_silence_enabled=False,
            file_dialog_type=FileDialogType.TUI,
            remote_tts_url="http://remote.example:8111", llm_url="",
        ),
    ))
    captured: list[MenuItem] = []
    monkeypatch.setattr(Tts, "is_remote_mode", lambda: remote_mode)
    monkeypatch.setattr(Stt, "should_use_mlx_whisper", lambda: True)
    monkeypatch.setattr(MenuUtil, "menu", lambda current, heading, items, **kw: captured.extend(items(current)))

    OptionsMenu.menu(state)

    if not remote_mode:
        labels = [item.label(state) if callable(item.label) else item.label for item in captured]
        assert not any(label.startswith("Refresh server info") for label in labels)
        return

    refresh_item = captured[2]
    assert callable(refresh_item.label)
    monkeypatch.setattr(RemoteTtsDiscovery, "get_snapshot", lambda: RemoteTtsSnapshot())
    assert refresh_item.label(state) == "Refresh server info"
    model = TtsModelType.require_by_id("chatterbox_audiocpp")
    monkeypatch.setattr(RemoteTtsDiscovery, "get_snapshot", lambda: RemoteTtsSnapshot(
        backend_kind=TtsBackendKind.AUDIO_CPP,
        candidates=((model, "server-id"),),
    ))
    assert strip_ansi_codes(refresh_item.label(state)) == (
        "Refresh server info (currently: 1 supported model available)"
    )


@pytest.mark.parametrize("server_state", ["loaded", "unloaded", "unavailable", "not_configured", "invalid_models"])
def test_remote_options_refreshes_before_rendering_on_each_entry(monkeypatch, server_state):
    model = TtsModelType.require_by_id("chatterbox_audiocpp")
    stale = RemoteTtsSnapshot(backend_kind=TtsBackendKind.SGL_OMNI)
    fresh = (RemoteTtsSnapshot(
        backend_kind=TtsBackendKind.AUDIO_CPP,
        models=({"id": "server-model", "loaded": server_state == "loaded"},),
        candidates=((model, "server-model"),),
    ) if server_state in ("loaded", "unloaded") else RemoteTtsSnapshot(
        issue=RemoteTtsIssue(server_state, "Server discovery failed"),
    ))
    snapshots = [stale]
    events = []
    state = cast(State, SimpleNamespace(
        project=SimpleNamespace(get_tts_model_type=lambda: TtsModelType.require_by_id("none")),
        prefs=SimpleNamespace(
            aac_bitrate="128k", save_gen_log=False, save_debug_files=False, import_limit_silence_enabled=False,
            file_dialog_type=FileDialogType.TUI,
            remote_tts_url="http://server.test", llm_url="",
        ),
    ))
    monkeypatch.setattr(Tts, "is_remote_mode", lambda: True)
    monkeypatch.setattr(Stt, "should_use_mlx_whisper", lambda: True)
    monkeypatch.setattr(RemoteTtsDiscovery, "get_snapshot", lambda: snapshots[0])

    def refresh(*, force):
        assert force is True
        events.append("refresh")
        snapshots[0] = fresh
        return fresh

    def render(current, heading, items, **kwargs):
        assert events[-1] == "refresh"
        assert RemoteTtsDiscovery.get_snapshot() is fresh
        events.append("render")
        controls = items(current)
        labels = [strip_ansi_codes(item.label(current) if callable(item.label) else item.label) for item in controls]
        assert ("Unload audio.cpp models" in labels) == (server_state == "loaded")
        # The remote server menu subheader leads the menu
        assert isinstance(controls[0], MenuSubheader)
        assert callable(controls[0].label)
        if fresh.backend_kind is TtsBackendKind.AUDIO_CPP:
            assert controls[0].label(current) == "Remote TTS server (audio.cpp)"
            assert labels[2] == "Refresh server info (currently: 1 supported model available)"
        else:
            assert controls[0].label(current) == "Remote TTS server"
            assert labels[2] == "Refresh server info"

    monkeypatch.setattr(RemoteTtsDiscovery, "refresh", refresh)
    monkeypatch.setattr(MenuUtil, "menu", render)

    for _ in range(2):
        snapshots[0] = stale
        OptionsMenu.menu(state)

    assert events == ["refresh", "render", "refresh", "render"]


@pytest.mark.parametrize("remote_mode", [False, True])
def test_options_redraw_does_not_force_another_refresh(monkeypatch, remote_mode):
    from tts_audiobook_tool.menus import menu_util

    render_menu = MenuUtil.menu
    state, items = capture_options_items(
        monkeypatch, remote_mode=remote_mode, model_id="none", use_mlx_whisper=True,
    )
    events = []

    def refresh(*, force=False):
        assert remote_mode, "Local Options must not refresh server discovery"
        assert force is True
        events.append("refresh")
        return RemoteTtsDiscovery.get_snapshot()

    monkeypatch.setattr(RemoteTtsDiscovery, "refresh", refresh)
    monkeypatch.setattr(MenuUtil, "menu", render_menu)
    monkeypatch.setattr(menu_util.MenuStatus, "prepare_tts", lambda state: events.append("prepare"))
    monkeypatch.setattr(menu_util.MenuStatus, "show_pending_tts_model_hint", lambda *a, **kw: None)
    monkeypatch.setattr(MenuUtil, "print_heading", lambda *a, **kw: events.append("heading"))
    monkeypatch.setattr(MenuUtil, "is_first_submenu", False)
    monkeypatch.setattr(menu_util, "printt", lambda *a, **kw: None)
    monkeypatch.setattr(menu_util.ask, "can_hotkey", False)
    # Headers carry no hotkey; sequential hotkeys count only selectable items,
    # so the LLM item's hotkey follows its position among selectable items.
    selectable = [item for item in items if not isinstance(item, MenuSubheader)]
    llm_index = next(i for i, item in enumerate(selectable) if callable(item.label) and "LLM settings" in item.label(state))
    hotkeys = iter([str(llm_index + 1), ""])
    monkeypatch.setattr(menu_util.ask, "ask_hotkey", lambda: next(hotkeys))
    monkeypatch.setattr(options_menu.LlmSettingsMenu, "menu", lambda state: events.append("action"))

    OptionsMenu.menu(state)

    assert events == (["refresh"] if remote_mode else []) + [
        "prepare", "heading", "action", "prepare", "heading",
    ]


@pytest.mark.parametrize(("backend", "expected"), [
    (None, "Remote TTS server"),
    (TtsBackendKind.AUDIO_CPP, "Remote TTS server (audio.cpp)"),
    (TtsBackendKind.SGL_OMNI, "Remote TTS server (SGL-Omni)"),
])
def test_remote_heading_uses_cached_backend(monkeypatch, backend, expected):
    monkeypatch.setattr(RemoteTtsDiscovery, "get_snapshot", lambda: RemoteTtsSnapshot(backend_kind=backend))
    monkeypatch.setattr(RemoteTtsDiscovery, "refresh", lambda *a, **kw: pytest.fail("Heading must not probe"))

    assert OptionsMenu.make_remote_tts_section_header() == expected


def capture_options_items(monkeypatch, *, remote_mode, model_id, use_mlx_whisper=False, has_gpu=True):
    import torch

    state = cast(State, SimpleNamespace(
        project=SimpleNamespace(get_tts_model_type=lambda: TtsModelType.require_by_id(model_id)),
        prefs=SimpleNamespace(
            aac_bitrate="128k", save_gen_log=False, save_debug_files=False, import_limit_silence_enabled=False,
            file_dialog_type=FileDialogType.TUI,
            remote_tts_url="http://127.0.0.1:8080", llm_url="",
            stt_variant=SttVariant.get_default(), stt_config=SttConfig.CUDA_FLOAT16,
            tts_force_cpu=False,
        ),
    ))
    captured: list[MenuItem] = []
    monkeypatch.setattr(Tts, "is_remote_mode", lambda: remote_mode)
    monkeypatch.setattr(Stt, "should_use_mlx_whisper", lambda: use_mlx_whisper)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: has_gpu)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(MenuUtil, "menu", lambda current, heading, items, **kw: captured.extend(items(current)))

    OptionsMenu.menu(state)
    return state, captured


@pytest.mark.parametrize("model_id", ["echo_tts_audiocpp", "none", "chatterbox_local"])
@pytest.mark.parametrize("use_mlx_whisper", [False, True])
def test_remote_options_groups_about_before_local_controls(monkeypatch, model_id, use_mlx_whisper):
    state, items = capture_options_items(
        monkeypatch, remote_mode=True, model_id=model_id, use_mlx_whisper=use_mlx_whisper,
    )
    monkeypatch.setattr(RemoteTtsDiscovery, "get_snapshot", lambda: RemoteTtsSnapshot())
    labels = [strip_ansi_codes(item.label(state) if callable(item.label) else item.label) for item in items]
    has_about = model_id != "none"

    # The remote server menu subheader leads the menu, then Server URL and Refresh
    assert isinstance(items[0], MenuSubheader)
    assert items[0].label(state) == "Remote TTS server"
    assert labels[1].startswith("Server URL (currently: ")
    assert labels[2] == "Refresh server info"
    if has_about:
        model_name = state.project.get_tts_model_type().value.ui["proper_name"]
        assert labels[3] == f"About current TTS model: {model_name}"
        called = []
        monkeypatch.setattr(options_menu, "print_about_model", called.append)
        items[3].handler(state, items[3])
        assert called == [state]
    else:
        assert not any("About" in label for label in labels)
    assert not any("Force CPU" in label for label in labels)

    # The speech-to-text menu subheader follows About (when present)
    stt_index = 4 if has_about else 3
    assert isinstance(items[stt_index], MenuSubheader)
    assert items[stt_index].label == "Speech-to-text model"
    if not use_mlx_whisper:
        assert labels[stt_index + 1].startswith("Whisper model (currently: ")
        assert labels[stt_index + 2].startswith("Whisper device (currently: CUDA, float16")
    # "Unload local models" closes the section, right before "Various options"
    various_index = next(i for i, item in enumerate(items)
                         if isinstance(item, MenuSubheader) and item.label == "Various options")
    assert labels[various_index - 1] == "Unload local models"
    assert labels[various_index + 1].startswith("LLM settings")
    assert all(not item.hotkey for item in items)


@pytest.mark.parametrize("model_id", ["chatterbox_local", "none"])
@pytest.mark.parametrize("has_gpu", [False, True])
@pytest.mark.parametrize("use_mlx_whisper", [False, True])
def test_local_options_order(monkeypatch, model_id, has_gpu, use_mlx_whisper):
    state, items = capture_options_items(
        monkeypatch, remote_mode=False, model_id=model_id,
        use_mlx_whisper=use_mlx_whisper, has_gpu=has_gpu,
    )
    labels = [strip_ansi_codes(item.label(state) if callable(item.label) else item.label) for item in items]
    # The "Model options" header (present only with whisper controls) sits above
    # them; mlx whisper offers none, so the model items below start the menu.
    model_start = 0 if use_mlx_whisper else 3

    if not use_mlx_whisper:
        assert labels[1].startswith("Whisper model (currently: ")
        assert labels[2].startswith("Whisper device (currently: CUDA, float16")
        assert isinstance(items[0], MenuSubheader)
        assert items[0].label == "Model options"
    model_labels = []
    if model_id != "none":
        if has_gpu:
            model_labels.append("TTS model - Force CPU (currently: False default)")
        model_labels.append("TTS model - About Chatterbox TTS")
    model_labels.append("Unload models")
    various_start = model_start + len(model_labels)
    assert labels[model_start:various_start] == model_labels
    assert isinstance(items[various_start], MenuSubheader)
    assert items[various_start].label == "Various options"
    assert all(not item.hotkey for item in items)
    assert not any("Server URL" in label or "Refresh server info" in label for label in labels)


@pytest.mark.parametrize(("remote_mode", "model_id"), [
    (True, "echo_tts_audiocpp"), (True, "none"),
    (False, "chatterbox_local"), (False, "none"),
])
@pytest.mark.parametrize("use_mlx_whisper", [False, True])
def test_options_menu_assigns_sequential_hotkeys_in_display_order(monkeypatch, remote_mode, model_id, use_mlx_whisper):
    from tts_audiobook_tool.menus import menu_util

    render_menu = MenuUtil.menu
    state, items = capture_options_items(
        monkeypatch, remote_mode=remote_mode, model_id=model_id, use_mlx_whisper=use_mlx_whisper,
    )
    assert all(not item.hotkey for item in items)
    monkeypatch.setattr(RemoteTtsDiscovery, "get_snapshot", lambda: RemoteTtsSnapshot())
    monkeypatch.setattr(menu_util.MenuStatus, "prepare_tts", lambda state: None)
    monkeypatch.setattr(menu_util.MenuStatus, "show_pending_tts_model_hint", lambda *a, **kw: None)
    monkeypatch.setattr(MenuUtil, "print_heading", lambda *a, **kw: None)
    monkeypatch.setattr(MenuUtil, "is_first_submenu", False)
    monkeypatch.setattr(menu_util.ask, "can_hotkey", False)
    monkeypatch.setattr(menu_util.ask, "ask_hotkey", lambda: "")
    output = []
    monkeypatch.setattr(menu_util, "printt", lambda text="": output.append(strip_ansi_codes(text)))

    render_menu(state, "Options", items)

    # Menu subheaders carry no hotkey; sequential hotkeys count only selectable items.
    selectable = [item for item in items if not isinstance(item, MenuSubheader)]
    assert all(item.hotkey == "" for item in items if isinstance(item, MenuSubheader))
    expected_hotkeys = list("123456789abcdefghijklmnopqrstuvwxyz")[:len(selectable)]
    assert [item.hotkey for item in selectable] == expected_hotkeys
    rendered_items = [line for line in output if line.startswith("  [")]
    labels = [strip_ansi_codes(item.label(state) if callable(item.label) else item.label) for item in selectable]
    assert rendered_items == [
        f"  [{hotkey.upper()}] {label}" for hotkey, label in zip(expected_hotkeys, labels)
    ]

    # Program preferences is the last section, with the hint reset last.
    preferences_start = output.index("  Program preferences")
    assert [line for line in output[preferences_start + 1:] if line.strip()] == rendered_items[-4:]
    assert labels[-4].startswith("File dialogs (currently: ")
    assert labels[-3].startswith("Save log files")
    assert labels[-2].startswith("Save debug files")
    assert labels[-1] == "Reset contextual hints"


def test_file_dialog_item_opens_submenu_and_saves_selection(monkeypatch, prefs_path):
    # Select a submenu item through MenuUtil and verify the new value survives reloading.
    state, items = capture_options_items(monkeypatch, remote_mode=False, model_id="none")
    state.prefs = Prefs()
    monkeypatch.setattr(options_menu, "print_feedback", lambda *args: None)

    def select_gui(*, state, heading, items, **kwargs):
        assert heading == "File dialogs"
        assert kwargs["subheading"].splitlines() == [
            "Choose the interface type for file/folder dialogs",
            "(eg, for selecting sound clips or other files or folders)",
        ]
        assert [item.data for item in items] == list(FileDialogType)
        labels = [strip_ansi_codes(get_string_from(state, item.label)) for item in items]
        assert labels == ["Terminal UI dialog (default) (selected)", "System dialog", "Text input"]
        gui_item = items[1]
        gui_item.handler(state, gui_item)

    monkeypatch.setattr(MenuUtil, "menu", select_gui)
    file_dialog = items[-4]
    file_dialog.handler(state, file_dialog)

    assert Prefs.load().file_dialog_type is FileDialogType.GUI
    assert FileDialogType.GUI.label in get_string_from(state, file_dialog.label)


@pytest.mark.parametrize("value", [
    "localhost:bad", "http://[broken", "http://", "ftp://example.test",
    "http://localhost:99999", "http://exa mple.test",
])
def test_malformed_remote_url_edit_does_not_persist_or_bind(monkeypatch, value):
    saved = []
    errors = []
    state = cast(State, SimpleNamespace(
        project=object(),
        prefs=SimpleNamespace(remote_tts_url="http://original.test", save=lambda: saved.append(True)),
    ))
    def ask_url(*, prefill):
        assert prefill == "http://original.test"
        return value

    monkeypatch.setattr(options_menu.AskAdvanced, "ask", ask_url)
    monkeypatch.setattr(options_menu.ask, "ask_error", errors.append)
    monkeypatch.setattr(Tts, "bind_project", lambda project: pytest.fail("Invalid edit must not bind"))
    monkeypatch.setattr(options_menu, "print_feedback", lambda *a, **kw: pytest.fail("Invalid edit must not report success"))

    OptionsMenu.ask_remote_tts_url(state)

    assert state.prefs.remote_tts_url == "http://original.test"
    assert saved == []
    assert len(errors) == 1
    assert "Invalid remote TTS server URL" in errors[0]


@pytest.mark.parametrize(("value", "expected"), [
    (" localhost:8000/ ", "http://localhost:8000"),
    ("https://example.test/api/", "https://example.test/api"),
    ("http://[::1]:8000/", "http://[::1]:8000"),
])
def test_valid_remote_url_edit_saves_before_binding(monkeypatch, value, expected):
    events = []
    state = cast(State, SimpleNamespace(
        project=object(),
        prefs=SimpleNamespace(remote_tts_url="http://original.test", save=lambda: events.append("save")),
    ))
    def ask_url(*, prefill):
        assert prefill == "http://original.test"
        return value

    monkeypatch.setattr(options_menu.AskAdvanced, "ask", ask_url)
    monkeypatch.setattr(options_menu.ask, "ask_error", lambda message: pytest.fail(message))
    monkeypatch.setattr(Tts, "bind_project", lambda project: events.append("bind"))
    monkeypatch.setattr(options_menu, "print_feedback", lambda *a, **kw: events.append("feedback"))

    OptionsMenu.ask_remote_tts_url(state)

    assert state.prefs.remote_tts_url == expected
    assert events == ["save", "bind", "feedback"]


def test_unmodified_remote_url_edit_is_ignored(monkeypatch):
    # Pressing enter on the prefilled value is a no-op: app convention treats an
    # unmodified enter as "ignore" (same as the LLM settings prompts).
    state = cast(State, SimpleNamespace(
        project=object(),
        prefs=SimpleNamespace(
            remote_tts_url="http://original.test",
            save=lambda: pytest.fail("Unmodified enter must not save"),
        ),
    ))
    monkeypatch.setattr(options_menu.AskAdvanced, "ask", lambda *, prefill: prefill)
    monkeypatch.setattr(Tts, "bind_project", lambda project: pytest.fail("Unmodified enter must not bind"))
    monkeypatch.setattr(
        options_menu, "print_feedback",
        lambda *a, **kw: pytest.fail("Unmodified enter must not report success"),
    )

    OptionsMenu.ask_remote_tts_url(state)

    assert state.prefs.remote_tts_url == "http://original.test"


@pytest.mark.parametrize("model_id", ["echo_tts_audiocpp", "none"])
@pytest.mark.parametrize("use_mlx_whisper", [False, True])
def test_audio_cpp_unload_uses_all_cached_models_and_follows_about(monkeypatch, model_id, use_mlx_whisper):
    snapshot = RemoteTtsSnapshot(
        backend_kind=TtsBackendKind.AUDIO_CPP,
        models=({"id": "unsupported-model", "loaded": True},),
        issue=RemoteTtsIssue("no_supported_models", "No supported models"),
    )
    monkeypatch.setattr(RemoteTtsDiscovery, "get_snapshot", lambda: snapshot)
    state, items = capture_options_items(
        monkeypatch, remote_mode=True, model_id=model_id, use_mlx_whisper=use_mlx_whisper,
    )
    labels = [item.label(state) if callable(item.label) else item.label for item in items]
    position = 4 if model_id != "none" else 3

    assert labels[position] == "Unload audio.cpp models"
    assert labels[position - 1].startswith("About current TTS model" if model_id != "none" else "Refresh server info")
    assert isinstance(items[position + 1], MenuSubheader)
    assert items[position + 1].label == "Speech-to-text model"
    assert "Unload local models" in labels
    called = []
    monkeypatch.setattr(OptionsMenu, "unload_audio_cpp_models", lambda: called.append(True))
    items[position].handler(state, items[position])
    assert called == [True]


@pytest.mark.parametrize(("remote_mode", "backend", "models"), [
    (False, TtsBackendKind.AUDIO_CPP, ({"loaded": True},)),
    (True, TtsBackendKind.SGL_OMNI, ({"loaded": True},)),
    (True, None, ({"loaded": True},)),
    (True, TtsBackendKind.AUDIO_CPP, ()),
    (True, TtsBackendKind.AUDIO_CPP, ({"loaded": False},)),
    (True, TtsBackendKind.AUDIO_CPP, ({},)),
    (True, TtsBackendKind.AUDIO_CPP, ({"loaded": None},)),
    (True, TtsBackendKind.AUDIO_CPP, ({"loaded": 1},)),
    (True, TtsBackendKind.AUDIO_CPP, ({"loaded": "true"},)),
])
def test_audio_cpp_unload_hidden_unless_boolean_loaded_in_audio_cpp_mode(monkeypatch, remote_mode, backend, models):
    monkeypatch.setattr(RemoteTtsDiscovery, "get_snapshot", lambda: RemoteTtsSnapshot(
        backend_kind=backend, models=models,
    ))
    state, items = capture_options_items(monkeypatch, remote_mode=remote_mode, model_id="none")
    labels = [item.label(state) if callable(item.label) else item.label for item in items]
    assert "Unload audio.cpp models" not in labels


@pytest.mark.parametrize("refresh_fails", [False, True])
def test_audio_cpp_unload_success_refreshes_inventory_and_reports_success(monkeypatch, refresh_fails):
    events = []
    snapshots = [RemoteTtsSnapshot(
        backend_kind=TtsBackendKind.AUDIO_CPP, models=({"id": "server-model", "loaded": True},),
    )]
    monkeypatch.setattr(RemoteTtsDiscovery, "get_snapshot", lambda: snapshots[0])
    monkeypatch.setattr(RemoteTtsDiscovery, "get_base_url", lambda: "http://server.test")
    monkeypatch.setattr(options_menu, "print_feedback", lambda message, **kw: events.append((message, kw)))
    monkeypatch.setattr(options_menu.ask, "ask_error", lambda message: pytest.fail(message))
    monkeypatch.setattr(options_menu.AudioCppUtil, "unload_all_models", lambda url: events.append(("unload", url)))

    def refresh(*, force):
        events.append(("refresh", force))
        snapshots[0] = (RemoteTtsSnapshot(issue=RemoteTtsIssue("unavailable", "Connection failed"))
                        if refresh_fails else RemoteTtsSnapshot(
                            backend_kind=TtsBackendKind.AUDIO_CPP,
                            models=({"id": "server-model", "loaded": False},),
                        ))
        return snapshots[0]

    state, items = capture_options_items(monkeypatch, remote_mode=True, model_id="none")
    monkeypatch.setattr(RemoteTtsDiscovery, "refresh", refresh)
    unload_item = next(item for item in items if item.label == "Unload audio.cpp models")
    unload_item.handler(state, unload_item)

    assert events == [
        ("Unloading...", {"skip_pause": True}),
        ("unload", "http://server.test"),
        ("refresh", True),
        ("Successfully unloaded models", {}),
    ]
    _, updated_items = capture_options_items(monkeypatch, remote_mode=True, model_id="none")
    assert not any(item.label == "Unload audio.cpp models" for item in updated_items)


def test_audio_cpp_unload_failure_shows_error_without_success_or_refresh(monkeypatch):
    events = []
    monkeypatch.setattr(RemoteTtsDiscovery, "get_base_url", lambda: "http://server.test")
    monkeypatch.setattr(RemoteTtsDiscovery, "refresh", lambda **kw: pytest.fail("Failed unload must not refresh"))
    monkeypatch.setattr(options_menu.AudioCppUtil, "unload_all_models", lambda url: "Teardown failed")
    monkeypatch.setattr(options_menu, "print_feedback", lambda message, **kw: events.append((message, kw)))
    monkeypatch.setattr(options_menu.ask, "ask_error", lambda message: events.append(("error", message)))

    OptionsMenu.unload_audio_cpp_models()

    assert events == [("Unloading...", {"skip_pause": True}), ("error", "Teardown failed")]


def test_import_limit_silence_label_reflects_setting():
    prefs = Prefs()
    state = cast(State, SimpleNamespace(prefs=prefs))
    assert strip_ansi_codes(OptionsMenu.make_import_limit_silence_label(state)) == "Voice sample silence gaps (optional)"
    prefs.import_limit_silence_enabled = True
    prefs.import_limit_silence_duration = 0.25
    assert strip_ansi_codes(OptionsMenu.make_import_limit_silence_label(state)) == "Voice sample silence gaps (currently: 0.25s)"


def test_import_limit_silence_menu_toggles_and_asks_duration(monkeypatch):
    # The first item cycles Disabled/Enabled; the Max duration item only exists
    # while enabled and edits the duration through the stock number prompt
    prefs = Prefs()
    state = cast(State, SimpleNamespace(prefs=prefs))
    menus = []
    asked = []
    monkeypatch.setattr(MenuUtil, "menu", lambda **kw: menus.append(kw))
    monkeypatch.setattr(Prefs, "save", lambda self: "")
    monkeypatch.setattr(options_menu, "print_feedback", lambda *_, **__: None)
    monkeypatch.setattr(options_menu.ask, "ask_number_and_save", lambda *args, **_: asked.append(args))

    OptionsMenu.import_limit_silence_menu(state)
    make_items = menus[0]["items"]
    assert menus[0]["heading"] == "Voice sample - limit silence gaps"

    items = make_items(state)
    assert [strip_ansi_codes(get_string_from(state, item.label)) for item in items] == ["Disabled (default)"]

    items[0].handler(state, items[0])
    assert prefs.import_limit_silence_enabled is True
    items = make_items(state)
    labels = [strip_ansi_codes(get_string_from(state, item.label)) for item in items]
    assert labels == ["Enabled", "Max duration: 0.5s (default)"]

    items[1].handler(state, items[1])
    saveable, target, _prompt, min_value, max_value, default_value = asked[0][:6]
    assert (saveable, target) == (prefs, "import_limit_silence_duration")
    assert (min_value, max_value, default_value) == (0.0, 1.0, 0.5)

    items[0].handler(state, items[0])
    assert prefs.import_limit_silence_enabled is False
    assert len(make_items(state)) == 1


@pytest.mark.parametrize(("variant", "clear_error"), [
    (SttVariant.DISABLED, ""),
    (SttVariant.DISABLED, "Model worker is busy"),
    (SttVariant.LARGE_V3, ""),
])
def test_whisper_selection_unloads_only_stt_when_disabled(monkeypatch, variant, clear_error):
    # Disabling applies immediately to the worker; enabling remains lazy.
    calls = []
    prefs = SimpleNamespace(stt_variant=SttVariant.LARGE_V3, save=lambda: calls.append("save"))
    state = cast(State, SimpleNamespace(prefs=prefs))
    monkeypatch.setattr(MenuUtil, "options_menu", lambda **kw: kw["on_select"](variant))
    monkeypatch.setattr(
        options_menu.ModelWorker, "clear_models_if_running_blocking",
        lambda **kw: calls.append(("clear", kw)) or clear_error,
    )
    monkeypatch.setattr(options_menu.ask, "ask_error", lambda error: calls.append(("error", error)))
    monkeypatch.setattr(options_menu, "print_feedback", lambda *a, **kw: calls.append("feedback"))

    OptionsMenu.stt_model_menu(state)

    assert prefs.stt_variant is variant
    expected = ["save"]
    if variant is SttVariant.DISABLED:
        expected.append(("clear", {"stt_only": True}))
        if clear_error:
            expected.append(("error", clear_error))
    assert calls == expected + ["feedback"]


@pytest.mark.parametrize(("gpu_compute_types", "default_index"), [
    ({"float16", "int8_float16"}, 1),
    ({"float16"}, 2),
    (set(), 0),
])
def test_whisper_device_menu_orders_by_precision_and_marks_hardware_default(
        monkeypatch, gpu_compute_types, default_index):
    # CPU first, then CUDA by increasing precision; the "(default)" marker
    # follows the hardware-dependent default rather than a fixed config.
    from tts_audiobook_tool.system_support.gpu_caps_util import GpuCapsUtil

    monkeypatch.setattr(GpuCapsUtil, "has_ctranslate2_gpu_compute_type",
                        lambda compute_type: compute_type in gpu_compute_types)
    state = cast(State, SimpleNamespace(prefs=SimpleNamespace(stt_config=SttConfig.CPU_INT8FLOAT32)))
    captured = {}
    monkeypatch.setattr(MenuUtil, "menu", lambda **kw: captured.update(kw))

    OptionsMenu.whisper_device_menu(state)

    labels = [strip_ansi_codes(item.label) for item in captured["items"]]
    assert [label.split(" (")[0] for label in labels] == ["CPU, int8", "CUDA, int8", "CUDA, float16"]
    assert "(full precision)" in labels[2]
    assert [i for i, label in enumerate(labels) if "(default)" in label] == [default_index]
