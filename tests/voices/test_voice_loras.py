"""Per-voice LoRA storage, project helpers, and picker behavior."""
import json
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest

from tts_audiobook_tool.app_types import FileDialogType
from tts_audiobook_tool.app_types.model_target import ModelTarget, TargetKind
from tts_audiobook_tool.app_types.voice import LORA_STRENGTH_MAX, LORA_STRENGTH_MIN, Voice, VoiceLora
from tts_audiobook_tool.menus.model import model_menu_shared
from tts_audiobook_tool.menus.voice.voice_lora_items import VoiceLoraMenuSpec, ask_voice_lora_target
from tts_audiobook_tool.prefs import Prefs
from tts_audiobook_tool.project import Project
from tts_audiobook_tool.project_support.project_voice_util import ProjectVoiceUtil
from tts_audiobook_tool.state import State
from tts_audiobook_tool.textual.fspicker.picker_screen import default_location

BREEZE = "breeze_tts_2_local"
TARGET = ModelTarget.local("/runs/fw-leda/lora/checkpoint-step-000500")
HF = ModelTarget.hf("owner/repo")


def lora_picker_state(voice, prefs):
    project = Project(tts_model_type=BREEZE, voice_references=[voice])
    return cast(State, SimpleNamespace(project=project, prefs=prefs))


def test_lora_menu_item_uses_the_optional_convention_when_unset():
    # The submenu's LoRA item shows "LoRA (optional)" with no LoRA set, instead of the
    # "currently: none" value style; with one set it keeps the current-value label.
    from tts_audiobook_tool.menus.voice.voice_lora_items import make_voice_lora_items
    from tts_audiobook_tool.text_util import strip_ansi_codes
    from tts_audiobook_tool.util import COL_DIM

    spec = VoiceLoraMenuSpec(BREEZE, model_menu_shared.TargetPromptSpec("LoRA"), Mock())

    state = lora_picker_state(Voice(), Prefs())
    items = make_voice_lora_items(state, spec, 0)
    assert len(items) == 1  # Strength appears only with a LoRA
    assert items[0].label == f"LoRA {COL_DIM}(optional{COL_DIM})"

    state = lora_picker_state(Voice(loras={BREEZE: VoiceLora(TARGET)}), Prefs())
    items = make_voice_lora_items(state, spec, 0)
    assert len(items) == 2
    assert "currently" in strip_ansi_codes(items[0].label)


@pytest.mark.parametrize("current_kind, expected", [
    ("local", "current"), ("missing-parent", "remembered"), ("hf", "remembered"),
    ("unset", "remembered"), ("stale-history", "default"),
])
def test_lora_picker_initial_directory_and_cancel(monkeypatch, tmp_path, current_kind, expected):
    # The current local adapter's parent wins; otherwise use history, then the normal TUI default.
    current_dir = tmp_path / "current"
    current_dir.mkdir()
    remembered = tmp_path / "remembered"
    if current_kind != "stale-history":
        remembered.mkdir()
    current = {
        "local": ModelTarget.local(str(current_dir / "checkpoint")),
        "missing-parent": ModelTarget.local(str(tmp_path / "removed" / "checkpoint")),
        "hf": HF,
    }.get(current_kind)
    prefs = Prefs(file_dialog_type=FileDialogType.TUI, last_lora_dir=str(remembered))
    state = lora_picker_state(Voice(loras={BREEZE: VoiceLora(current)} if current else {}), prefs)
    start = {"current": current_dir, "remembered": remembered, "default": default_location()}[expected]

    def cancel(picker):
        assert picker._location == start
        return ""

    monkeypatch.setattr(model_menu_shared.ask, "ask_hotkey", lambda *_: "l")
    picker_run = Mock(side_effect=cancel)
    monkeypatch.setattr(model_menu_shared, "run_picker", picker_run)
    save = Mock()
    monkeypatch.setattr(prefs, "save", save)
    spec = VoiceLoraMenuSpec(BREEZE, model_menu_shared.TargetPromptSpec("LoRA"), Mock())

    ask_voice_lora_target(state, spec, 0)

    picker_run.assert_called_once()
    save.assert_not_called()
    assert prefs.last_lora_dir == str(remembered)


def test_lora_picker_remembers_rejected_selection_before_validation(monkeypatch, tmp_path, prefs_path):
    # A rejected adapter doesn't modify the voice, but its parent is persisted as app-wide history.
    selected = tmp_path / "adapters" / "checkpoint"
    selected.mkdir(parents=True)
    state = lora_picker_state(Voice(), Prefs(file_dialog_type=FileDialogType.TUI))
    check = Mock()
    spec = VoiceLoraMenuSpec(BREEZE, model_menu_shared.TargetPromptSpec("LoRA"), check)

    def reject(target, _markers):
        assert target.value == str(selected)
        assert json.loads(prefs_path.read_text(encoding="utf-8"))["last_lora_dir"] == str(selected.parent)
        return "", "Not an adapter"

    monkeypatch.setattr(model_menu_shared.ask, "ask_hotkey", lambda *_: "l")
    monkeypatch.setattr(model_menu_shared, "run_picker", lambda _: str(selected))
    monkeypatch.setattr(ModelTarget, "exist_test", reject)
    error = Mock()
    monkeypatch.setattr(model_menu_shared.ask, "ask_error", error)

    ask_voice_lora_target(state, spec, 0)

    assert Prefs.load().last_lora_dir == str(selected.parent)
    assert state.project.voice_references[0].loras == {}
    error.assert_called_once_with("Not an adapter")
    check.assert_not_called()


def test_empty_map_and_default_strength_are_not_written():
    assert "loras" not in Voice("a.flac").to_dict()
    data = Voice("a.flac", loras={BREEZE: VoiceLora(TARGET)}).to_dict()
    assert data["loras"] == {BREEZE: {"target": TARGET.value, "target_type": "local"}}


def test_loras_round_trip():
    voice = Voice("a.flac", loras={BREEZE: VoiceLora(TARGET, 0.75), "other": VoiceLora(HF)})
    loaded = Voice.from_dict(voice.to_dict())
    assert loaded == voice
    assert loaded is not None and not any(lora.target.inferred for lora in loaded.loras.values())
    assert voice.lora_for(BREEZE) == VoiceLora(TARGET, 0.75)
    assert voice.lora_for("missing") is None


def test_untyped_entries_get_an_inferred_kind():
    # Entries saved before target_type existed (or with an unknown one) are typed by
    # the legacy rule and marked inferred, so the loader can announce the assignment
    voice = Voice.from_dict({"file_name": "a.flac", "loras": {
        "legacy_hf": {"target": "owner/repo/sub"},
        "legacy_local": {"target": "/runs/x/lora"},
        "unknown_kind": {"target": "owner/repo", "target_type": "s3"},
        "typed": {"target": "owner/repo", "target_type": "local"},
    }})
    assert voice is not None
    kinds = {model_id: (lora.target.kind, lora.target.inferred) for model_id, lora in voice.loras.items()}
    assert kinds == {
        "legacy_hf": (TargetKind.HF, True),
        "legacy_local": (TargetKind.LOCAL, True),
        "unknown_kind": (TargetKind.HF, True),
        "typed": (TargetKind.LOCAL, False),
    }


@pytest.mark.parametrize("stored", [None, 3, ["x"], "owner/repo"])
def test_malformed_map_loads_empty(stored):
    voice = Voice.from_dict({"file_name": "a.flac", "loras": stored})
    assert voice is not None and voice.loras == {}


def test_bad_entries_are_dropped_and_strength_is_defaulted_or_clamped():
    # A bad entry loses only itself; a bad strength keeps the LoRA at the default strength
    voice = Voice.from_dict({"file_name": "a.flac", "loras": {
        "no_target": {"strength": 0.5},
        "empty_target": {"target": "  "},
        "not_object": "owner/repo",
        "bad_strength": {"target": "a/a", "target_type": "hf", "strength": "high"},
        "bool_strength": {"target": "b/b", "target_type": "hf", "strength": True},
        "too_low": {"target": "c/c", "target_type": "hf", "strength": 0.0},
        "too_high": {"target": "d/d", "target_type": "hf", "strength": 9},
    }})
    assert voice is not None
    assert voice.loras == {
        "bad_strength": VoiceLora(ModelTarget.hf("a/a")), "bool_strength": VoiceLora(ModelTarget.hf("b/b")),
        "too_low": VoiceLora(ModelTarget.hf("c/c"), LORA_STRENGTH_MIN),
        "too_high": VoiceLora(ModelTarget.hf("d/d"), LORA_STRENGTH_MAX),
    }


@pytest.mark.parametrize("kwargs", [
    {"target": "owner/repo"},  # a bare string is not a target
    {"target": HF, "strength": 5.0},
    {"target": HF, "strength": True},
])
def test_voice_lora_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        VoiceLora(**kwargs)


def test_voice_does_not_alias_caller_dict_and_stays_hashable():
    source = {BREEZE: VoiceLora(TARGET)}
    voice = Voice("a.flac", loras=source)
    source.clear()
    assert voice.lora_for(BREEZE) is not None
    hash(voice)


def test_set_voice_lora_changes_only_that_model_and_reverts_on_failed_save(monkeypatch, tmp_path):
    # Exercise real storage in a disposable project, including rollback after a failed save.
    project = Project(dir_path=str(tmp_path), tts_model_type=BREEZE,
                      voice_references=[Voice("a.flac", loras={"other": VoiceLora(HF)})])
    stored_path = tmp_path / "project.json"
    other_stored = {"target": "owner/repo", "target_type": "hf"}
    assert ProjectVoiceUtil.set_voice_lora_at_index_and_save(project, 0, BREEZE, VoiceLora(TARGET)) == ""
    assert project.voice_references[0].loras == {"other": VoiceLora(HF), BREEZE: VoiceLora(TARGET)}
    assert json.loads(stored_path.read_text())["voice_references"][0]["loras"] == {
        "other": other_stored, BREEZE: {"target": TARGET.value, "target_type": "local"},
    }
    assert ProjectVoiceUtil.set_voice_lora_at_index_and_save(project, 0, BREEZE, None) == ""
    assert project.voice_references[0].loras == {"other": VoiceLora(HF)}
    assert json.loads(stored_path.read_text())["voice_references"][0]["loras"] == {"other": other_stored}
    saved_bytes = stored_path.read_bytes()

    monkeypatch.setattr(Project, "save", lambda self: "disk full")
    assert ProjectVoiceUtil.set_voice_lora_at_index_and_save(project, 0, BREEZE, VoiceLora(TARGET)) == "disk full"
    assert project.voice_references[0].loras == {"other": VoiceLora(HF)}
    assert stored_path.read_bytes() == saved_bytes


def test_lora_is_active_only_for_a_model_that_takes_per_voice_loras():
    # Mira stores the entry (it's keyed by model id) but doesn't use it
    voice = Voice(loras={BREEZE: VoiceLora(TARGET), "mira_local": VoiceLora(TARGET)})
    breeze = Project(tts_model_type=BREEZE, voice_references=[voice])
    mira = Project(tts_model_type="mira_local", voice_references=[voice])
    assert ProjectVoiceUtil.active_voice_lora(breeze, voice) == VoiceLora(TARGET)
    assert ProjectVoiceUtil.active_voice_lora(mira, voice) is None


def test_a_voice_with_only_a_lora_has_a_value():
    # A sample-less, instruction-less voice is "builtin" unless its LoRA fixes the speaker
    project = Project(tts_model_type=BREEZE, voice_references=[Voice(loras={BREEZE: VoiceLora(TARGET)}), Voice()])
    with_lora, without = (ProjectVoiceUtil.resolve_voice_source(project, v) for v in project.voice_references)
    from tts_audiobook_tool.util import ellipsize_path_for_menu
    assert with_lora.kind == "lora" and with_lora.has_value
    from tts_audiobook_tool.text_util import strip_ansi_codes
    assert strip_ansi_codes(with_lora.label) == f"LoRA {ellipsize_path_for_menu(TARGET.value)}"
    assert without.kind == "builtin"
    # A sample still takes precedence as the voice's source
    sampled = Voice("a.flac", "Hi.", loras={BREEZE: VoiceLora(TARGET)})
    assert ProjectVoiceUtil.resolve_voice_source(project, sampled).kind == "sample"


def test_a_lora_outranks_the_voices_instructions():
    # Source precedence is preset > sample > LoRA > instructions: with a LoRA and
    # instructions (Breeze takes both), the LoRA is the voice's source; the
    # instructions only become it when no LoRA is set.
    project = Project(tts_model_type=BREEZE, voice_references=[
        Voice("a.flac", "Hi.", instructions={BREEZE: "Calm."}, loras={BREEZE: VoiceLora(TARGET)}),
        Voice(instructions={BREEZE: "Calm."}, loras={BREEZE: VoiceLora(TARGET)}),
        Voice(instructions={BREEZE: "Calm."}),
    ])
    kinds = [ProjectVoiceUtil.resolve_voice_source(project, voice).kind for voice in project.voice_references]
    assert kinds == ["sample", "lora", "instructions"]


@pytest.mark.parametrize("target", [
    ModelTarget.local("/runs/alice/checkpoint-3000/lora"),
    ModelTarget.local("/mnt/x/w/_loras/brina palencia - spice and wolf/vol 14/lora/checkpoint-1000"),
    ModelTarget.hf("owner/alice"),
    ModelTarget.hf("owner/long-repository-name/voices/alice/checkpoint-1000/lora"),
])
def test_lora_list_labels_use_menu_paths_but_filename_tags_stay_unchanged(monkeypatch, target):
    # Both list branches use the same path ellipsizing as the picker, for local and HF targets.
    from tts_audiobook_tool.menus.voice.voice_menu_shared import VoiceMenuShared
    from tts_audiobook_tool.text_util import strip_ansi_codes
    from tts_audiobook_tool.tts import Tts
    from tts_audiobook_tool.util import ellipsize_path_for_menu

    model_id = "vibevoice_local"
    lora = VoiceLora(target)
    project = Project(tts_model_type=model_id, voice_references=[
        Voice(loras={model_id: lora}),
        Voice("sample.wav", loras={model_id: lora}),
    ])
    monkeypatch.setattr(VoiceMenuShared, "get_voice_sample_duration", lambda *_: 13.3)
    raw_labels = [VoiceMenuShared.make_voice_sample_item_label(
        project, project.get_tts_model_type(), index)[0] for index in range(2)]
    labels = [strip_ansi_codes(label) for label in raw_labels]
    path_label = ellipsize_path_for_menu(target.value)
    # Only the path text is linked, and the destination retains the full untruncated value.
    from tts_audiobook_tool.text_util import make_terminal_hyperlink
    for label in raw_labels:
        if target.is_local:
            assert f"LoRA {make_terminal_hyperlink(target.value, path_label, is_file=True)}" in label
        else:
            assert "\u001b]8;;" not in label
    assert labels == [f"Voice 1: LoRA {path_label}",
                      f"Voice 2: sample (13.3s); LoRA {path_label}"]
    for index in range(2):
        assert Tts.get_voice_tag_for_selection_index(project, index) == ProjectVoiceUtil.make_voice_tag(
            target.display_name())
