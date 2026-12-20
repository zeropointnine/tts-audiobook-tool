"""OmniVoice and VibeVoice delegate per-voice LoRA controls to the shared
`voice_lora_items` machinery. The two menus differ only in their `LORA_SPEC`
data, so the dispatch, wiring, and check-without-the-model scenarios run once
per model.
"""
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import cast

import pytest

from tts_audiobook_tool.app_types import FileDialogType
from tts_audiobook_tool.app_types.model_target import ModelTarget
from tts_audiobook_tool.app_types.voice import Voice, VoiceLora
from tts_audiobook_tool.menus.menu_util import get_string_from
from tts_audiobook_tool.menus.model.model_menu_shared import ModelMenuShared
from tts_audiobook_tool.menus.voice import voice_lora_items as lora_items
from tts_audiobook_tool.menus.voice import voice_menu_shared
from tts_audiobook_tool.menus.voice import voice_omnivoice_menu as omni_menu
from tts_audiobook_tool.menus.voice import voice_vibevoice_menu as vibe_menu
from tts_audiobook_tool.model_worker import ModelWorker
from tts_audiobook_tool.prefs import Prefs
from tts_audiobook_tool.project import Project
from tts_audiobook_tool.state import State
from tts_audiobook_tool.text_util import strip_ansi_codes
from tts_audiobook_tool.tts_models import omnivoice_lora_check, vibevoice_lora_check
from tts_audiobook_tool.tts_models.lora_files import LoraCheck


@dataclass(frozen=True)
class Case:
    model_id: str
    menu_class: type
    menu_module: ModuleType
    check_module: ModuleType
    existing_target: ModelTarget
    label_fragment: str
    markers: list[str]
    subject: str
    default_base: ModelTarget


CASES = [
    Case(
        "omnivoice_local", omni_menu.VoiceOmniVoiceMenu, omni_menu, omnivoice_lora_check,
        ModelTarget.hf("owner/second-speaker"), "second-speaker",
        ["adapter_config.json", "adapter_model.safetensors"], "OmniVoice LoRA",
        ModelTarget.hf("k2-fsa/OmniVoice"),
    ),
    Case(
        "vibevoice_local", vibe_menu.VoiceVibeVoiceMenu, vibe_menu, vibevoice_lora_check,
        ModelTarget.hf("vibevoice-community/klett"), "klett",
        ["adapter_config.json", "lora/adapter_config.json"], "VibeVoice LoRA",
        ModelTarget.hf("microsoft/VibeVoice-1.5b"),
    ),
]


def make_state(case: Case, dir_path: Path) -> State:
    # Isolate storage even if a menu handler unexpectedly saves. Both cases use
    # explicit GUI prefs so the dialog_type assertion applies to both.
    project = Project(dir_path=str(dir_path), tts_model_type=case.model_id, voice_references=[
        Voice("voice-1.flac", "First."),
        Voice(loras={case.model_id: VoiceLora(case.existing_target, 0.5)}),
    ])
    return cast(State, SimpleNamespace(project=project, prefs=Prefs(file_dialog_type=FileDialogType.GUI)))


def labels_of(state, items) -> list[str]:
    return [strip_ansi_codes(get_string_from(state, item.label)) for item in items]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.model_id)
def test_voices_menu_dispatches_to_the_model_menu(monkeypatch, tmp_path, case):
    shown = []
    monkeypatch.setattr(case.menu_class, "menu", staticmethod(shown.append))
    state = make_state(case, tmp_path)
    voice_menu_shared.VoiceMenuShared.menu(state)
    assert shown == [state]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.model_id)
def test_menu_wires_per_voice_lora_controls(monkeypatch, tmp_path, case):
    # The voice list has no global LoRA action. Voice 2's submenu uses its own
    # LoRA picker/strength controls, with the model's adapter markers.
    state = make_state(case, tmp_path)
    captured, opened, asked, validated = {}, {}, {}, []
    monkeypatch.setattr(case.menu_module.VoiceMenuShared, "menu_wrapper",
                        lambda state, items: captured.update(items=items))
    monkeypatch.setattr(voice_menu_shared.VoiceMenuShared, "voice_sample_submenu",
                        lambda s, tts_type, index, *_, **kwargs: opened.update(index=index, **kwargs))
    monkeypatch.setattr(ModelMenuShared, "ask_target", lambda **kwargs: asked.update(kwargs))
    monkeypatch.setattr(lora_items, "validate_and_set_voice_lora", lambda *args: validated.append(args))
    monkeypatch.setattr("tts_audiobook_tool.model_worker.ModelWorker.inspect_tts_blocking",
                        lambda *_, **__: pytest.fail("Opening voice controls must not load the model"))

    case.menu_class.menu(state)
    items = captured["items"](state)
    labels = labels_of(state, items)
    assert not any(label.startswith(("LoRA", "Select LoRA", "Clear LoRA")) for label in labels)
    voice_2 = next(item for item, label in zip(items, labels) if label.startswith("Voice 2"))
    voice_2.handler(state, voice_2)
    assert opened["index"] == 1
    extra = opened["voice_extra_items"](state, opened["index"])
    labels = labels_of(state, extra)
    assert len(extra) == 2
    assert labels[0].startswith("LoRA") and case.label_fragment in labels[0]
    assert labels[1].startswith("LoRA strength") and "0.50" in labels[1]
    assert "Clear LoRA" not in labels

    extra[0].handler(state, extra[0])
    assert asked["current_target"] == case.existing_target
    assert asked["dialog_type"] is FileDialogType.GUI
    assert asked["spec"].local_file_markers == case.markers
    assert case.subject in asked["spec"].subject
    asked["callback"](state.project, ModelTarget.hf("new-lora"))
    [(received_state, spec, index, target)] = validated
    assert received_state is state
    assert spec.model_id == case.model_id
    assert (index, target) == (1, ModelTarget.hf("new-lora"))
    assert not (tmp_path / "project.json").exists()
    monkeypatch.setattr(lora_items, "print_feedback", lambda *_, **__: None)
    asked["on_clear"]()
    assert state.project.voice_references[1].lora_for(case.model_id) is None


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.model_id)
def test_selecting_a_lora_is_checked_without_the_model(monkeypatch, tmp_path, case):
    # The new adapter is checked without loading (or reloading) the model,
    # against the project's base (the default here), and saved at the strength
    # the voice already had.
    state = make_state(case, tmp_path)
    checks = []
    monkeypatch.setattr(case.check_module, "check_adapter",
                        lambda target, base, strength: checks.append((target, base, strength)) or LoraCheck())
    monkeypatch.setattr(ModelWorker, "inspect_tts_blocking", lambda *_, **__: pytest.fail("model probed"))
    monkeypatch.setattr(ModelWorker, "clear_models_if_running_blocking",
                        lambda: pytest.fail("Changing a voice's LoRA must not reload the model"))
    monkeypatch.setattr(lora_items, "print_feedback", lambda *_, **__: None)
    lora_items.validate_and_set_voice_lora(state, case.menu_module.LORA_SPEC, 1,
                                           ModelTarget.hf("owner/new-speaker"))
    assert checks == [(ModelTarget.hf("owner/new-speaker"), case.default_base, 0.5)]
    assert state.project.voice_references[1].lora_for(case.model_id) == VoiceLora(
        ModelTarget.hf("owner/new-speaker"), 0.5)
