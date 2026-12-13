"""Consumers of the authoritative project-wide voice list (not migration internals)."""
from __future__ import annotations

from copy import deepcopy
from importlib import import_module
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from tts_audiobook_tool.app_types import Sound, SttVariant
from tts_audiobook_tool.app_types.voice import Voice
from tts_audiobook_tool.constants import APP_SAMPLE_RATE
from tts_audiobook_tool.menus.menu_util import get_string_from
from tts_audiobook_tool.menus.model.model_menu_shared import ModelMenuShared
from tts_audiobook_tool.tts_models.local_definition import get_local_definition
from tts_audiobook_tool.model_worker_protocol import TtsInspected
from tts_audiobook_tool.text_util import strip_ansi_codes
from tts_audiobook_tool.menus.voice import voice_menu_shared, voice_pocket_menu
from tts_audiobook_tool.menus.voice.voice_menu_shared import VoiceMenuShared
from tts_audiobook_tool.project import Project
from tts_audiobook_tool.project_support.project_transfer_util import ProjectTransferUtil
from tts_audiobook_tool.project_support.project_voice_util import ProjectVoiceUtil
from tts_audiobook_tool.project_support.voice_reference_migration import VoiceReferenceMigrationRequired
from tts_audiobook_tool.sound.sound_file_util import SoundFileUtil
from tts_audiobook_tool.state import State
from tts_audiobook_tool.tts import Tts
from tts_audiobook_tool.tts_models.pocket_base_model import PocketBaseModel
from tts_audiobook_tool.tts_models.tts_model_type import TtsModelType


@pytest.fixture(autouse=True)
def no_disk_save(monkeypatch):
    monkeypatch.setattr(Project, "save", lambda self: "")


def references():
    return [
        {"file_name": "a.flac", "transcript": "First reference."},
        {"file_name": "b.flac", "transcript": "Second reference."},
        {"file_name": "c.flac", "transcript": "Third reference."},
    ]


def as_voices(refs):
    return [Voice(**ref) for ref in refs]


def model(model_id="mira_local"):
    return TtsModelType.require_by_id(model_id)


def sound():
    return Sound(np.full(100, 0.1, dtype=np.float32), APP_SAMPLE_RATE)


def long_sound(seconds):
    return Sound(np.full(int(APP_SAMPLE_RATE * seconds), 0.1, dtype=np.float32), APP_SAMPLE_RATE)


@pytest.mark.parametrize("model_id", ["mira_local", "dots_local", "indextts2_local", "pocket_local", "qwen3tts_sglomni"])
def test_models_read_identical_pairs_even_without_transcript_capability(model_id):
    project = Project(voice_references=references())
    assert ProjectVoiceUtil.voice_reference_pairs(project, model(model_id)) == [
        (ref["file_name"], ref["transcript"]) for ref in references()
    ]
    assert ProjectVoiceUtil.current_voice_reference_pair(project, model(model_id), 4) == (
        "b.flac", "Second reference."
    )
    detached = ProjectVoiceUtil.get_voice_values(project, model(model_id))
    detached.clear()
    assert project.voice_references == as_voices(references())


def test_append_non_transcript_model_stores_text_and_disambiguates_shared_sample(tmp_path, monkeypatch):
    project = Project(dir_path=str(tmp_path), voice_references=references())
    monkeypatch.setattr(SoundFileUtil, "save_flac", lambda *_: "")
    assert not ProjectVoiceUtil.set_voice_and_save(project, sound(), "a", "New text.", model(), append=True)
    assert project.voice_references == as_voices(references() + [{"file_name": "a_2.flac", "transcript": "New text."}])
    assert ProjectVoiceUtil.get_voice_transcript_values(project, model("dots_local"))[-1] == "New text."


def test_replacement_from_another_model_uses_same_list(tmp_path, monkeypatch):
    project = Project(dir_path=str(tmp_path), voice_references=references())
    monkeypatch.setattr(SoundFileUtil, "save_flac", lambda *_: "")
    assert not ProjectVoiceUtil.set_voice_and_save(project, sound(), "a", "Replacement", model())
    assert project.voice_references == as_voices([{"file_name": "a.flac", "transcript": "Replacement"}])
    assert ProjectVoiceUtil.get_voice_values(project, model("dots_local")) == ["a.flac"]


@pytest.mark.parametrize("index", [0, 1, 2])
def test_remove_atomically_preserves_remaining_pairs(index):
    project = Project(voice_references=references())
    assert ProjectVoiceUtil.remove_voice_at_index_and_save(project, model(), index) == references()[index]["file_name"]
    expected = references()
    expected.pop(index)
    assert project.voice_references == as_voices(expected)


@pytest.mark.parametrize("index", [-1, 3])
def test_bad_remove_index_does_not_modify_list(index):
    project = Project(voice_references=references())
    with pytest.raises(IndexError):
        ProjectVoiceUtil.remove_voice_at_index_and_save(project, model(), index)
    assert project.voice_references == as_voices(references())


def test_edit_transcript_is_capability_independent_and_pair_preserving():
    project = Project(voice_references=references())
    assert not ProjectVoiceUtil.set_voice_transcript_at_index_and_save(project, 1, "Updated text")
    expected = references()
    expected[1]["transcript"] = "Updated text"
    assert project.voice_references == as_voices(expected)


def test_secondary_set_and_clear_never_touch_shared_list(tmp_path, monkeypatch):
    project = Project(dir_path=str(tmp_path), voice_references=references())
    monkeypatch.setattr(SoundFileUtil, "save_flac", lambda *_: "")
    assert not ProjectVoiceUtil.set_voice_and_save(
        project, sound(), "a", "Ignored secondary text", model("indextts2_local"), is_secondary=True
    )
    assert project.get_model_setting("indextts2_local", "emo_voice") == "a_2.flac"
    assert project.voice_references == as_voices(references())
    ProjectVoiceUtil.clear_voice_and_save(project, model("indextts2_local"), is_secondary=True)
    assert project.get_model_setting("indextts2_local", "emo_voice") == ""
    assert project.voice_references == as_voices(references())



def test_transfer_collects_shared_once_plus_secondary_files(monkeypatch):
    project = Project(voice_references=references() + [references()[0]])
    project.set_model_setting("indextts2_local", "emo_voice", "emo.flac")
    monkeypatch.setattr(ProjectVoiceUtil, "get_voice_values", lambda *_: pytest.fail("must collect shared list directly"))
    _, names = ProjectTransferUtil.collect_supporting_project_file_names(project)
    assert names == ["a.flac", "b.flac", "c.flac", "emo.flac"]


def test_pocket_voice_preset_takes_precedence_for_its_voice_only(monkeypatch):
    project = Project(tts_model_type="pocket_local", voice_references=references())
    state = cast(State, SimpleNamespace(project=project))
    captured = {}
    monkeypatch.setattr(voice_menu_shared.MenuUtil, "options_menu", lambda **kwargs: captured.update(kwargs))
    choices = voice_pocket_menu.get_predefined_voice_choices
    VoiceMenuShared.ask_voice_preset(state, model("pocket_local"), 0, choices)
    assert captured["values"] == PocketBaseModel.PREDEFINED_VOICES and captured["current_value"] is None
    captured["on_select"]("alba")
    # The sample is kept alongside the preset
    assert [v.file_name for v in project.voice_references] == ["a.flac", "b.flac", "c.flac"]
    assert project.voice_references[0].presets == {"pocket_local": "alba"}
    VoiceMenuShared.ask_voice_preset(state, model("pocket_local"), 0, choices)
    assert captured["current_value"] == "alba"
    assert PocketBaseModel.get_primary_voice_value(project) == "alba"
    assert ProjectVoiceUtil.resolve_voice_source(project, project.voice_references[0]).label == "alba"
    assert Tts.get_voice_tag_for_selection_index(project, 0) == "alba"
    assert Tts.get_voice_tag_for_selection_index(project, 2) == "c"

    validated = []

    class StubPocket(PocketBaseModel):
        def kill(self):
            pass

        def generate_using_project(self, *args, **kwargs):
            raise AssertionError("not generating in readiness test")

        def get_voice_clone_access_error_for_path(self, path):
            validated.append(path)
            return ""

    PocketBaseModel.gated_error_message_cache.clear()
    instance = StubPocket()
    # The first voice that actually clones is checked for gated access
    assert PocketBaseModel.get_gated_error_message(project, instance) == ""
    assert len(validated) == 1 and validated[0].endswith("b.flac")

    assert ProjectVoiceUtil.set_voice_preset_at_index_and_save(project, 0, "pocket_local", "") == ""
    assert project.voice_references == as_voices(references())
    assert PocketBaseModel.get_primary_voice_value(project) == "a.flac"
    assert Tts.get_voice_tag_for_selection_index(project, 0) == "a"


def test_pocket_preset_needs_no_clone_access_check():
    project = Project(tts_model_type="pocket_local", voice_references=[
        Voice("a.flac", presets={"pocket_local": "alba"}), Voice(presets={"pocket_local": "jean"}),
    ])
    assert PocketBaseModel.get_first_cloned_voice_file_name(project) == ""
    assert PocketBaseModel.get_gated_error_message(project, cast(PocketBaseModel, object())) == ""


def test_preset_is_ignored_by_models_without_presets():
    project = Project(tts_model_type="mira_local",
                      voice_references=[Voice("a.flac", presets={"pocket_local": "alba"})])
    assert ProjectVoiceUtil.active_voice_preset(project, project.voice_references[0]) == ""
    assert Tts.get_voice_tag_for_selection_index(project, 0) != "alba"


def test_clearing_voice_sample_keeps_its_preset():
    project = Project(tts_model_type="pocket_local",
                      voice_references=[Voice("a.flac", "t", presets={"pocket_local": "alba"})])
    assert ProjectVoiceUtil.clear_voice_sample_at_index_and_save(project, 0) == ""
    assert project.voice_references == [Voice(presets={"pocket_local": "alba"})]


def test_transcript_menu_edits_selected_pair_for_model_without_requirement(monkeypatch):
    project = Project(tts_model_type="mira_local", voice_references=references())
    state = cast(State, SimpleNamespace(project=project))
    inputs = []
    def ask_input(**kwargs):
        inputs.append(kwargs)
        return "Edited Reference."
    monkeypatch.setattr(voice_menu_shared.ask, "ask_input", ask_input)
    monkeypatch.setattr(voice_menu_shared, "print_feedback", lambda *_, **__: None)
    # The sample is chosen in the menu, so the index is passed in (no number prompt).
    VoiceMenuShared.edit_voice_sample_transcript(state, 1)
    assert len(inputs) == 1
    expected = references()
    expected[1]["transcript"] = "Edited Reference."
    assert project.voice_references == as_voices(expected)
    # The transcript prompt prefilled with the current transcript.
    assert inputs[-1]["prefill"] == "Second reference."


@pytest.mark.parametrize("secondary", [False, True])
def test_import_nonrequiring_model_retains_sidecar_but_secondary_ignores_it(tmp_path, monkeypatch, capsys, secondary):
    path = tmp_path / "clip.wav"
    path.write_bytes(b"sound")
    path.with_suffix(".txt").write_text("Sidecar text", encoding="utf-8")
    project = Project(dir_path=str(tmp_path))
    prefs = SimpleNamespace(last_voice_dir="", save=lambda: None, stt_variant=SttVariant.DISABLED, import_max_silence_gap=None)
    state = cast(State, SimpleNamespace(project=project, prefs=prefs))
    monkeypatch.setattr(VoiceMenuShared, "ask_voice_file", lambda *_: str(path))
    monkeypatch.setattr(SoundFileUtil, "load", lambda *_: long_sound(2.5))
    monkeypatch.setattr(SoundFileUtil, "save_flac", lambda *_: "")
    monkeypatch.setattr(voice_menu_shared.SoundPipeline, "apply_voice_clone_post_processing", lambda value, **_: value)
    # Missing speakers must not prevent importing either kind of reference.
    monkeypatch.setattr(voice_menu_shared.PlaySoundUtil, "play_sound_async", lambda *_: ("", "No audio output"))
    monkeypatch.setattr(voice_menu_shared.hints, "show_hint_if_necessary", lambda *_, **__: None)
    monkeypatch.setattr(voice_menu_shared.hints, "show_hints_if_necessary", lambda *_, **__: None)
    monkeypatch.setattr(voice_menu_shared.ask, "ask_enter_to_continue", lambda *_: None)
    monkeypatch.setattr(voice_menu_shared.Transcriber, "transcribe_to_words", lambda *_: pytest.fail("unexpected STT"))
    monkeypatch.setattr(voice_menu_shared, "print_feedback", lambda *_, **__: None)
    VoiceMenuShared.ask_and_set_voice_file(state, model("indextts2_local" if secondary else "mira_local"), is_secondary=secondary)
    assert project.voice_references == as_voices([{"file_name": ""}] if secondary else [{"file_name": "clip.flac", "transcript": "Sidecar text"}])
    assert "Playing selected sound" not in capsys.readouterr().out


def test_transcript_sidecar_prefers_stem_txt_and_skips_blank(tmp_path):
    # "clip.txt" wins over "clip.wav.txt", but a blank one falls through to
    # the appended-extension file instead of hiding it.
    path = tmp_path / "clip.wav"
    stem_txt = path.with_suffix(".txt")
    appended_txt = tmp_path / "clip.wav.txt"
    appended_txt.write_text("Appended text", encoding="utf-8")
    assert VoiceMenuShared.load_transcript_sidecar(str(path)) == (appended_txt, "Appended text")
    stem_txt.write_text("  \n", encoding="utf-8")
    assert VoiceMenuShared.load_transcript_sidecar(str(path)) == (appended_txt, "Appended text")
    stem_txt.write_text("Stem text\n", encoding="utf-8")
    assert VoiceMenuShared.load_transcript_sidecar(str(path)) == (stem_txt, "Stem text")
    appended_txt.unlink()
    stem_txt.write_text("", encoding="utf-8")
    assert VoiceMenuShared.load_transcript_sidecar(str(path)) is None


def _setup_short_import(tmp_path, monkeypatch, raw_seconds, trimmed_seconds):
    path = tmp_path / "clip.wav"
    path.write_bytes(b"sound")
    project = Project(dir_path=str(tmp_path))
    prefs = SimpleNamespace(last_voice_dir="", save=lambda: None, stt_variant=SttVariant.DISABLED, import_max_silence_gap=None)
    state = cast(State, SimpleNamespace(project=project, prefs=prefs))
    errors: list[str] = []
    monkeypatch.setattr(VoiceMenuShared, "ask_voice_file", lambda *_: str(path))
    monkeypatch.setattr(SoundFileUtil, "load", lambda *_: long_sound(raw_seconds))
    monkeypatch.setattr(voice_menu_shared.SoundPipeline, "apply_voice_clone_post_processing", lambda value, **_: long_sound(trimmed_seconds))
    monkeypatch.setattr(voice_menu_shared.ask, "ask_error", errors.append)
    monkeypatch.setattr(voice_menu_shared.PlaySoundUtil, "play_sound_async", lambda *_: pytest.fail("unexpected playback"))
    monkeypatch.setattr(voice_menu_shared.hints, "show_hint_if_necessary", lambda *_, **__: None)
    monkeypatch.setattr(voice_menu_shared.hints, "show_hints_if_necessary", lambda *_, **__: None)
    monkeypatch.setattr(voice_menu_shared.ask, "ask_enter_to_continue", lambda *_: None)
    monkeypatch.setattr(voice_menu_shared.Transcriber, "transcribe_to_words", lambda *_: pytest.fail("unexpected STT"))
    return state, project, errors


def test_import_rejects_raw_sound_under_two_seconds(tmp_path, monkeypatch):
    state, project, errors = _setup_short_import(tmp_path, monkeypatch, 1.0, 1.0)
    VoiceMenuShared.ask_and_set_voice_file(state, model())
    assert errors == ["Sound file must be at least 2 seconds"]
    assert project.voice_references == [Voice()]


def test_import_rejects_sound_under_two_seconds_after_trim(tmp_path, monkeypatch):
    state, project, errors = _setup_short_import(tmp_path, monkeypatch, 3.0, 1.0)
    VoiceMenuShared.ask_and_set_voice_file(state, model())
    assert errors == ["Sound file post silence trim must be at least 2 seconds"]
    assert project.voice_references == [Voice()]


def test_abr_validation_migrates_single_source_without_mutating_snapshot():
    snapshot = {"version": 3, "mira_voice_file_name": ["a.flac"], "mira_voice_transcript": ["Legacy text"]}
    original = deepcopy(snapshot)
    result = ProjectTransferUtil.validate_abr_snapshot(snapshot)
    assert result.voice_references == as_voices([{"file_name": "a.flac", "transcript": "Legacy text"}])
    assert snapshot == original


def test_abr_validation_requires_explicit_choice_and_can_prompt(monkeypatch):
    snapshot = {"version": 3, "mira_voice_file_name": ["a.flac"], "dots_voice_file_name": ["b.flac"]}
    original = deepcopy(snapshot)
    with pytest.raises(VoiceReferenceMigrationRequired):
        ProjectTransferUtil.validate_abr_snapshot(snapshot)
    import tts_audiobook_tool.project_support.voice_reference_migration as migration
    monkeypatch.setattr(migration, "choose_voice_reference_source", lambda sources, dir_name=None: next(s for s in sources if s.references[0].file_name == "b.flac"))
    result = ProjectTransferUtil.validate_abr_snapshot(snapshot, prompt_on_migration=True)
    assert result.voice_references == as_voices([{"file_name": "b.flac", "transcript": ""}])
    assert snapshot == original


@pytest.mark.parametrize("stale_refs", ["not an array", [{"file_name": 123, "transcript": False}]])
def test_abr_authoritative_empty_list_ignores_malformed_scoped_clones(stale_refs):
    snapshot = {
        "version": 3,
        "voice_references": [],
        "model_settings": {"models": {"mira_local": {"voice_references": stale_refs}}},
    }
    original = deepcopy(snapshot)
    result = ProjectTransferUtil.validate_abr_snapshot(snapshot)
    assert result.voice_references == [Voice()]
    assert all("voice_references" not in obj for obj in result.model_settings.models.values())
    assert snapshot == original


def test_abr_preparation_does_not_hide_malformed_nonvoice_settings():
    snapshot = {
        "voice_references": [],
        "model_settings": {"models": {"indextts2_local": {"files": "not an object"}}},
    }
    with pytest.raises(ValueError, match="files must be an object"):
        ProjectTransferUtil.validate_abr_snapshot(snapshot)


def test_abr_nonvoice_parameter_pruning_still_follows_normal_validation():
    snapshot = {
        "voice_references": [],
        "model_settings": {"models": {"mira_local": {"parameters": "not an object"}}},
    }
    result = ProjectTransferUtil.validate_abr_snapshot(snapshot)
    assert result.get_model_setting("mira_local", "temperature") == Project().get_model_setting("mira_local", "temperature")


@pytest.mark.parametrize("snapshot", [{"unrelated": 1}, {"model_settings": {"unrelated": 1}}, {"version": True, "voice_references": []}, {"version": "3", "voice_references": []}])
def test_abr_preparation_does_not_hide_invalid_original_snapshot(snapshot):
    with pytest.raises(ValueError):
        ProjectTransferUtil.validate_abr_snapshot(snapshot)


STATIC_MENUS = [
    ("chatterbox", "Chatterbox", "chatterbox_local"),
    ("dots", "Dots", "dots_local"),
    ("fish_s1", "FishS1", "fish_s1_local"),
    ("fish_s2", "FishS2", "fish_s2_local"),
    ("glm", "Glm", "glm_local"),
    ("higgs_v2", "HiggsV2", "higgs_v2_local"),
    ("indextts2", "IndexTts2", "indextts2_local"),
    ("mira", "Mira", "mira_local"),
    ("moss", "Moss", "moss_local"),
    ("omnivoice", "OmniVoice", "omnivoice_local"),
    ("pocket", "Pocket", "pocket_local"),
    ("qwen3", "Qwen3", "qwen3tts_local"),
    ("vibevoice", "VibeVoice", "vibevoice_local"),
]


@pytest.mark.parametrize("module_name,class_name,model_id", STATIC_MENUS)
def test_static_menus_compose_voice_samples_and_model_seed(monkeypatch, module_name, class_name, model_id):
    project = Project(tts_model_type=model_id, voice_references=references())
    state = cast(State, SimpleNamespace(project=project))
    labels = []

    def capture_menu(current, make_items):
        # Keep the wrapper's own composition (selection controls appended last)
        make_items = VoiceMenuShared.with_voice_selection_items(make_items)
        labels.extend(strip_ansi_codes(get_string_from(current, item.label)) for item in make_items(current))

    monkeypatch.setattr(VoiceMenuShared, "menu_wrapper", capture_menu)
    # Through the dispatcher: models without voice behavior of their own get
    # the shared default voice menu, the rest their `voice_*_menu.py` module.
    VoiceMenuShared.menu(state)

    expected = [
        voice_menu_shared.SUBHEADER_VOICE_LIST,
        f"{voice_menu_shared.LABEL_VOICE_SAMPLE_ITEM} 1: a",
        f"{voice_menu_shared.LABEL_VOICE_SAMPLE_ITEM} 2: b",
        f"{voice_menu_shared.LABEL_VOICE_SAMPLE_ITEM} 3: c",
        voice_menu_shared.LABEL_ADD_VOICE_SAMPLE,
        voice_menu_shared.LABEL_CLEAR_VOICES,
    ]
    # Model-specific items sit between the voice list and the selection controls;
    # IndexTts2 leads its emotion controls with an "Emotion" menu subheader
    expected.extend({
        "indextts2_local": ["Emotion", "Emotion voice sample", "Emotion vector",
                            "Emotion alpha (strength)"],
    }.get(model_id, []))
    expected.extend([
        voice_menu_shared.SUBHEADER_ASSIGN_VOICES,
        voice_menu_shared.LABEL_EDIT_VOICE_SELECTIONS,
        voice_menu_shared.LABEL_AUTO_ASSIGN_CHARACTER_VOICES,
    ])
    assert len(labels) == len(expected)
    assert all(label.startswith(prefix) for label, prefix in zip(labels, expected))

    # Each model menu has distinct parameter builders; retain their source
    # coverage with a positive wiring check, not a removed-sample refactor guard.
    labels.clear()

    def capture_model_menu(current, make_items):
        labels.extend(strip_ansi_codes(get_string_from(current, item.label)) for item in make_items(current))

    monkeypatch.setattr(ModelMenuShared, "menu_wrapper", capture_model_menu)
    local_definition = get_local_definition(model_id)
    if local_definition is not None and local_definition.has_menu:
        # Catalog-declared local menus have no per-model module.
        ModelMenuShared.menu(state)
    else:
        module = import_module(f"tts_audiobook_tool.menus.model.model_{module_name}_menu")
        menu = getattr(module, f"Model{class_name}Menu").menu
        if model_id == "qwen3tts_local":
            menu(state, TtsInspected(operation_id="test", tts_type_id=model_id, metadata={"model_type": "base"}))
        else:
            menu(state)
    assert any(label.startswith("Seed") for label in labels)


def test_pocket_voice_menu_retains_validation_callback(monkeypatch):
    state = cast(State, SimpleNamespace(project=Project(tts_model_type="pocket_local")))
    captured = {}
    validated = []

    def sample_items(current, model_type, **kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(VoiceMenuShared, "make_voice_sample_items", sample_items)
    monkeypatch.setattr(VoiceMenuShared, "menu_wrapper", lambda current, make_items: make_items(current))
    monkeypatch.setattr(voice_pocket_menu, "validate_voice_file", validated.append)
    voice_pocket_menu.VoicePocketMenu.menu(state)
    captured["on_set_callback"]()
    assert validated == [state]


def test_mira_voice_menu_retains_clear_unload_callback(monkeypatch):
    from tts_audiobook_tool.menus.voice import voice_mira_menu

    state = cast(State, SimpleNamespace(project=Project(tts_model_type="mira_local")))
    captured = {}
    clears = []

    def sample_items(current, model_type, **kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(VoiceMenuShared, "make_voice_sample_items", sample_items)
    monkeypatch.setattr(VoiceMenuShared, "menu_wrapper", lambda current, make_items: make_items(current))
    monkeypatch.setattr(voice_mira_menu.ModelWorker, "clear_models_if_running_blocking", lambda: clears.append(True))
    voice_mira_menu.VoiceMiraMenu.menu(state)
    captured["on_clear_callback"]()
    assert clears == [True]
