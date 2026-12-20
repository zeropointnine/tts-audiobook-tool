"""Local per-voice LoRA support for the PEFT-format models (OmniVoice and VibeVoice):
capabilities, tags and generation scheduling, with no model library.

The two base models share the `merged` LoRA mode and the project-level tag rule
(follow voice 1's LoRA, else the plain tag); only the model id, the load-parameter
names and the example adapter differ, so each test runs once per model.
"""
import pytest

from dataclasses import dataclass

from tts_audiobook_tool.app_types.phrase import Phrase, PhraseGroup, Reason
from tts_audiobook_tool.app_types.model_target import ModelTarget
from tts_audiobook_tool.app_types.voice import Voice, VoiceLora
from tts_audiobook_tool.project_support.project_voice_util import ProjectVoiceUtil
from tts_audiobook_tool.generate_util import get_voice_switch_keys
from tts_audiobook_tool.project import Project
from tts_audiobook_tool.tts import Tts
from tts_audiobook_tool.tts_models.omnivoice_base_model import OmniVoiceBaseModel
from tts_audiobook_tool.tts_models.vibevoice_base_model import VibeVoiceBaseModel
from tts_audiobook_tool.tts_models.voice_variation_warning import get_voice_variation_warnings


@dataclass(frozen=True)
class LoraModelVariant:
    model_id: str
    base_model: type
    target_setting: str  # load-parameter key holding the base checkpoint
    retired_lora_setting: str  # former model-wide LoRA load-parameter key
    adapter_target: str  # hf repo used as the example per-voice adapter
    tag_fragment: str  # substring the adapter's display name contributes to a voice tag


VARIANTS = [
    LoraModelVariant(
        "omnivoice_local", OmniVoiceBaseModel, "omnivoice_target", "omnivoice_lora_target",
        "wjcwqc/PaigeVoice/lora", "PaigeVoice"),
    LoraModelVariant(
        "vibevoice_local", VibeVoiceBaseModel, "vibevoice_target", "vibevoice_lora_path",
        "vibevoice-community/klett", "klett"),
]


@pytest.fixture(params=VARIANTS, ids=lambda variant: variant.model_id)
def variant(request):
    return request.param


def make_project(variant, *voices: Voice) -> Project:
    return Project(tts_model_type=variant.model_id, voice_references=list(voices))


def test_per_voice_loras_do_not_change_model_load_params(variant):
    # Only the base checkpoint is a load parameter; changing an adapter or its strength
    # must keep the loaded model and switch weights in place instead.
    project = make_project(variant, Voice())
    project.set_model_setting(variant.model_id, "target", "owner/custom-base")
    before = Tts.get_model_params_using_project(project)
    project.voice_references = [Voice(loras={variant.model_id: VoiceLora(ModelTarget.hf("owner/adapter"), 0.5)})]
    assert Tts.get_model_params_using_project(project) == before
    assert before[variant.target_setting] == ModelTarget.hf("owner/custom-base")
    assert variant.retired_lora_setting not in before
    assert variant.base_model.voice_lora_mode(project) == "merged"


def test_voice_tags_follow_each_voices_lora_over_its_sample(variant):
    project = make_project(
        variant,
        Voice("plain.flac"),
        Voice("other.flac", loras={variant.model_id: VoiceLora(ModelTarget.hf(variant.adapter_target))}),
    )
    sample_tag = Tts.get_voice_tag_for_selection_index(project, 0)
    lora_tag = Tts.get_voice_tag_for_selection_index(project, 1)
    assert lora_tag != sample_tag and variant.tag_fragment in lora_tag
    assert variant.base_model.get_voice_tag(project) == sample_tag
    project.voice_references.reverse()
    assert variant.base_model.get_voice_tag(project) == lora_tag


def test_only_lora_voices_have_a_fixed_speaker_and_switch_keys(variant):
    # Only the LoRA voice has a fixed speaker, so the variation note still covers the
    # voice without one, and voices are scheduled by their LoRA.
    project = make_project(
        variant, Voice(), Voice(loras={variant.model_id: VoiceLora(ModelTarget.hf("owner/adapter"), 0.5)}))
    project.phrase_groups = [
        PhraseGroup([Phrase("Hello.", Reason.SENTENCE)], voice_index=index)
        for index in (0, 1)
    ]
    notes = get_voice_variation_warnings(project, [0, 1])
    assert len(notes) == 1 and notes[0].endswith("(Voice 1)")
    assert get_voice_switch_keys(project, [0, 1]) == {0: None, 1: (ModelTarget.hf("owner/adapter"), 0.5)}


@pytest.mark.parametrize("model_id", ["omnivoice_local", "vibevoice_local"])
def test_a_stored_lora_without_strength_loads_at_full_strength(model_id):
    # Strength is written only when not 1, so a project entry without one means 1.0
    voice = Voice.from_dict({"file_name": "", "loras": {model_id: {"target": "owner/adapter"}}})
    assert voice is not None and voice.lora_for(model_id) == VoiceLora(ModelTarget.hf("owner/adapter"), 1.0)


@pytest.mark.parametrize("model_id", ["omnivoice_local", "breeze_tts_2_local", "vibevoice_local"])
def test_a_voice_without_a_value_is_not_configured_when_a_lora_is_also_an_option(model_id):
    # A LoRA alone gives a voice its speaker, so with a sample also settable there are
    # several options; the hint stops listing them and just says "not configured"
    assert ProjectVoiceUtil.make_no_voice_value_text(Project(tts_model_type=model_id)) == "not configured"


@pytest.mark.parametrize("model_id, setting, expected", [
    # Only a sample is settable
    ("chatterbox_local", None, "no sample set"),
    # Base clones; VoiceDesign takes only instructions; CustomVoice a speaker plus instructions
    ("qwen3tts_local", None, "no sample set"),
    ("qwen3tts_local", "voice_design", "no instructions set"),
    ("qwen3tts_local", "custom_voice", "not configured"),
])
def test_a_voice_without_a_value_names_the_only_settable_property(model_id, setting, expected):
    # The specific hint is kept while there is a single thing to set
    project = Project(tts_model_type=model_id)
    if setting:
        project.set_model_setting(model_id, "model_type", setting)
    assert ProjectVoiceUtil.make_no_voice_value_text(project) == expected
