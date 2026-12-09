"""Phase-3 converted server variants: configured payloads, menus and shared storage.

The expected payloads below were captured from the legacy per-server classes
immediately before their removal (phase 4); they pin the configured route to
the exact wire behavior the legacy implementations had.
"""
import copy
import json
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from catalog_toml_support import read_catalog, write_catalog
from tts_audiobook_tool.app_support.sgl_omni_util import SglOmniUtil
from tts_audiobook_tool.app_support.remote_tts_discovery import RemoteTtsDiscovery, RemoteTtsSnapshot
from tts_audiobook_tool.app_types import Sound
from tts_audiobook_tool.app_types.voice import Voice
from tts_audiobook_tool.menus.model.model_catalog_menu import ModelCatalogMenu
from tts_audiobook_tool.project import Project
from tts_audiobook_tool.project_support.model_settings import REGISTRY
from tts_audiobook_tool.project_support.project_serialization_util import ProjectSerializationUtil
from tts_audiobook_tool.sound.sound_file_util import SoundFileUtil
from tts_audiobook_tool.sound.sound_util import SoundUtil
from tts_audiobook_tool.tts import Tts, TtsRuntimeMode
from tts_audiobook_tool.tts_models.sgl_omni_configured import SglOmniBackendAdapter, ConfiguredSettings
from tts_audiobook_tool.tts_models.model_catalog import parse_spec
from tts_audiobook_tool.tts_models.sgl_omni_definition import DEFINITION_PATH, load_definitions
from tts_audiobook_tool.tts_models.tts_model_type import TtsBackendKind, TtsModelType

IDS = ("auk_sglomni", "auk_flash_sglomni", "fish_s2_sglomni", "higgs_v3_sglomni",
       "moss_delay_sglomni", "moss_local_sglomni", "qwen3tts_sglomni", "zonos2_sglomni",
       "zonos3_mini_sglomni")

# Nonstreaming expectations assume a 4s mocked reference (96000 zeros at
# 24kHz), speed 1.25 for AuK, French language, the second voice sample
# selected, and random seed 12345 where the variant sends a resolved seed.
GOLDEN_NONSTREAMING = {
    "auk_sglomni": [
        {"input": prompt, "stream": False, "response_format": "wav", "seed": 12345,
         "references": [{"audio_path": "data:{second}", "text": "éclair"}],
         "stage_params": {"auk_engine": {"gen_seconds": seconds}}}
        for prompt, seconds in (("One word", 3.657142857142857), ("Different words here", 9.142857142857142))
    ],
    "auk_flash_sglomni": None,  # same shape as auk_sglomni
    "fish_s2_sglomni": [
        {"input": prompt, "stream": False, "temperature": 0.7, "top_p": 0.9, "top_k": 30,
         "references": [{"audio_path": "data:{second}", "text": "éclair"}]}
        for prompt in ("One word", "Different words here")
    ],
    "higgs_v3_sglomni": [
        {"input": prompt, "stream": False, "temperature": 1.0, "top_p": 1.0, "top_k": 100,
         "max_tokens": 1536,
         "references": [{"audio_path": "data:{second}", "text": "éclair"}]}
        for prompt in ("One word", "Different words here")
    ],
    "moss_delay_sglomni": [
        {"input": prompt, "stream": False, "temperature": 1.7, "audio_top_p": 0.8,
         "audio_top_k": 25, "seed": 12345, "max_new_tokens": 1024, "language": "French",
         "references": [{"audio_path": "data:{second}", "text": "éclair"}]}
        for prompt in ("One word", "Different words here")
    ],
    "moss_local_sglomni": [
        {"input": prompt, "stream": False, "temperature": 1.0, "audio_top_p": 0.95,
         "audio_top_k": 50, "seed": 12345, "max_new_tokens": 1024, "language": "French",
         "references": [{"audio_path": "data:{second}", "text": "éclair"}]}
        for prompt in ("One word", "Different words here")
    ],
    "qwen3tts_sglomni": [
        {"input": prompt, "stream": False, "temperature": 0.9, "top_p": 1.0, "top_k": 50,
         "repetition_penalty": 1.3, "seed": 12345,
         "references": [{"audio_path": "data:{second}", "text": "éclair"}]}
        for prompt in ("One word", "Different words here")
    ],
    "zonos2_sglomni": [
        {"input": prompt, "stream": False, "max_new_tokens": tokens, "top_k": 100,
         "temperature": 1.15, "repetition_penalty": 1.2,
         "references": [{"audio_path": "data:{second}"}]}
        for prompt, tokens in (("One word", 280), ("Different words here", 320))
    ],
    # Not a legacy capture: the model was added after the configured route.
    "zonos3_mini_sglomni": [
        {"input": prompt, "stream": False, "max_new_tokens": 1024, "temperature": 0.75,
         "top_p": 0.69, "top_k": 80, "repetition_penalty": 2.4, "seed": 12345,
         "references": [{"audio_path": "data:{second}"}]}
        for prompt in ("One word", "Different words here")
    ],
}

GOLDEN_STREAMING = {
    "fish_s2_sglomni": {"input": "hello", "stream": True, "temperature": 0.7, "top_p": 0.9,
                       "top_k": 30, "references": [{"audio_path": "data:{sample}", "text": "spoken"}]},
    "higgs_v3_sglomni": {"input": "hello", "stream": True, "temperature": 1.0, "top_p": 1.0,
                        "top_k": 100, "max_tokens": 1536,
                        "references": [{"audio_path": "data:{sample}", "text": "spoken"}]},
    "qwen3tts_sglomni": {"input": "hello", "stream": True, "temperature": 0.9, "top_p": 1.0,
                        "top_k": 50, "seed": 12345, "response_format": "pcm",
                        "references": [{"audio_path": "data:{sample}"}]},
    "zonos2_sglomni": {"input": "hello", "stream": True, "max_new_tokens": 240, "top_k": 100,
                      "temperature": 1.15, "repetition_penalty": 1.2,
                      "references": [{"audio_path": "data:{sample}"}], "response_format": "pcm"},
    "zonos3_mini_sglomni": {"input": "hello", "stream": True, "max_new_tokens": 1024,
                           "temperature": 0.75, "top_p": 0.69, "top_k": 80,
                           "repetition_penalty": 2.4, "seed": 12345,
                           "references": [{"audio_path": "data:{sample}"}], "response_format": "pcm"},
}


def resolve_golden(payloads, first, second, sample):
    """Fill golden audio_path placeholders with the test run's real paths."""
    resolved = json.loads(json.dumps(payloads))
    stack = [resolved] if isinstance(resolved, list) else [resolved]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            for key, value in item.items():
                if isinstance(value, str):
                    item[key] = value.format(first=first, second=second, sample=sample)
                elif isinstance(value, (dict, list)):
                    stack.append(value)
        elif isinstance(item, list):
            stack.extend(item)
    return resolved


@pytest.fixture
def server_mode(monkeypatch):
    # conftest's initialize_tts_type_for_tests restores Tts, catalog and registry state.
    monkeypatch.setattr(Tts, "_probe_backend_mode", staticmethod(lambda: TtsRuntimeMode.REMOTE_CLIENT))
    monkeypatch.setattr(RemoteTtsDiscovery, "get_snapshot", classmethod(lambda cls: RemoteTtsSnapshot(
        backend_kind=TtsBackendKind.SGL_OMNI,
        candidates=((Tts.get_active_type(), Tts._selected_server_model_id),))))

    def install(model_id):
        Tts._configured_runtime = None
        Tts.init_local_model_type()
        Tts._type = TtsModelType.require_by_id(model_id)
        Tts._selected_server_model_id = model_id
        return Tts.get_instance()

    return install


@pytest.fixture
def capture(monkeypatch):
    calls = []
    sound = Sound(np.array([0.1], dtype=np.float32), 24000)
    monkeypatch.setattr(SglOmniUtil, "get_base_url", lambda: "http://example.test")
    monkeypatch.setattr(SglOmniUtil, "check_readiness", lambda _: pytest.fail("unexpected per-call readiness probe"))
    monkeypatch.setattr(SoundUtil, "make_audio_data_uri", lambda path: "data:" + path)
    monkeypatch.setattr(SoundFileUtil, "load", lambda path: Sound(np.zeros(96000, dtype=np.float32), 24000))
    monkeypatch.setattr("random.randrange", lambda *args: 12345)

    def concurrent(url, payloads, **kwargs):
        calls.extend(payloads)
        return [sound] * len(payloads)

    def streaming(url, payload, **kwargs):
        calls.append(payload)
        if kwargs["on_stream_chunk"]:
            kwargs["on_stream_chunk"](sound.data)
        if kwargs["on_stream_end"]:
            kwargs["on_stream_end"]()
        return sound

    monkeypatch.setattr(SglOmniUtil, "generate_concurrent", concurrent)
    monkeypatch.setattr(SglOmniUtil, "generate_streaming", streaming)
    return calls


def test_variant_switch_clears_previous_adapter_and_reuses_current(server_mode, monkeypatch):
    from tts_audiobook_tool.app_support import app_memory
    monkeypatch.setattr(app_memory, "gc_ram_vram", lambda: None)
    first = server_mode("fish_s2_sglomni")
    assert Tts.get_instance() is first
    Tts.set_type(TtsModelType.require_by_id("qwen3tts_sglomni"))
    second = Tts.get_instance()
    assert second is not first
    assert second is Tts.get_instance()
    assert second.INFO.id == "qwen3tts_sglomni"
    Tts.clear_tts_model()
    assert Tts.get_instance_if_exists() is None


def test_all_builtins_are_configured_without_catalog_duplication(server_mode):
    catalog = read_catalog(DEFINITION_PATH)
    assert catalog["schema_version"] == 1
    assert any(entry["id"] == "none" and "backend_kind" not in entry for entry in catalog["models"])
    assert any(entry.get("backend_kind") == "local" for entry in catalog["models"])
    assert all(entry["backend_kind"] == "sgl_omni"
               for entry in catalog["models"] if entry["id"] in IDS)
    assert all("symbol" not in entry for entry in catalog["models"])
    for entry in catalog["models"]:
        handle = TtsModelType.require_by_id(entry["id"])
        assert handle.id == entry["id"]
        assert TtsModelType.require_by_id(entry["id"]) is handle
        assert handle.value == parse_spec(entry)
    assert [handle.id for handle in TtsModelType.all()] == [entry["id"] for entry in catalog["models"]]
    definitions = load_definitions().models
    # Additional data-only shipped models are available through the same lookup.
    assert set(IDS) <= set(definitions)
    assert [id for id in definitions if id in IDS] == list(IDS)
    server_mode("higgs_v3_sglomni")
    assert all(Tts.get_configured_definition(TtsModelType.require_by_id(id)).spec == definitions[id].spec for id in IDS)
    assert [handle.id for handle in TtsModelType.all() if handle.id in IDS] == list(IDS)
    assert TtsModelType.find_tts_type_using_sgl_omni_model_id("auk-flash") is TtsModelType.require_by_id("auk_flash_sglomni")
    assert TtsModelType.find_tts_type_using_sgl_omni_model_id("moss-tts-local") is TtsModelType.require_by_id("moss_local_sglomni")
    assert len({TtsModelType.require_by_id(id) for id in IDS}) == len(IDS)


@pytest.mark.parametrize("model_id", IDS)
def test_configured_payload_matches_recorded_legacy_payload(model_id, server_mode, capture, tmp_path):
    for name in ("first.flac", "second.flac"):
        (tmp_path / name).write_bytes(b"audio")
    instance = server_mode(model_id)
    assert isinstance(instance, SglOmniBackendAdapter)
    project = Project.model_validate({"dir_path": str(tmp_path), "tts_model_type": Tts.get_active_type().id})
    voice_binding = REGISTRY.get(model_id, "file_name")
    project.set_model_setting(model_id, "file_name", ["first.flac", "second.flac"])
    if (model_id, "transcript") in REGISTRY.bindings:
        project.set_model_setting(model_id, "transcript", ["first", "éclair"])
    if model_id in ("auk_sglomni", "auk_flash_sglomni"):
        project.set_model_setting(model_id, "speed", 1.25)
    if model_id == "qwen3tts_sglomni":
        project.set_model_setting(model_id, "repetition_penalty", 1.3)
    project.language_code = "fr"
    prompts = ["One word", "Different words here"]
    assert isinstance(instance.generate_using_project(project, prompts, voice_selection_index=1), list)
    first, second = tmp_path / "first.flac", tmp_path / "second.flac"
    expected = resolve_golden(
        GOLDEN_NONSTREAMING["auk_sglomni"] if model_id == "auk_flash_sglomni" else GOLDEN_NONSTREAMING[model_id],
        first, second, second)
    assert capture == expected
    assert capture[0]["references"][0]["audio_path"].endswith("second.flac")
    assert project.get_model_setting(model_id, "file_name") == ["first.flac", "second.flac"]
    assert voice_binding.group == REGISTRY.get(model_id, "file_name").group
    if model_id in ("auk_sglomni", "auk_flash_sglomni", "moss_delay_sglomni", "moss_local_sglomni", "qwen3tts_sglomni",
                    "zonos3_mini_sglomni"):
        assert capture[0]["seed"] == 12345
    else:
        assert "seed" not in capture[0]


@pytest.mark.parametrize("model_id", list(GOLDEN_STREAMING))
def test_streamed_payload_and_callbacks_match_expected(model_id, server_mode, capture, tmp_path):
    sample = tmp_path / "sample.flac"
    sample.write_bytes(b"audio")
    instance = server_mode(model_id)
    project = Project.model_validate({"dir_path": str(tmp_path), "tts_model_type": Tts.get_active_type().id})
    project.set_model_setting(model_id, "file_name", ["sample.flac"])
    if model_id in ("higgs_v3_sglomni", "fish_s2_sglomni"):
        project.set_model_setting(model_id, "transcript", ["spoken"])
    signals = []
    callbacks = {"on_stream_chunk": lambda _: signals.append("chunk"),
                 "on_stream_end": lambda: signals.append("end")}
    instance.generate_using_project(project, ["hello"], **callbacks)
    assert capture == [resolve_golden(GOLDEN_STREAMING[model_id], sample, sample, sample)]
    assert signals == ["chunk", "end"]
    assert capture[0]["stream"] is True
    if model_id in ("qwen3tts_sglomni", "zonos2_sglomni", "zonos3_mini_sglomni"):
        assert capture[0]["response_format"] == "pcm"
    else:
        assert "response_format" not in capture[0]


@pytest.mark.parametrize("index,streaming,expected", [(0, False, 0), (1, False, 29), (2, False, None), (1, True, 29)])
def test_zonos3_mini_sends_only_selected_voice_rate_bucket(index, streaming, expected, server_mode, capture, tmp_path):
    # Storage/UI are 1-based, but both wire routes send zero-based buckets;
    # a sample-less voice can use an override, and Disabled never inherits one.
    model_id = "zonos3_mini_sglomni"
    (tmp_path / "sample.flac").write_bytes(b"audio")
    instance = server_mode(model_id)
    project = Project(dir_path=str(tmp_path), tts_model_type=model_id, voice_references=[
        Voice(speaking_rate_buckets={model_id: 1}),
        Voice("sample.flac", speaking_rate_buckets={model_id: 30, "other_model": 7}),
        Voice(speaking_rate_buckets={"other_model": 4}),
    ])
    callbacks = {"on_stream_chunk": lambda _: None} if streaming else {}
    prompts = ["hello"] if streaming else ["hello", "another sentence"]
    result = instance.generate_using_project(project, prompts, voice_selection_index=index, **callbacks)
    assert isinstance(result, list) and len(result) == len(prompts)
    for payload in capture:
        assert payload["stream"] is streaming
        if expected is None:
            assert "condition_buckets" not in payload
        else:
            assert payload["condition_buckets"] == {"speaking_rate": expected}
        assert "condition_values" not in payload


def test_other_sgl_models_ignore_retained_voice_rate_buckets(server_mode, capture):
    # An inactive ZONOS3 override survives switching models without leaking onto the wire.
    instance = server_mode("zonos2_sglomni")
    project = Project(tts_model_type="zonos2_sglomni", voice_references=[
        Voice(speaking_rate_buckets={"zonos3_mini_sglomni": 7, "zonos2_sglomni": 5}),
    ])
    instance.generate_using_project(project, ["hello"])
    assert "condition_buckets" not in capture[0]
    assert project.voice_references[0].speaking_rate_buckets["zonos3_mini_sglomni"] == 7


def test_zonos3_mini_streams_pcm_through_http_client(server_mode, monkeypatch):
    # Exercise catalog -> adapter -> PCM decoding without a clone or metadata
    # headers. Callbacks must arrive before EOF, even across split int16 samples.
    model_id = "zonos3_mini_sglomni"
    instance = server_mode(model_id)
    assert instance.INFO.can_stream
    project = Project(tts_model_type=model_id)
    project.set_model_setting(model_id, "seed", 42)
    pcm = np.array([0, 8192, -8192, 32767, -32768], dtype="<i2")
    raw = pcm.tobytes()
    chunks = []
    signals = []
    payloads = []

    class PcmStream(httpx.SyncByteStream):
        def __iter__(self):
            yield raw[:3]
            assert signals == ["chunk"]
            yield raw[3:]
            assert signals == ["chunk", "chunk"]

    def handler(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(200, stream=PcmStream())

    client_class = httpx.Client

    def make_client(*args, **kwargs):
        return client_class(*args, transport=httpx.MockTransport(handler), **kwargs)

    def on_chunk(data):
        chunks.append(data.copy())
        signals.append("chunk")

    monkeypatch.setattr(httpx, "Client", make_client)
    monkeypatch.setattr(SglOmniUtil, "get_base_url", lambda: "http://example.test")
    result = instance.generate_using_project(
        project, ["hello"], on_stream_chunk=on_chunk,
        on_stream_end=lambda: signals.append("end"))

    assert isinstance(result, list) and len(result) == 1
    assert payloads[0]["stream"] is True
    assert payloads[0]["response_format"] == "pcm"
    assert payloads[0]["seed"] == 42
    assert payloads[0]["max_new_tokens"] == 1024
    assert "references" not in payloads[0]
    assert signals == ["chunk", "chunk", "end"]
    assert result[0].sr == instance.INFO.default_output_sample_rate
    expected = pcm.astype(np.float32) / 32768.0
    np.testing.assert_array_equal(np.concatenate(chunks), expected)
    np.testing.assert_array_equal(result[0].data, expected)


def test_fish_server_cap_and_reset_are_private_to_server(server_mode, capture, monkeypatch):
    # Server Fish S2 caps outgoing top_k without rewriting its stored value, and
    # its edits no longer reach local Fish S2 now that the group is retired.
    server_mode("fish_s2_sglomni")
    definition = Tts.get_configured_definition(Tts.get_active_type())
    project = Project(tts_model_type=Tts.get_active_type().id)
    monkeypatch.setattr(Project, "save", lambda self: "")
    project.set_model_setting("fish_s2_local", "top_k", 40)
    project.set_model_setting("fish_s2_sglomni", "top_k", 73)
    assert ConfiguredSettings.get(project, definition.parameters["top_k"], "fish_s2_sglomni") == 73
    assert any("clamp to 30" in warning for warning in Tts.get_model_support(project).get_warning_issues(project))
    Tts.get_instance().generate_using_project(project, ["hello"])
    assert capture[0]["top_k"] == 30
    assert "seed" not in capture[0]
    assert project.get_model_setting("fish_s2_sglomni", "top_k") == 73
    saved = ProjectSerializationUtil.to_project_json_dict(project)["model_settings"]
    assert "fish_s2" not in saved["shared"]
    assert saved["models"]["fish_s2_sglomni"]["parameters"]["top_k"] == 73
    assert ConfiguredSettings.set(project, definition.parameters["top_p"], 0.8, "fish_s2_sglomni") == ""
    assert project.get_model_setting("fish_s2_sglomni", "top_p") == 0.8
    assert project.get_model_setting("fish_s2_local", "top_p") == -1.0
    assert ConfiguredSettings.set(project, definition.parameters["top_k"], None, "fish_s2_sglomni") == ""
    assert project.get_model_setting("fish_s2_sglomni", "top_k") == -1
    assert project.get_model_setting("fish_s2_local", "top_k") == 40


def test_auk_speed_utf8_and_seed_are_one_per_call(server_mode, capture, tmp_path):
    (tmp_path / "sample.flac").write_bytes(b"audio")
    instance = server_mode("auk_flash_sglomni")
    project = Project.model_validate({"dir_path": str(tmp_path), "tts_model_type": Tts.get_active_type().id})
    project.set_model_setting("auk_flash_sglomni", "file_name", ["sample.flac"])
    project.set_model_setting("auk_flash_sglomni", "transcript", ["é"])
    project.set_model_setting("auk_flash_sglomni", "speed", 2.0)
    instance.generate_using_project(project, ["à", "abcd"], force_random_seed=True)
    assert [payload["stage_params"]["auk_engine"]["gen_seconds"] for payload in capture] == [2.0, 4.0]
    assert [payload["seed"] for payload in capture] == [12345, 12345]
    assert all("speed" not in payload and payload["response_format"] == "wav" for payload in capture)


@pytest.mark.parametrize("stored_seed, force_random, cap, expected, stop", [
    (-1, False, -1, 2**32 - 2, 2**32 - 1),
    (-1, False, 7, 7, 8),
    (-1, False, 0, 0, 1),
    (999, True, 7, 7, 8),
    (999, False, 7, 999, None),
])
def test_sgl_random_seed_cap_preserves_seed_reuse_and_fixed_values(
        server_mode, capture, monkeypatch, tmp_path, stored_seed, force_random, cap, expected, stop):
    (tmp_path / "sample.flac").write_bytes(b"audio")
    instance = server_mode("auk_flash_sglomni")
    project = Project.model_validate({"dir_path": str(tmp_path), "tts_model_type": Tts.get_active_type().id})
    project.set_model_setting("auk_flash_sglomni", "file_name", ["sample.flac"])
    project.set_model_setting("auk_flash_sglomni", "transcript", ["spoken"])
    project.set_model_setting("auk_flash_sglomni", "seed", stored_seed)
    draws = []

    def draw(start, end):
        draws.append((start, end))
        return end - 1

    monkeypatch.setattr("tts_audiobook_tool.tts_models.sgl_omni_configured.random.randrange", draw)
    result = instance.generate_using_project(
        project, ["first", "second"], force_random_seed=force_random, max_random_seed=cap)
    assert not isinstance(result, str)
    assert draws == ([] if stop is None else [(0, stop)])
    assert [payload["seed"] for payload in capture] == [expected, expected]
    assert all("max_random_seed" not in payload for payload in capture)


def test_seed_omitting_sgl_backend_ignores_random_cap(server_mode, capture, monkeypatch):
    instance = server_mode("zonos2_sglomni")
    monkeypatch.setattr("tts_audiobook_tool.tts_models.sgl_omni_configured.random.randrange",
                        lambda *_: pytest.fail("seed-omitting backend must not draw a seed"))
    result = instance.generate_using_project(
        Project(tts_model_type=Tts.get_active_type().id), ["hello"],
        force_random_seed=True, max_random_seed=0)
    assert not isinstance(result, str)
    assert "seed" not in capture[0] and "max_random_seed" not in capture[0]


def test_qwen_optional_penalty_and_optional_reference_text(server_mode, capture, tmp_path):
    # Server Qwen3 sends only its own private settings, including its seed;
    # local Qwen3 edits no longer reach it now that the group is retired.
    (tmp_path / "sample.flac").write_bytes(b"audio")
    instance = server_mode("qwen3tts_sglomni")
    project = Project.model_validate({"dir_path": str(tmp_path), "tts_model_type": Tts.get_active_type().id})
    project.set_model_setting("qwen3tts_sglomni", "file_name", ["sample.flac"])
    project.set_model_setting("qwen3tts_sglomni", "seed", 77)
    project.set_model_setting("qwen3tts_local", "seed", 5)
    instance.generate_using_project(project, ["hello"])
    assert "repetition_penalty" not in capture[0]
    assert "text" not in capture[0]["references"][0]
    assert capture[0]["seed"] == 77 and "response_format" not in capture[0]
    project.set_model_setting("qwen3tts_local", "repetition_penalty", 1.2)
    capture.clear()
    instance.generate_using_project(project, ["hello"])
    assert "repetition_penalty" not in capture[0]
    project.set_model_setting("qwen3tts_sglomni", "repetition_penalty", 1.05)
    capture.clear()
    instance.generate_using_project(project, ["hello"])
    assert capture[0]["repetition_penalty"] == 1.05


def test_zonos_per_prompt_tokens_and_no_transcript(server_mode, capture):
    instance = server_mode("zonos2_sglomni")
    instance.generate_using_project(Project(tts_model_type=Tts.get_active_type().id), ["word", " ".join(["word"] * 100)])
    assert [payload["max_new_tokens"] for payload in capture] == [240, 4096]
    assert all("seed" not in payload for payload in capture)


def test_moss_variants_language_music_and_no_rolling_block(server_mode, capture):
    for model_id, rate, local in (("moss_delay_sglomni", 24000, False), ("moss_local_sglomni", 48000, True)):
        server_mode(model_id)
        project = Project(tts_model_type=Tts.get_active_type().id)
        project.language_code = "fr"
        project.set_model_setting(model_id, "batch_size", 3)
        project.set_model_setting("moss_local", "rolling_cont", 2)
        support = Tts.get_model_support(project)
        assert support.get_blocking_issues(project, None) == []
        assert support.get_warning_issues(project) == [
            'Language value passed to model: French (project language code = "fr")']
        assert support.get_output_sample_rate(project) == rate
        assert support.can_hallucinate_music(project) is local
        assert support.should_trim_trailing_token_noise(project) is local


def test_moss_variants_do_not_inherit_local_rolling_blocker(server_mode, capture, tmp_path):
    (tmp_path / "sample.flac").write_bytes(b"audio")
    for model_id in ("moss_delay_sglomni", "moss_local_sglomni"):
        instance = server_mode(model_id)
        project = Project.model_validate({"dir_path": str(tmp_path), "tts_model_type": Tts.get_active_type().id})
        project.set_model_setting(model_id, "file_name", ["sample.flac"])
        project.set_model_setting(model_id, "batch_size", 3)
        project.set_model_setting("moss_local", "rolling_cont", 2)
        assert isinstance(instance.generate_using_project(project, ["hello"]), list)


@pytest.mark.parametrize("model_id, prefix", [
    ("moss_delay_sglomni", "delay"),
    ("moss_local_sglomni", "local"),
])
def test_moss_server_payload_uses_only_its_private_settings(model_id, prefix, server_mode, capture, tmp_path):
    instance = server_mode(model_id)
    project = Project(dir_path=str(tmp_path), tts_model_type=model_id)
    moss_ids = ("moss_local", "moss_delay_sglomni", "moss_local_sglomni")
    for index, owner in enumerate(moss_ids, start=1):
        # moss_local owns one seed per preset; remote members own a single seed.
        for seed_name in (("delay_seed", "local_seed", "local_v15_seed") if owner == "moss_local" else ("seed",)):
            project.set_model_setting(owner, seed_name, index)
        project.set_model_setting(owner, "batch_size", index)
        for architecture in ("delay", "local"):
            if (owner, f"{architecture}_temperature") in REGISTRY.bindings:
                project.set_model_setting(owner, f"{architecture}_temperature", 1.0 + index * 0.1)
                project.set_model_setting(owner, f"{architecture}_top_p", 0.5 + index * 0.1)
                project.set_model_setting(owner, f"{architecture}_top_k", 10 * index)

    selected_index = moss_ids.index(model_id) + 1
    # V4 keeps one project-wide voice list; private sampling stays per owner.
    filename = f"{model_id}.flac"
    (tmp_path / filename).write_bytes(b"audio")
    project.set_model_setting(model_id, "file_name", [filename])
    project.set_model_setting(model_id, "transcript", [f"voice {selected_index}"])
    assert project.voice_references == [Voice(file_name=filename, transcript=f"voice {selected_index}")]
    for index, owner in enumerate(moss_ids, start=1):
        for seed_name in (("delay_seed", "local_seed", "local_v15_seed") if owner == "moss_local" else ("seed",)):
            assert project.get_model_setting(owner, seed_name) == index
        assert project.get_model_setting(owner, "batch_size") == index
        assert not REGISTRY.get(owner, "file_name").group
    parameter = instance.definition.parameters[f"{prefix}_temperature"]
    assert ConfiguredSettings.get(project, parameter, model_id) == 1.0 + selected_index * 0.1
    assert isinstance(instance.generate_using_project(project, ["hello"]), list)
    assert capture == [{
        "input": "hello", "stream": False,
        "temperature": 1.0 + selected_index * 0.1,
        "audio_top_p": 0.5 + selected_index * 0.1, "audio_top_k": 10 * selected_index,
        "seed": selected_index, "max_new_tokens": 1024, "language": "English",
        "references": [{"audio_path": f"data:{tmp_path / (model_id + '.flac')}",
                        "text": f"voice {selected_index}"}],
    }]


def test_menu_seed_and_shared_fish_edit_without_storage_mutation(server_mode, monkeypatch):
    from tts_audiobook_tool.menus.menu_util import MenuSubheader
    from tts_audiobook_tool.menus.model.model_menu_shared import MODEL_ADVANCED_SUBHEADER

    for id, size in (("auk_sglomni", 2), ("moss_delay_sglomni", 4), ("fish_s2_sglomni", 3)):
        server_mode(id)
        items = ModelCatalogMenu.make_items(SimpleNamespace(project=Project(tts_model_type=Tts.get_active_type().id)), Tts.get_configured_definition(Tts.get_active_type()))
        # The declared controls sit under the "Advanced" menu subheader entry.
        assert [item.label for item in items if isinstance(item, MenuSubheader)] == [MODEL_ADVANCED_SUBHEADER]
        assert len([item for item in items if not isinstance(item, MenuSubheader)]) == size
        if id != "fish_s2_sglomni":
            assert "Seed" in items[-1].label


def test_readiness_selected_reference_and_auk_all_samples(server_mode, capture, tmp_path):
    (tmp_path / "first.flac").write_bytes(b"audio")
    for id in ("fish_s2_sglomni", "auk_sglomni"):
        instance = server_mode(id)
        project = Project.model_validate({"dir_path": str(tmp_path), "tts_model_type": Tts.get_active_type().id})
        project.set_model_setting(id, "file_name", ["first.flac", "missing.flac"])
        project.set_model_setting(id, "transcript", ["first", ""])
        issues = Tts.get_model_support(project).get_blocking_issues(project, None)
        assert not any(issue.short in ("voice sample", "voice clone transcript") for issue in issues)
        assert "transcript" in instance.generate_using_project(project, ["hello"], voice_selection_index=1)
        project.set_model_setting(id, "transcript", ["first", "second"])
        assert "missing.flac" in instance.generate_using_project(project, ["hello"], voice_selection_index=1)
        assert not capture


def test_fish_server_menu_reset_and_edit_stay_private(server_mode, monkeypatch):
    instance = server_mode("fish_s2_sglomni")
    project = Project(tts_model_type=Tts.get_active_type().id)
    project.set_model_setting("fish_s2_local", "top_k", 50)
    project.set_model_setting("fish_s2_sglomni", "top_k", 73)
    monkeypatch.setattr(Project, "save", lambda self: "")
    monkeypatch.setattr("tts_audiobook_tool.menus.model.model_catalog_menu.printt", lambda *_: None)
    monkeypatch.setattr("tts_audiobook_tool.menus.model.model_catalog_menu.print_feedback", lambda *_: None)
    monkeypatch.setattr("tts_audiobook_tool.menus.model.model_catalog_menu.ask.ask_input",
                        lambda **_: next(responses))
    responses = iter(("-1", "25"))
    state = SimpleNamespace(project=project)
    item = ModelCatalogMenu.make_items(state, instance.definition)[-1]
    item.handler(state, item)
    assert project.get_model_setting("fish_s2_sglomni", "top_k") == -1
    item.handler(state, item)
    assert project.get_model_setting("fish_s2_sglomni", "top_k") == 25
    assert project.get_model_setting("fish_s2_local", "top_k") == 50
    saved = ProjectSerializationUtil.to_project_json_dict(project)
    assert saved["model_settings"]["models"]["fish_s2_sglomni"]["parameters"]["top_k"] == 25
    assert saved["model_settings"]["models"]["fish_s2_local"]["parameters"]["top_k"] == 50


def test_auk_reference_load_failure_is_forwarded(server_mode, capture, monkeypatch, tmp_path):
    (tmp_path / "sample.flac").write_bytes(b"audio")
    instance = server_mode("auk_sglomni")
    project = Project.model_validate({"dir_path": str(tmp_path), "tts_model_type": Tts.get_active_type().id})
    project.set_model_setting("auk_sglomni", "file_name", ["sample.flac"])
    project.set_model_setting("auk_sglomni", "transcript", ["words"])
    project.set_model_setting("auk_sglomni", "speed", 1.5)
    monkeypatch.setattr(SoundFileUtil, "load", lambda _: "invalid reference")
    assert instance.generate_using_project(project, ["hello"]) == "invalid reference"
    assert not capture
    project.set_model_setting("auk_sglomni", "speed", 1.0)
    instance.generate_using_project(project, ["hello"])
    assert "stage_params" not in capture[0] and "speed" not in capture[0]


def test_retired_fish_storage_round_trip_and_v2_migration(server_mode):
    project = Project.model_validate({
        "version": 2, "fish_s2_top_k": 82, "fish_s2_seed": -1,
        "fish_s2_voice_file_name": ["one.flac"], "fish_s2_voice_transcript": ["one"],
        "fish_s2_server_concurrent_requests": 3,
    })
    server_mode("fish_s2_sglomni")
    serialized = ProjectSerializationUtil.to_project_json_dict(project)
    serialized["model_settings"]["models"]["future_model"] = {"future": [1, 2]}
    serialized["model_settings"]["shared"]["future_group"] = {"model_ids": ["future_model"], "future": True}
    project = Project.model_validate(serialized)
    assert project.get_model_setting("fish_s2_local", "top_k") == 82
    assert project.get_model_setting("fish_s2_sglomni", "top_k") == 82
    assert project.get_model_setting("fish_s2_local", "seed") == -1
    assert ("fish_s2_sglomni", "seed") not in REGISTRY.bindings
    assert project.get_model_setting("fish_s2_sglomni", "file_name") == ["one.flac"]
    assert project.get_model_setting("fish_s2_sglomni", "concurrent_requests") == 3
    saved = ProjectSerializationUtil.to_project_json_dict(project)
    assert saved["model_settings"]["models"]["future_model"] == {"future": [1, 2]}
    assert saved["model_settings"]["shared"]["future_group"]["future"] is True
    assert "fish_s2_top_k" not in saved
    assert "fish_s2" not in saved["model_settings"]["shared"]
    assert saved["model_settings"]["models"]["fish_s2_local"]["parameters"]["top_k"] == 82
    assert saved["model_settings"]["models"]["fish_s2_sglomni"]["parameters"]["top_k"] == 82
    assert saved["model_settings"]["models"]["fish_s2_sglomni"]["orchestration"]["concurrent_requests"] == 3


def test_missing_builtin_definition_cannot_fall_back_to_legacy(tmp_path, server_mode, monkeypatch):
    server_mode("fish_s2_sglomni")
    data = read_catalog(DEFINITION_PATH)
    data["models"] = [entry for entry in data["models"] if entry["id"] != "fish_s2_sglomni"]
    path = write_catalog(tmp_path / "missing.toml", data)
    with pytest.raises(ValueError, match="missing built-in.*fish_s2_sglomni"):
        load_definitions(path)
    monkeypatch.setattr("tts_audiobook_tool.tts_models.sgl_omni_definition.load_definitions", lambda: load_definitions(path))
    with pytest.raises(ValueError, match="missing built-in.*fish_s2_sglomni"):
        Tts.init_local_model_type()
    assert not Tts._configured_definitions
    assert Tts._configured_runtime is None


def test_loader_rejects_policy_and_owner_collisions_atomically(tmp_path):
    source = read_catalog(DEFINITION_PATH)
    for model_id, mutate, error in (
        ("fish_s2_sglomni", lambda e: e["sgl_omni"]["parameters"]["top_k"].update(project_attr="qwen3_top_k"), "top_k.*project_attr"),
        ("zonos2_sglomni", lambda e: e["sgl_omni"]["behavior"].update(prompt_policy="eval"), "prompt_policy"),
        ("auk_sglomni", lambda e: e["sgl_omni"]["parameters"]["speed"].update(default_sentinel=-1), r"speed\.(?:default_sentinel|sentinel)"),
        ("qwen3tts_sglomni", lambda e: e["sgl_omni"]["request_stream_defaults"].update(input="bad"), "request_stream_defaults.input"),
        ("zonos3_mini_sglomni", lambda e: e["sgl_omni"]["request_defaults"].update(condition_buckets=1), "request_defaults.condition_buckets"),
        ("zonos3_mini_sglomni", lambda e: e["sgl_omni"]["parameters"]["top_k"].update(request_key="condition_buckets"), "top_k.request_key"),
    ):
        data = copy.deepcopy(source)
        mutate(next(e for e in data["models"] if e["id"] == model_id))
        path = write_catalog(tmp_path / "bad.toml", data)
        before = TtsModelType.require_by_id("auk_sglomni").value
        with pytest.raises(ValueError, match=error):
            load_definitions(path)
        assert TtsModelType.require_by_id("auk_sglomni").value is before


def test_fixed_max_new_tokens_allowed_unless_prompt_policy_computes_it(tmp_path):
    # Any model may pin a fixed token budget in ordinary request defaults (not
    # only MOSS); a prompt policy that computes it per prompt (Zonos2) conflicts,
    # and stream defaults never accept it.
    source = read_catalog(DEFINITION_PATH)
    data = copy.deepcopy(source)
    next(e for e in data["models"] if e["id"] == "higgs_v3_sglomni")["sgl_omni"]["request_defaults"]["max_new_tokens"] = 512
    definition = load_definitions(write_catalog(tmp_path / "fixed.toml", data)).models["higgs_v3_sglomni"]
    assert definition.request_defaults["max_new_tokens"] == 512
    for model_id, field, error in (
        ("zonos2_sglomni", "request_defaults", "request_defaults.max_new_tokens.*prompt policy"),
        ("qwen3tts_sglomni", "request_stream_defaults", "request_stream_defaults.max_new_tokens"),
    ):
        data = copy.deepcopy(source)
        entry = next(e for e in data["models"] if e["id"] == model_id)["sgl_omni"]
        entry.setdefault(field, {})["max_new_tokens"] = 512
        with pytest.raises(ValueError, match=error):
            load_definitions(write_catalog(tmp_path / "bad.toml", data))


def test_configured_backend_has_no_static_model_class(server_mode):
    # One representative preserves the real unsupported class-lookup branch.
    server_mode("fish_s2_sglomni")
    with pytest.raises(Exception, match="Not implemented"):
        Tts.get_class_for_type(TtsModelType.require_by_id("fish_s2_sglomni"))


@pytest.mark.parametrize("model_id", tuple(load_definitions().models))
def test_catalog_controls_are_partitioned_without_changing_order(monkeypatch, model_id):
    from tts_audiobook_tool.menus.menu_util import MenuItem, MenuSubheader
    from tts_audiobook_tool.menus.voice.voice_catalog_menu import VoiceCatalogMenu
    from tts_audiobook_tool.menus.model.model_catalog_menu import ModelCatalogMenu
    from tts_audiobook_tool.menus.voice.voice_menu_shared import VoiceMenuShared
    from tts_audiobook_tool.menus.model.model_menu_shared import MODEL_ADVANCED_SUBHEADER, ModelMenuShared

    definition = load_definitions().models[model_id]
    state = SimpleNamespace(project=Project(tts_model_type=model_id))
    voice_items = [MenuItem(label, lambda *_: None)
                   for label in ("samples", "selection mode", "selections")]
    voice_calls = []

    def make_voice_items(current, model_type, **kwargs):
        assert current is state and model_type.id == model_id
        extra_items = kwargs.pop("voice_extra_items")
        assert callable(extra_items) is (model_id == "zonos3_mini_sglomni")
        assert kwargs == {"preset_choices": None, "allow_custom_preset": False}
        voice_calls.append(model_type)
        return voice_items

    monkeypatch.setattr(VoiceMenuShared, "make_voice_sample_items", make_voice_items)
    monkeypatch.setattr(ModelCatalogMenu, "make_parameter_item",
                        lambda _state, parameter, _label, *_, **__: MenuItem(parameter.name, lambda *_: None))
    monkeypatch.setattr(ModelMenuShared, "make_seed_item",
                        lambda *_, **__: MenuItem("seed", lambda *_: None))
    monkeypatch.setattr(ModelMenuShared, "make_choice_item",
                        lambda _state, parameter, *_, **__: MenuItem(parameter.name, lambda *_: None))

    actual_voice = VoiceCatalogMenu.make_items(state, definition)
    voice_control_count = sum(control.kind == "voice_samples" for control in definition.menu)
    assert actual_voice == voice_items * voice_control_count
    assert len(voice_calls) == voice_control_count
    assert not any(isinstance(item, MenuSubheader) for item in actual_voice)
    assert not hasattr(VoiceCatalogMenu, "make_parameter_item")

    actual_model = ModelCatalogMenu.make_items(state, definition)
    # The renderer partitions by is_high_level, not raw catalog order: high-level
    # controls first (each group keeps its catalog order), then an "Advanced"
    # menu subheader, then the rest. Under these monkeypatches each control is one
    # item, so the header sits exactly between the two groups whenever any advanced
    # item exists, and nowhere else.
    model_controls = [control for control in definition.menu if control.target_menu == "model"]
    high_level = [control for control in model_controls if control.is_high_level]
    advanced = [control for control in model_controls if not control.is_high_level]
    expected = ["seed" if control.kind == "seed" else control.parameter
                for control in high_level + advanced]
    if advanced:
        expected = expected[:len(high_level)] + [MODEL_ADVANCED_SUBHEADER] + expected[len(high_level):]
    assert [item.label for item in actual_model] == expected
    headers = [index for index, item in enumerate(actual_model) if isinstance(item, MenuSubheader)]
    if advanced:
        assert headers == [len(high_level)]
    else:
        assert not headers  # All-high-level (or control-less) menus get no empty section.
    assert len(voice_calls) == voice_control_count  # Model rendering never expands the voice group.
