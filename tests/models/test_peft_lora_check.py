"""Model-free LoRA checks for the PEFT-format models (OmniVoice and VibeVoice): the voice
menu's check, against the shapes the base model's config.json implies instead of the
loaded model. The checks share `peft_lora_check`; the models differ only in the config
section, the key prefix and the extra checkpoint shapes, so each shared test runs once
per model. Model-specific cases (OmniVoice's audio heads and Qwen2 layout, VibeVoice's
`lora/` subdirectory and `adapter_model.bin`) are guarded to their model.

Runs in venv-base (numpy only).
"""
import glob
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np
import pytest

from lora_file_test_support import write_safetensors
from tts_audiobook_tool.app_types.model_target import ModelTarget
from tts_audiobook_tool.tts_models import omnivoice_lora_check, vibevoice_lora_check
from tts_audiobook_tool.tts_models.lora_files import ZERO_LORA_WARNING, SafetensorsFile
from tts_audiobook_tool.tts_models.vibevoice_lora_check import BIN_WEIGHTS_WARNING

RANK = 2


def edited(**changes):
    return lambda tensors: {**{k: v for k, v in tensors.items() if k not in changes}, **{
        k: v for k, v in changes.items() if v is not None}}


def _common_bad_cases(variant):
    # Cases that reject the same way for either model; keys differ only by prefix
    return [
        (edited(**{f"{variant.q}.lora_B.weight": None}), "Incomplete LoRA pair"),
        # k_proj is (4, 8) in this base: a B shaped for q_proj fits the rank but not the base
        (edited(**{f"{variant.k}.lora_B.weight": np.ones((8, RANK), np.float32)}), "Shape mismatch"),
        (edited(**{f"{variant.key_root}layers.2.mlp.up_proj.lora_A.weight": np.ones((RANK, 8), np.float32),
                   f"{variant.key_root}layers.2.mlp.up_proj.lora_B.weight": np.ones((12, RANK), np.float32)}),
         "which the model doesn't have"),
        (edited(**{f"{variant.q}.lora_A.weight": np.full((RANK, 8), math.inf, np.float32)}), "NaN or infinite"),
        (lambda tensors: {}, "no tensors"),
    ]


def _omnivoice_bad_cases(variant):
    return _common_bad_cases(variant) + [
        (edited(**{"base_model.model.audio_heads.modules_to_save.default.weight": np.ones((7, 8), np.float32)}),
         "Shape mismatch for audio_heads.weight"),
        (edited(**{f"{variant.key_root}norm.lora_A.weight": np.ones((RANK, 8), np.float32),
                   f"{variant.key_root}norm.lora_B.weight": np.ones((8, RANK), np.float32)}), "is not a matrix"),
        (edited(**{"llm.layers.0.self_attn.q_proj.weight": np.ones((8, 8), np.float32)}), "Unexpected tensor"),
        (edited(**{"base_model.model.audio_heads.modules_to_save.default.weight": np.ones((6, 8), np.int32)}),
         "Non-float adapter tensor"),
    ]


def _vibevoice_bad_cases(variant):
    return _common_bad_cases(variant) + [
        (edited(**{f"{variant.key_root}embed_tokens.modules_to_save.default.weight": np.ones((11, 8), np.float32)}),
         f"Shape mismatch for {variant.prefix}embed_tokens.weight"),
        # A whole-model key (eg the diffusion head) isn't a language model adapter
        (edited(**{"model.prediction_head.weight": np.ones((4, 4), np.float32)}), "VibeVoice-finetuning"),
        (edited(**{f"{variant.k}.lora_B.weight": np.full((4, RANK), -math.inf, np.float32)}), "NaN or infinite"),
    ]


def _check_cached_omnivoice():
    # The config-derived table is exactly the checkpoint's tensors, for every OmniVoice
    # snapshot in the local hf cache (stock and fine-tuned); skipped when there are none
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface"), "hub")
    snapshots = [path for path in glob.glob(os.path.join(hub, "models--*", "snapshots", "*"))
                 if os.path.isfile(os.path.join(path, "model.safetensors"))
                 and os.path.isfile(os.path.join(path, "config.json"))
                 and '"omnivoice"' in open(os.path.join(path, "config.json")).read()]
    if not snapshots:
        pytest.skip("no OmniVoice checkpoint in the hf cache")
    for path in snapshots:
        config = json.loads(open(os.path.join(path, "config.json")).read())
        actual = {key: info.shape for key, info in SafetensorsFile(os.path.join(path, "model.safetensors")).tensors.items()}
        assert omnivoice_lora_check.expected_shapes(config) == actual, path


def _check_cached_vibevoice():
    # The config-derived table is exactly the checkpoint's language model tensors, for every
    # VibeVoice snapshot in the local hf cache (names from the shard index; shapes too when the
    # shards are downloaded); skipped when there are none
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface"), "hub")
    snapshots = [path for path in glob.glob(os.path.join(hub, "models--*", "snapshots", "*"))
                 if os.path.isfile(os.path.join(path, "model.safetensors.index.json"))
                 and os.path.isfile(os.path.join(path, "config.json"))
                 and json.loads(open(os.path.join(path, "config.json")).read()).get("model_type") == "vibevoice"]
    if not snapshots:
        pytest.skip("no VibeVoice checkpoint in the hf cache")
    for path in snapshots:
        expected = vibevoice_lora_check.expected_shapes(json.loads(open(os.path.join(path, "config.json")).read()))
        assert expected is not None, path
        weight_map = json.loads(open(os.path.join(path, "model.safetensors.index.json")).read())["weight_map"]
        assert {key for key in weight_map if key.startswith(vibevoice_lora_check.LANGUAGE_MODEL_PREFIX)} == set(expected), path
        shards = {os.path.join(path, name) for name in weight_map.values()}
        if all(os.path.isfile(shard) for shard in shards):
            actual = {key: info.shape for shard in shards for key, info in SafetensorsFile(shard).tensors.items()
                      if key.startswith(vibevoice_lora_check.LANGUAGE_MODEL_PREFIX)}
            assert actual == expected, path


@dataclass(frozen=True)
class CheckVariant:
    name: str
    check_adapter: object
    expected_shapes: object
    # A tiny base: hidden 8, 2 heads of 4 (q 8), 1 kv head (k/v 4), mlp 12, 2 layers
    base_config: dict
    unknown_base_config: dict
    prefix: str  # language model names in `expected_shapes`
    key_root: str  # adapter keys in the files (PEFT style)
    q: str
    k: str
    extra_adapter_tensors: dict = field(default_factory=dict)
    bad_cases: object = None
    subdirs: tuple = ("",)
    check_cached: object = None

    def bad_cases_for(self):
        return self.bad_cases(self)


# A tiny Qwen3-style base (OmniVoice nests the language model under `llm_config`)
OMNIVOICE = CheckVariant(
    "omnivoice", omnivoice_lora_check.check_adapter, omnivoice_lora_check.expected_shapes,
    {"model_type": "omnivoice", "num_audio_codebook": 2, "audio_vocab_size": 3,
     "llm_config": {"model_type": "qwen3", "hidden_size": 8, "intermediate_size": 12, "num_attention_heads": 2,
                    "num_key_value_heads": 1, "head_dim": 4, "num_hidden_layers": 2, "vocab_size": 10}},
    {"llm_config": {"model_type": "llama"}},
    "llm.", "base_model.model.llm.",
    "base_model.model.llm.layers.1.self_attn.q_proj",
    "base_model.model.llm.layers.0.self_attn.k_proj",
    {"base_model.model.audio_heads.modules_to_save.default.weight": np.ones((6, 8), np.float32)},
    _omnivoice_bad_cases, ("",), _check_cached_omnivoice,
)
# A tiny Qwen2 decoder (VibeVoice nests the language model under `decoder_config`)
VIBEVOICE = CheckVariant(
    "vibevoice", vibevoice_lora_check.check_adapter, vibevoice_lora_check.expected_shapes,
    {"model_type": "vibevoice",
     "decoder_config": {"model_type": "qwen2", "hidden_size": 8, "intermediate_size": 12, "num_attention_heads": 2,
                        "num_key_value_heads": 1, "num_hidden_layers": 2, "vocab_size": 10}},
    {"decoder_config": {"model_type": "llama"}},
    vibevoice_lora_check.LANGUAGE_MODEL_PREFIX, "base_model.model.",
    "base_model.model.layers.1.self_attn.q_proj",
    "base_model.model.layers.0.self_attn.k_proj",
    {}, _vibevoice_bad_cases, ("", "lora"), _check_cached_vibevoice,
)


@pytest.fixture(params=[OMNIVOICE, VIBEVOICE], ids=lambda variant: variant.name)
def variant(request):
    return request.param


def write_base(variant, directory, config=None) -> ModelTarget:
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(variant.base_config if config is None else config))
    return ModelTarget.local(str(directory))


def adapter_tensors(variant, b_scale=0.01) -> dict:
    rng = np.random.default_rng(0)
    return {
        f"{variant.q}.lora_A.weight": rng.standard_normal((RANK, 8)).astype(np.float32),
        f"{variant.q}.lora_B.weight": (rng.standard_normal((8, RANK)) * b_scale).astype(np.float32),
        f"{variant.k}.lora_A.weight": rng.standard_normal((RANK, 8)).astype(np.float32),
        f"{variant.k}.lora_B.weight": (rng.standard_normal((4, RANK)) * b_scale).astype(np.float32),
        **variant.extra_adapter_tensors,
    }


def write_adapter(variant, directory, tensors=None, *, bin_format=False, **config_overrides) -> ModelTarget:
    directory.mkdir(parents=True, exist_ok=True)
    config = {"peft_type": "LORA", "r": RANK, "lora_alpha": 4, "use_dora": False, "bias": "none", **config_overrides}
    (directory / "adapter_config.json").write_text(json.dumps(config))
    if bin_format:
        # Never read by the check (a pickle needs torch)
        (directory / "adapter_model.bin").write_bytes(b"not read")
    else:
        write_safetensors(directory / "adapter_model.safetensors", adapter_tensors(variant) if tensors is None else tensors)
    return ModelTarget.local(str(directory))


@pytest.mark.parametrize("subdir", ["", "lora"])
def test_valid_adapter_passes_against_the_base_config(variant, tmp_path, subdir):
    # The adapter may be the directory itself or sit in the trainer's lora/ subdirectory
    if subdir not in variant.subdirs:
        pytest.skip(f"{variant.name} adapters have no {subdir!r} subdirectory layout")
    write_adapter(variant, tmp_path / "adapter" / subdir if subdir else tmp_path / "adapter")
    result = variant.check_adapter(ModelTarget.local(str(tmp_path / "adapter")), write_base(variant, tmp_path / "base"), 0.5)
    assert result.error == "" and result.warnings == ()


@pytest.mark.parametrize("case_index", range(9))
def test_bad_tensors_are_rejected(variant, tmp_path, case_index):
    # Each edit breaks one check (pair, shape, dtype, finiteness, unknown target);
    # the case list is per-model because the key spaces differ (9 cases vs 8)
    cases = variant.bad_cases_for()
    if case_index >= len(cases):
        pytest.skip("no such case for this model")
    edit, message = cases[case_index]
    target = write_adapter(variant, tmp_path / "adapter", edit(adapter_tensors(variant)))
    assert message in variant.check_adapter(target, write_base(variant, tmp_path / "base")).error


def test_unsupported_config_is_rejected(variant, tmp_path):
    target = write_adapter(variant, tmp_path / "adapter", use_dora=True)
    assert "use_dora" in variant.check_adapter(target, write_base(variant, tmp_path / "base")).error


def test_untrained_adapter_is_accepted_with_a_warning(variant, tmp_path):
    target = write_adapter(variant, tmp_path / "adapter", adapter_tensors(variant, b_scale=0.0))
    result = variant.check_adapter(target, write_base(variant, tmp_path / "base"))
    assert result.error == "" and result.warnings == (ZERO_LORA_WARNING,)


@pytest.mark.parametrize("config", [None, "unknown"])
def test_unreadable_or_unknown_base_config_warns_and_checks_internal_consistency(variant, tmp_path, config):
    # Without the base's shapes the factors need only agree with each other and the rank;
    # the run's check against the loaded model stays authoritative
    base = tmp_path / "base"
    if config is None:
        base.mkdir()
        base_target = ModelTarget.local(str(base))
    else:
        base_target = write_base(variant, base, variant.unknown_base_config)
    result = variant.check_adapter(write_adapter(variant, tmp_path / "adapter"), base_target)
    assert result.error == "" and len(result.warnings) == 1 and "checked against the model" in result.warnings[0]

    bad = edited(**{f"{variant.k}.lora_B.weight": np.ones((4, RANK + 1), np.float32)})(adapter_tensors(variant))
    assert "Shape mismatch" in variant.check_adapter(write_adapter(variant, tmp_path / "bad", bad), base_target).error


def test_qwen2_layout_has_qkv_biases_and_no_qk_norms(variant):
    # OmniVoice's `expected_shapes` with a Qwen2 language model: biases on q/k/v only,
    # no q/k norms (the Qwen3 defaults in the shared builder)
    if variant is not OMNIVOICE:
        pytest.skip("Qwen2-under-llm_config layout is OmniVoice-specific")
    llm = {**variant.base_config["llm_config"], "model_type": "qwen2"}
    shapes = variant.expected_shapes({**variant.base_config, "llm_config": llm})
    assert shapes is not None
    assert shapes["llm.layers.0.self_attn.k_proj.bias"] == (4,) and "llm.layers.0.self_attn.o_proj.bias" not in shapes
    assert "llm.layers.0.self_attn.q_norm.weight" not in shapes


def test_qkv_bias_replacement_fits_the_qwen2_layout(variant, tmp_path):
    # Qwen2 has q/k/v biases, so a modules_to_save replacement of one is a valid target
    if variant is not VIBEVOICE:
        pytest.skip("bias replacement under the language model prefix is VibeVoice-specific")
    tensors = {**adapter_tensors(variant), f"{variant.key_root}layers.0.self_attn.k_proj.bias": np.zeros(4, np.float32)}
    result = variant.check_adapter(write_adapter(variant, tmp_path / "adapter", tensors), write_base(variant, tmp_path / "base"))
    assert result.error == ""


def test_directory_without_an_adapter_is_rejected(variant, tmp_path):
    if variant is not VIBEVOICE:
        pytest.skip("the lora/ subdirectory search is VibeVoice-specific")
    (tmp_path / "adapter" / "lora").mkdir(parents=True)
    (tmp_path / "adapter" / "lora" / "adapter_config.json").write_text("{}")
    result = variant.check_adapter(ModelTarget.local(str(tmp_path / "adapter")), write_base(variant, tmp_path / "base"))
    assert "adapter_model.safetensors" in result.error


def test_bin_adapter_gets_a_config_check_and_a_warning(variant, tmp_path):
    # An older pickled adapter can't be read torch-free: only its config is checked here, and
    # the run's check against the loaded model covers its weights
    if variant is not VIBEVOICE:
        pytest.skip("adapter_model.bin support is VibeVoice-specific")
    base = write_base(variant, tmp_path / "base")
    result = variant.check_adapter(write_adapter(variant, tmp_path / "adapter", bin_format=True), base)
    assert result.error == "" and result.warnings == (BIN_WEIGHTS_WARNING,)
    bad = write_adapter(variant, tmp_path / "bad", bin_format=True, use_dora=True)
    assert "use_dora" in variant.check_adapter(bad, base).error


def test_expected_shapes_equal_cached_checkpoints(variant):
    # The config-derived table matches the real checkpoints in the local hf cache
    # (skipped when there are none); per-model snapshot layouts differ, see the helpers
    variant.check_cached()
