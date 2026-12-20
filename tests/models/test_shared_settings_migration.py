"""Retire historical local/server (or variant) sharing without changing effective settings.

AuK/AuK-Flash, Fish S2 and Qwen3 all fork one shared group into two private members through
the same `REGISTRY.reconcile` path (`model_settings_compat.fork_retired_groups`); only the
catalog data differs (which parameters are shared, which member owns a seed, which private
fields predate the fork). Each test therefore runs once per group, driven by the group's
data below. Moss has its own private-field/alias rules and keeps its separate test file.
"""
from copy import deepcopy
from dataclasses import dataclass, field
import json

import pytest

from tts_audiobook_tool.app_types.voice import Voice
from tts_audiobook_tool.project import Project
from tts_audiobook_tool.project_support.model_settings import REGISTRY
from tts_audiobook_tool.project_support.model_settings_compat import SHARED_MEMBERS
from tts_audiobook_tool.project_support.project_load_util import ProjectLoadUtil
from tts_audiobook_tool.project_support.project_serialization_util import ProjectSerializationUtil
from tts_audiobook_tool.tts_models.sgl_omni_configured import ConfiguredSettings
from tts_audiobook_tool.tts_models.sgl_omni_definition import load_definitions


REFERENCES = [{"file_name": "one.flac", "transcript": "one"},
              {"file_name": "two.flac", "transcript": ""}]
VOICES = [Voice(**ref) for ref in REFERENCES]
FISH_S2_SAMPLING = {"temperature": 0.8, "top_p": 0.85, "top_k": 50}
QWEN3_SAMPLING = {"temperature": 0.8, "top_p": 0.85, "top_k": 40, "repetition_penalty": 1.1}


@dataclass(frozen=True)
class MigrationGroup:
    group: str
    first: str  # local member (the AuK variant for AuK)
    second: str  # server member (AuK-Flash for AuK)
    shared_parameters: dict
    shared_orchestration: dict = field(default_factory=dict)
    private_models: dict = field(default_factory=dict)  # pre-existing private source["models"]
    expected_parameters: dict = field(default_factory=dict)  # model_id -> parameters after fork
    expected_orchestration: dict = field(default_factory=dict)  # model_id -> orchestration after fork
    retired_names: list = field(default_factory=list)  # names whose registry group must be ""
    seed_only_member: str | None = None  # the only member storing a seed
    server_seed_policy: str | None = None  # seed_policy of the second member's definition
    # Migrated-value resolution: parameter names checked through the server definition's
    # ConfiguredSettings.get, and (model_id, name, value) checked through get_model_setting
    definition_parameters: list = field(default_factory=list)
    definition_ids: list = field(default_factory=list)
    resolve_via_get: list = field(default_factory=list)
    # Raw private key winning over the shared value
    private_member: str = ""
    private_parameter: str = ""
    private_resets: list = field(default_factory=list)
    private_default: object = None
    private_other_shared: tuple = ()  # (model_id, name, value) still taken from shared
    private_other_member: tuple = ()  # (model_id, name, value) from the other member
    flat_legacy: dict = field(default_factory=dict)
    flat_expectations: list = field(default_factory=list)
    flat_default_legacy: dict = field(default_factory=dict)
    flat_default_expected_models: dict = field(default_factory=dict)
    flat_default_second_absent_or_empty: bool = False
    flat_default_serialized: list = field(default_factory=list)  # (model_id, section, key, value)
    shared_wins_legacy: dict = field(default_factory=dict)
    shared_wins_expectations: list = field(default_factory=list)
    edits: list = field(default_factory=list)  # (model_id, name, value, reset)
    edits_expectations: list = field(default_factory=list)  # (model_id, name, value)
    edits_reload_expectations: list = field(default_factory=list)
    oob_parameter: str = ""
    oob_value: object = None
    oob_default: object = None
    oob_preserved: list = field(default_factory=list)  # (name, value) for every member
    oob_check_caplog_paths: bool = False
    disk_checks: list = field(default_factory=list)  # (model_id, name, value)

    @property
    def ids(self):
        return SHARED_MEMBERS[self.group]


def _all_ids(parameters, first, second):
    return {first: parameters, second: parameters}


def _flat_voice_fields(prefix):
    return {f"{prefix}_voice_file_name": ["one.flac", "two.flac"], f"{prefix}_voice_transcript": ["one"]}


GROUPS = [
    MigrationGroup(
        "auk", "auk_sglomni", "auk_flash_sglomni",
        shared_parameters={"speed": 1.3, "seed": 7},
        shared_orchestration={"concurrent_requests": 3},
        expected_parameters=_all_ids({"speed": 1.3, "seed": 7}, "auk_sglomni", "auk_flash_sglomni"),
        expected_orchestration=_all_ids({"concurrent_requests": 3}, "auk_sglomni", "auk_flash_sglomni"),
        retired_names=["speed", "seed", "concurrent_requests"],
        definition_parameters=["speed"], definition_ids=["auk_sglomni", "auk_flash_sglomni"],
        resolve_via_get=[("auk_sglomni", "seed", 7), ("auk_flash_sglomni", "seed", 7),
                         ("auk_sglomni", "concurrent_requests", 3),
                         ("auk_flash_sglomni", "concurrent_requests", 3)],
        private_member="auk_flash_sglomni", private_parameter="speed",
        private_resets=[None, 1.0, 0.7], private_default=1.0,
        private_other_shared=("auk_flash_sglomni", "seed", 7),
        private_other_member=("auk_sglomni", "speed", 1.3),
        flat_legacy={"auk_speed": 1.4, "auk_seed": 9, "auk_server_concurrent_requests": 2,
                     **_flat_voice_fields("auk")},
        flat_expectations=[(model_id, name, value)
                           for model_id in ("auk_sglomni", "auk_flash_sglomni")
                           for name, value in (("speed", 1.4), ("seed", 9), ("concurrent_requests", 2))],
        flat_default_legacy={"auk_speed": 1.0, "auk_seed": -1},
        flat_default_expected_models=_all_ids({"parameters": {"seed": -1}}, "auk_sglomni", "auk_flash_sglomni"),
        flat_default_serialized=[("auk_sglomni", "parameters", "speed", None)],
        shared_wins_legacy={"auk_speed": 1.7, "auk_seed": 42},
        shared_wins_expectations=[(model_id, name, value)
                                  for model_id in ("auk_sglomni", "auk_flash_sglomni")
                                  for name, value in (("speed", 1.0), ("seed", -1))],
        edits=[("auk_flash_sglomni", "speed", 0.8, False), ("auk_flash_sglomni", "seed", 11, False),
               ("auk_sglomni", "speed", None, True)],
        edits_expectations=[("auk_sglomni", "seed", 7), ("auk_flash_sglomni", "concurrent_requests", 3)],
        edits_reload_expectations=[("auk_sglomni", "speed", 1.0), ("auk_flash_sglomni", "speed", 0.8),
                                   ("auk_flash_sglomni", "seed", 11)],
        oob_parameter="speed", oob_value=3.0, oob_default=1.0, oob_preserved=[("seed", 7)],
        oob_check_caplog_paths=True,
        disk_checks=[("auk_flash_sglomni", "speed", 1.3), ("auk_sglomni", "seed", 7),
                     ("auk_flash_sglomni", "seed", 7)],
    ),
    MigrationGroup(
        "fish_s2", "fish_s2_local", "fish_s2_sglomni",
        shared_parameters={**FISH_S2_SAMPLING, "seed": 7},
        private_models={
            "fish_s2_local": {"parameters": {"compile_enabled": False, "rolling_cont": 2}},
            "fish_s2_sglomni": {"orchestration": {"concurrent_requests": 3}},
        },
        expected_parameters={
            "fish_s2_local": {**FISH_S2_SAMPLING, "seed": 7, "compile_enabled": False, "rolling_cont": 2},
            "fish_s2_sglomni": dict(FISH_S2_SAMPLING),
        },
        expected_orchestration={"fish_s2_sglomni": {"concurrent_requests": 3}},
        retired_names=list(FISH_S2_SAMPLING),
        seed_only_member="fish_s2_local",
        definition_parameters=list(FISH_S2_SAMPLING), definition_ids=["fish_s2_sglomni"],
        resolve_via_get=[("fish_s2_local", name, value) for name, value in FISH_S2_SAMPLING.items()]
        + [("fish_s2_local", "seed", 7)],
        private_member="fish_s2_sglomni", private_parameter="temperature",
        private_resets=[None, -1.0, 0.5], private_default=-1.0,
        private_other_shared=("fish_s2_sglomni", "top_k", 50),
        private_other_member=("fish_s2_local", "temperature", 0.8),
        flat_legacy={"fish_s2_temperature": 0.8, "fish_s2_top_p": 0.85, "fish_s2_top_k": 50,
                     "fish_s2_seed": -1, "fish_s2_compile_enabled": False, "fish_s2_rolling_cont": 2,
                     "fish_s2_server_concurrent_requests": 3, **_flat_voice_fields("fish_s2")},
        flat_expectations=[(model_id, name, value)
                           for model_id in ("fish_s2_local", "fish_s2_sglomni")
                           for name, value in FISH_S2_SAMPLING.items()]
        + [("fish_s2_local", "seed", -1), ("fish_s2_local", "compile_enabled", False),
           ("fish_s2_local", "rolling_cont", 2), ("fish_s2_sglomni", "concurrent_requests", 3)],
        flat_default_legacy={"fish_s2_temperature": -1.0, "fish_s2_top_k": -1, "fish_s2_seed": -1},
        flat_default_expected_models={"fish_s2_local": {"parameters": {"seed": -1}}},
        flat_default_second_absent_or_empty=True,
        flat_default_serialized=[("fish_s2_sglomni", "parameters", "temperature", None),
                                 ("fish_s2_local", "parameters", "top_k", None)],
        shared_wins_legacy={"fish_s2_top_k": 77, "fish_s2_seed": 42},
        shared_wins_expectations=[(model_id, "top_k", -1) for model_id in ("fish_s2_local", "fish_s2_sglomni")]
        + [("fish_s2_local", "seed", -1)],
        edits=[("fish_s2_sglomni", "top_k", 20, False), ("fish_s2_local", "temperature", None, True)],
        edits_expectations=[("fish_s2_local", "top_k", 50), ("fish_s2_sglomni", "temperature", 0.8)],
        edits_reload_expectations=[("fish_s2_local", "temperature", -1.0), ("fish_s2_sglomni", "top_k", 20)],
        oob_parameter="top_k", oob_value=101, oob_default=-1, oob_preserved=[("temperature", 0.8)],
        disk_checks=[("fish_s2_sglomni", "top_k", 50), ("fish_s2_local", "seed", 7)],
    ),
    MigrationGroup(
        "qwen3", "qwen3tts_local", "qwen3tts_sglomni",
        shared_parameters={**QWEN3_SAMPLING, "seed": 7},
        private_models={
            "qwen3tts_local": {"parameters": {"rolling_cont": 2, "model_type": "base"},
                               "orchestration": {"batch_size": 4}},
            "qwen3tts_sglomni": {"orchestration": {"concurrent_requests": 3}},
        },
        expected_parameters={
            "qwen3tts_local": {**QWEN3_SAMPLING, "seed": 7, "rolling_cont": 2, "model_type": "base"},
            "qwen3tts_sglomni": {**QWEN3_SAMPLING, "seed": 7},
        },
        expected_orchestration={"qwen3tts_local": {"batch_size": 4},
                                "qwen3tts_sglomni": {"concurrent_requests": 3}},
        retired_names=[*QWEN3_SAMPLING, "seed"],
        server_seed_policy="resolved",
        definition_parameters=list(QWEN3_SAMPLING), definition_ids=["qwen3tts_sglomni"],
        resolve_via_get=[("qwen3tts_local", name, value) for name, value in QWEN3_SAMPLING.items()]
        + [("qwen3tts_local", "seed", 7), ("qwen3tts_sglomni", "seed", 7)],
        private_member="qwen3tts_sglomni", private_parameter="temperature",
        private_resets=[None, -1.0, 0.5], private_default=-1.0,
        private_other_shared=("qwen3tts_sglomni", "top_k", 40),
        private_other_member=("qwen3tts_local", "temperature", 0.8),
        flat_legacy={**{f"qwen3_{name}": value for name, value in QWEN3_SAMPLING.items()},
                     "qwen3_seed": 9, "qwen3_rolling_cont": 2, "qwen3_batch_size": 4,
                     "qwen3_server_concurrent_requests": 3, **_flat_voice_fields("qwen3")},
        flat_expectations=[(model_id, name, value)
                           for model_id in ("qwen3tts_local", "qwen3tts_sglomni")
                           for name, value in QWEN3_SAMPLING.items()]
        + [(model_id, "seed", 9) for model_id in ("qwen3tts_local", "qwen3tts_sglomni")]
        + [("qwen3tts_local", "rolling_cont", 2), ("qwen3tts_local", "batch_size", 4),
           ("qwen3tts_sglomni", "concurrent_requests", 3)],
        flat_default_legacy={"qwen3_temperature": -1.0, "qwen3_top_k": -1, "qwen3_seed": -1},
        flat_default_expected_models=_all_ids({"parameters": {"seed": -1}}, "qwen3tts_local", "qwen3tts_sglomni"),
        flat_default_serialized=[("qwen3tts_sglomni", "parameters", "temperature", None),
                                 ("qwen3tts_local", "parameters", "top_k", None)],
        shared_wins_legacy={"qwen3_top_k": 77, "qwen3_seed": 42},
        shared_wins_expectations=[(model_id, name, value)
                                  for model_id in ("qwen3tts_local", "qwen3tts_sglomni")
                                  for name, value in (("top_k", -1), ("seed", -1))],
        edits=[("qwen3tts_sglomni", "top_k", 20, False), ("qwen3tts_sglomni", "seed", 11, False),
               ("qwen3tts_local", "temperature", None, True)],
        edits_expectations=[("qwen3tts_local", "top_k", 40), ("qwen3tts_local", "seed", 7),
                            ("qwen3tts_sglomni", "temperature", 0.8)],
        edits_reload_expectations=[("qwen3tts_local", "temperature", -1.0), ("qwen3tts_sglomni", "top_k", 20),
                                   ("qwen3tts_sglomni", "seed", 11)],
        oob_parameter="top_k", oob_value=101, oob_default=-1, oob_preserved=[("temperature", 0.8)],
        disk_checks=[("qwen3tts_sglomni", "top_k", 40), ("qwen3tts_local", "seed", 7),
                     ("qwen3tts_sglomni", "seed", 7)],
    ),
]


@pytest.fixture(params=GROUPS, ids=lambda group: group.group)
def group(request):
    return request.param


def old_source(group):
    shared = {
        "model_ids": list(group.ids),
        "parameters": deepcopy(group.shared_parameters),
        "voice_references": deepcopy(REFERENCES),
    }
    if group.shared_orchestration:
        shared["orchestration"] = deepcopy(group.shared_orchestration)
    return {"models": {}, "shared": {group.group: shared}}


def assert_expectations(project, expectations):
    for model_id, name, expected in expectations:
        assert project.get_model_setting(model_id, name) == expected


def test_group_is_retired_and_members_own_their_settings(group):
    assert group.ids == (group.first, group.second)
    for model_id in group.ids:
        for name in group.retired_names:
            assert REGISTRY.get(model_id, name).group == ""
    if group.seed_only_member is not None:
        # The server member never stores a seed, so it no longer has a binding for one.
        assert (group.seed_only_member, "seed") in REGISTRY.bindings
        assert (group.second, "seed") not in REGISTRY.bindings
    if group.server_seed_policy is not None:
        assert load_definitions().models[group.second].seed_policy == group.server_seed_policy


def test_shared_source_forks_to_both_members(group):
    source = old_source(group)
    source["models"] = deepcopy(group.private_models)
    before = deepcopy(source)
    settings = REGISTRY.reconcile(source)
    assert source == before
    assert group.group not in settings.shared
    for model_id, expected in group.expected_parameters.items():
        assert settings.models[model_id]["parameters"] == expected
    for model_id, expected in group.expected_orchestration.items():
        assert settings.models[model_id]["orchestration"] == expected
    # The fork is idempotent: reconciling migrated output changes nothing.
    assert REGISTRY.reconcile(settings).to_dict() == settings.to_dict()


def test_migrated_values_resolve_identically_for_both_members(group):
    project = Project.model_validate({"version": 3, "model_settings": old_source(group)})
    definitions = load_definitions().models
    for model_id in group.definition_ids:
        for name in group.definition_parameters:
            assert ConfiguredSettings.get(project, definitions[model_id].parameters[name], model_id) == \
                group.shared_parameters[name]
    assert_expectations(project, group.resolve_via_get)
    assert project.voice_references == VOICES


@pytest.mark.parametrize("reset_index", range(3))
def test_raw_private_parameter_keys_win_including_default_intent(group, reset_index):
    # A private key present before the fork (even null or the default) is the
    # user's newer intent and must not be overwritten by the old shared value.
    reset = group.private_resets[reset_index]
    source = old_source(group)
    source["models"][group.private_member] = {"parameters": {group.private_parameter: reset}}
    project = Project.model_validate({"version": 3, "model_settings": source})
    expected = group.private_default if reset is None else reset
    assert project.get_model_setting(group.private_member, group.private_parameter) == expected
    assert_expectations(project, [group.private_other_shared, group.private_other_member])
    saved = ProjectSerializationUtil.to_project_json_dict(project)
    assert group.group not in saved["model_settings"]["shared"]
    restored = Project.model_validate(saved)
    assert restored.get_model_setting(group.private_member, group.private_parameter) == expected


@pytest.mark.parametrize("version", [1, 2])
def test_flat_fields_fork_to_both_members(group, version):
    project = Project.model_validate({
        "version": version, "tts_model_type": group.second, **deepcopy(group.flat_legacy),
    })
    assert_expectations(project, group.flat_expectations)
    # The flat list is one source even though two models historically read it.
    assert project.voice_references == VOICES
    saved = ProjectSerializationUtil.to_project_json_dict(project)
    assert group.group not in saved["model_settings"]["shared"]
    assert not any(key.startswith(f"{group.group}_") for key in saved)


def test_flat_default_sampling_stays_unset_but_random_seed_is_preserved(group):
    settings = REGISTRY.reconcile(None, legacy=deepcopy(group.flat_default_legacy))
    for model_id, expected in group.flat_default_expected_models.items():
        assert settings.models[model_id] == expected
    if group.flat_default_second_absent_or_empty:
        assert group.second not in settings.models or settings.models[group.second] == {}
    saved = REGISTRY.serialize(settings)
    for model_id, section, key, expected in group.flat_default_serialized:
        assert saved["models"][model_id][section][key] == expected


def test_shared_source_wins_over_flat_remnants(group):
    source = {"shared": {group.group: {"model_ids": list(group.ids), "parameters": {}}}}
    settings = REGISTRY.reconcile(source, legacy=deepcopy(group.shared_wins_legacy))
    project = Project(model_settings=settings, voice_references=[])
    assert_expectations(project, group.shared_wins_expectations)


def test_edits_after_fork_are_independent_and_do_not_resurrect(group):
    project = Project.model_validate({"version": 3, "model_settings": old_source(group)})
    for model_id, name, value, reset in group.edits:
        if reset:
            project.set_model_setting(model_id, name, None, reset=True)
        else:
            project.set_model_setting(model_id, name, value)
    assert_expectations(project, group.edits_expectations)
    saved = ProjectSerializationUtil.to_project_json_dict(project)
    for _ in range(2):
        project = Project.model_validate(deepcopy(saved))
        assert_expectations(project, group.edits_reload_expectations)
        assert group.group not in project.model_settings.shared
        assert ProjectSerializationUtil.to_project_json_dict(project) == saved


def test_out_of_bounds_shared_value_resets_for_each_member(group, caplog):
    # Each variant validates its private copy with its own catalog bounds.
    source = old_source(group)
    source["shared"][group.group]["parameters"][group.oob_parameter] = group.oob_value
    project = Project.model_validate({"version": 3, "model_settings": source})
    for model_id in group.ids:
        assert project.get_model_setting(model_id, group.oob_parameter) == group.oob_default
        for name, expected in group.oob_preserved:
            assert project.get_model_setting(model_id, name) == expected
        if group.oob_check_caplog_paths:
            assert f"models.{model_id}.parameters.{group.oob_parameter}" in caplog.text
    assert "resetting to default" in caplog.text


@pytest.mark.parametrize("member_ids_index", range(3))
def test_bad_historical_membership_is_non_destructive_on_load_and_save(group, member_ids_index):
    member_ids = [None, [*group.ids, "unauthorized"], [group.ids[0]] * 2][member_ids_index]
    source = old_source(group)
    source["shared"][group.group].pop("voice_references")
    source["shared"][group.group]["model_ids"] = member_ids
    before = deepcopy(source)
    with pytest.raises(ValueError, match=f"shared\\.{group.group}\\.model_ids"):
        REGISTRY.reconcile(source)
    assert source == before
    warnings = []
    project = Project.model_validate({"version": 3, "model_settings": source}, context={"warnings": warnings})
    assert any(f"shared.{group.group}.model_ids" in warning for warning in warnings)
    saved = ProjectSerializationUtil.to_project_json_dict(project)
    assert saved["model_settings"]["shared"][group.group] == before["shared"][group.group]


def test_disk_load_of_current_project_forks_in_memory_without_backup(group, tmp_path):
    # A current-version project already has its voice list, so loading does not
    # force a rewrite; the fork happens in memory and lands on disk at next save.
    payload = ProjectSerializationUtil.to_project_json_dict(Project(tts_model_type=group.second))
    for model_id in group.ids:
        payload["model_settings"]["models"].pop(model_id, None)
    old = old_source(group)["shared"][group.group]
    old.pop("voice_references")
    payload["model_settings"]["shared"][group.group] = old
    path = tmp_path / "project.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    before = path.read_text(encoding="utf-8")
    project = ProjectLoadUtil.load_using_dir_path(str(tmp_path), prompt_on_warnings=False)
    assert isinstance(project, Project)
    assert_expectations(project, group.disk_checks)
    assert group.group not in project.model_settings.shared
    assert path.read_text(encoding="utf-8") == before
    assert not list(tmp_path.glob("*.bak"))
